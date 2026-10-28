//! Recording engine: capture → voice detection → Whisper → transcript.
//!
//! One meeting at a time. The speech model is loaded once and kept, so starting
//! a meeting is instant. Listeners (the window and tray) hear about every state
//! change and transcript line.
//!
//! Modes:
//! - `auto`: mic + speaker audio; lines are "me"/"remote" while another app (a call)
//!   is using the mic, "room" otherwise (speaker audio is ignored outside a call)
//! - `call`: always mic ("me") + speaker audio ("remote")
//! - `room`: mic only ("room")

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Result;
use chrono::{DateTime, Local};
use crossbeam_channel::{Receiver, Sender, unbounded};
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::json;

use crate::audio::{self, Kind, RATE};
use crate::speech::{self, Transcriber};
use crate::store::{self, Line};

const VAD_CHUNK: usize = 512;
const FRAME: usize = VAD_CHUNK * 3; // 96 ms
const FRAME_SEC: f64 = FRAME as f64 / RATE as f64;
const PRE_ROLL_FRAMES: usize = 3; // keep ~300 ms before speech starts
const END_SILENCE_FRAMES: usize = 6; // ~600 ms of non-speech ends an utterance
const MAX_SEGMENT_FRAMES: usize = (20.0 / FRAME_SEC) as usize; // force a cut every 20 s
const MIN_SPEECH_FRAMES: usize = 3; // ignore blips shorter than ~300 ms
const SPEECH_START: f32 = 0.5;
const SPEECH_KEEP: f32 = 0.35;
const CALL_POLL: Duration = Duration::from_secs(3);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Auto,
    Call,
    Room,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "" | "auto" => Ok(Mode::Auto),
            "call" => Ok(Mode::Call),
            "room" => Ok(Mode::Room),
            _ => anyhow::bail!("mode must be 'auto', 'call' or 'room'."),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Event {
    State,
    Line(Line),
    Started { by: String },
    Stopped { id: String, lines: usize },
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Stats {
    pub heard: usize,
    pub transcribed: usize,
    pub failed: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Snapshot {
    pub status: &'static str, // idle | recording | muted
    pub model_status: String, // waiting | downloading | loading | ready | failed
    pub model_progress: Option<f32>,
    pub model_error: Option<String>,
    pub device: Option<String>,
    pub model: Option<String>,
    pub pending: usize,
    pub meeting_id: Option<String>,
    pub title: Option<String>,
    pub mode: Option<Mode>,
    pub in_call: bool,
    pub call_app: Option<String>,
    pub started_by: Option<String>,
    pub started_at: Option<String>,
    pub elapsed_secs: u64,
    pub stats: Stats,
    pub error: Option<String>,
}

struct SourceHandle {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

struct Meeting {
    id: String,
    mode: Mode,
    title: Option<String>,
    started_by: String,
    started: DateTime<Local>,
    t0: Instant,
    prompt: String,
    sources: Vec<SourceHandle>,
    muted: bool,
    in_call: bool,
    call_app: Option<String>,
    stats: Stats,
    error: Option<String>,
    last_text: HashMap<String, String>,
    recent_remote: Vec<(f64, String)>,
    stop: Arc<AtomicBool>,
}

impl Meeting {
    fn elapsed(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
}

struct ModelState {
    status: String,
    progress: Option<f32>,
    error: Option<String>,
    device: Option<String>,
    name: Option<String>,
}

struct Job {
    meeting: String,
    started: DateTime<Local>,
    label: String,
    offset: f64,
    audio: Vec<f32>,
}

type Listener = Box<dyn Fn(&Event) + Send + Sync>;

pub struct Engine {
    meeting: Mutex<Option<Meeting>>,
    model: Mutex<ModelState>,
    want_model: (std::sync::Mutex<bool>, Condvar),
    jobs: Sender<Job>,
    pending: AtomicUsize,
    listeners: Mutex<Vec<Listener>>,
}

impl Engine {
    pub fn new(preload: bool) -> Arc<Self> {
        let (tx, rx) = unbounded();
        let engine = Arc::new(Self {
            meeting: Mutex::new(None),
            model: Mutex::new(ModelState { status: "waiting".into(), progress: None, error: None, device: None, name: None }),
            want_model: (std::sync::Mutex::new(preload), Condvar::new()),
            jobs: tx,
            pending: AtomicUsize::new(0),
            listeners: Mutex::new(vec![]),
        });
        let e = engine.clone();
        std::thread::Builder::new().name("transcriber".into()).spawn(move || e.worker(rx)).unwrap();
        engine
    }

    pub fn subscribe(&self, f: impl Fn(&Event) + Send + Sync + 'static) {
        self.listeners.lock().push(Box::new(f));
    }

    fn emit(&self, ev: Event) {
        for f in self.listeners.lock().iter() {
            f(&ev);
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        // Never hold the model lock while taking the meeting lock: save_meta nests them the other way.
        let (status, progress, error, device, name) = {
            let model = self.model.lock();
            (model.status.clone(), model.progress, model.error.clone(), model.device.clone(), model.name.clone())
        };
        let m = self.meeting.lock();
        let mut s = Snapshot {
            status: "idle",
            model_status: status,
            model_progress: progress,
            model_error: error,
            device,
            model: name,
            pending: self.pending.load(Ordering::Relaxed),
            meeting_id: None,
            title: None,
            mode: None,
            in_call: false,
            call_app: None,
            started_by: None,
            started_at: None,
            elapsed_secs: 0,
            stats: Stats::default(),
            error: None,
        };
        if let Some(m) = m.as_ref() {
            s.status = if m.muted { "muted" } else { "recording" };
            s.meeting_id = Some(m.id.clone());
            s.title = m.title.clone();
            s.mode = Some(m.mode);
            s.in_call = m.in_call;
            s.call_app = m.call_app.clone();
            s.started_by = Some(m.started_by.clone());
            s.started_at = Some(m.started.to_rfc3339());
            s.elapsed_secs = m.elapsed() as u64;
            s.stats = m.stats.clone();
            s.error = m.error.clone();
        }
        s
    }

    fn save_meta(&self, m: &Meeting, extra: serde_json::Value) {
        let model = self.model.lock();
        store::update_meta(&m.id, json!({
            "mode": m.mode, "in_call": m.in_call, "call_app": m.call_app, "muted": m.muted,
            "error": m.error, "device": model.device, "model": model.name,
            "heard": m.stats.heard, "transcribed": m.stats.transcribed, "failed": m.stats.failed,
        }));
        if !extra.is_null() {
            store::update_meta(&m.id, extra);
        }
    }

    // --- control

    pub fn start(self: &Arc<Self>, mode: Mode, title: &str, vocabulary: &str, started_by: &str,
                 test_inputs: &[(String, String)]) -> Result<String> {
        let id;
        {
            let mut slot = self.meeting.lock();
            if slot.is_some() {
                anyhow::bail!("A meeting is already being recorded.");
            }
            id = store::new_meeting_id(title);
            let dir = store::meeting_dir(&id);
            std::fs::create_dir_all(&dir)?;
            std::fs::File::create(dir.join("transcript.jsonl"))?;
            let started = Local::now();
            store::write_json(&dir.join("meta.json"), &json!({
                "id": id, "title": (!title.is_empty()).then_some(title), "mode": mode,
                "vocabulary": (!vocabulary.is_empty()).then_some(vocabulary),
                "started_by": started_by, "status": "recording", "started_at": started.to_rfc3339(),
            }))?;
            let mut m = Meeting {
                id: id.clone(),
                mode,
                title: (!title.is_empty()).then(|| title.to_string()),
                started_by: started_by.into(),
                started,
                t0: Instant::now(),
                prompt: speech::vocabulary_prompt(vocabulary),
                sources: vec![],
                muted: false,
                in_call: mode == Mode::Call,
                call_app: None,
                stats: Stats::default(),
                error: None,
                last_text: HashMap::new(),
                recent_remote: vec![],
                stop: Arc::new(AtomicBool::new(false)),
            };
            if test_inputs.is_empty() {
                if mode == Mode::Auto {
                    poll_call(&mut m);
                }
                m.sources = self.open_sources(&m);
            } else {
                for (label, path) in test_inputs {
                    m.sources.push(self.spawn_source(None, Some(label.clone()), Some(path.clone()), 0.0, &m.id));
                }
            }
            if mode == Mode::Auto && test_inputs.is_empty() {
                let e = self.clone();
                let stop = m.stop.clone();
                let mid = m.id.clone();
                std::thread::spawn(move || e.call_detector(mid, stop));
            }
            self.save_meta(&m, serde_json::Value::Null);
            *slot = Some(m);
        }
        self.request_model();
        self.emit(Event::Started { by: started_by.into() });
        self.emit(Event::State);
        Ok(id)
    }

    fn open_sources(self: &Arc<Self>, m: &Meeting) -> Vec<SourceHandle> {
        let kinds: &[Kind] = if m.mode == Mode::Room { &[Kind::Mic] } else { &[Kind::Mic, Kind::Monitor] };
        kinds.iter().map(|&k| self.spawn_source(Some(k), None, None, m.elapsed(), &m.id)).collect()
    }

    /// Mute stops capture entirely (the mic is released); unmute starts it again.
    pub fn set_muted(self: &Arc<Self>, muted: bool) -> bool {
        let old = {
            let mut slot = self.meeting.lock();
            let Some(m) = slot.as_mut() else { return false };
            if m.muted == muted {
                return false;
            }
            m.muted = muted;
            let old = std::mem::take(&mut m.sources);
            if !muted {
                m.sources = self.open_sources(m);
            }
            self.save_meta(m, serde_json::Value::Null);
            old
        };
        stop_sources(old);
        self.emit(Event::State);
        true
    }

    /// Stop recording and wait for in-flight speech to be transcribed.
    pub fn stop(&self) -> Option<(String, u64, usize)> {
        let sources = {
            let mut slot = self.meeting.lock();
            let m = slot.as_mut()?;
            m.stop.store(true, Ordering::SeqCst);
            std::mem::take(&mut m.sources)
        };
        stop_sources(sources);
        let deadline = Instant::now() + Duration::from_secs(60);
        while self.pending.load(Ordering::SeqCst) > 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(100));
        }
        let m = self.meeting.lock().take()?;
        let stopped = Local::now();
        self.save_meta(&m, json!({ "status": "stopped", "stopped_at": stopped.to_rfc3339() }));
        let lines = store::read_lines(&m.id).len();
        let minutes = (stopped - m.started).num_minutes().max(0) as u64;
        self.emit(Event::Stopped { id: m.id.clone(), lines });
        self.emit(Event::State);
        Some((m.id, minutes, lines))
    }

    // --- sources

    fn spawn_source(self: &Arc<Self>, kind: Option<Kind>, label: Option<String>, test_file: Option<String>,
                    base_offset: f64, meeting: &str) -> SourceHandle {
        let stop = Arc::new(AtomicBool::new(false));
        let (e, s, mid) = (self.clone(), stop.clone(), meeting.to_string());
        let thread = std::thread::Builder::new()
            .name(format!("src-{}", label.clone().unwrap_or_else(|| format!("{kind:?}"))))
            .spawn(move || {
                let is_test = test_file.is_some();
                if let Err(err) = e.run_source(kind, label.as_deref(), test_file.as_deref(), base_offset, &mid, &s) {
                    if !s.load(Ordering::SeqCst) {
                        log::error!("capture failed: {err:#}");
                        if let Some(m) = e.meeting.lock().as_mut().filter(|m| m.id == mid) {
                            m.error = Some(format!("{}: {err:#}", label.as_deref().unwrap_or(&format!("{kind:?}"))));
                        }
                        e.emit(Event::State);
                    }
                }
                if is_test {
                    e.test_source_done(&mid);
                }
            })
            .unwrap();
        SourceHandle { stop, thread: Some(thread) }
    }

    fn run_source(&self, kind: Option<Kind>, label: Option<&str>, test_file: Option<&str>, base_offset: f64,
                  meeting: &str, stop: &AtomicBool) -> Result<()> {
        let mut vad = speech::make_vad();
        let mut seg: Vec<f32> = vec![];
        let mut pre: Vec<Vec<f32>> = vec![];
        let (mut speech_frames, mut silence, mut frame_idx, mut seg_start) = (0usize, 0usize, 0usize, 0usize);
        let flush = |seg: &mut Vec<f32>, speech_frames: &mut usize, silence: &mut usize, seg_start: usize| {
            if !seg.is_empty() && *speech_frames >= MIN_SPEECH_FRAMES {
                self.enqueue(meeting, kind, label, base_offset + seg_start as f64 * FRAME_SEC, std::mem::take(seg));
            }
            seg.clear();
            *speech_frames = 0;
            *silence = 0;
        };

        let mut reader: Box<dyn FnMut(&mut [f32]) -> Result<bool>> = match test_file {
            Some(path) => {
                let mut wav = hound::WavReader::open(path)?;
                let spec = wav.spec();
                anyhow::ensure!(spec.sample_rate == RATE && spec.channels == 1 && spec.bits_per_sample == 16,
                                "test input must be 16 kHz mono 16-bit WAV");
                let samples: Vec<f32> = wav.samples::<i16>().filter_map(|s| s.ok()).map(|s| s as f32 / 32768.0).collect();
                let speed: f64 = std::env::var("LIVE_MEETING_TEST_SPEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
                let mut pos = 0;
                Box::new(move |out: &mut [f32]| {
                    if pos + out.len() > samples.len() {
                        return Ok(false);
                    }
                    out.copy_from_slice(&samples[pos..pos + out.len()]);
                    pos += out.len();
                    std::thread::sleep(Duration::from_secs_f64(FRAME_SEC / speed));
                    Ok(true)
                })
            }
            None => {
                let mut cap = audio::open_capture(kind.unwrap())?;
                Box::new(move |out: &mut [f32]| cap.read(out))
            }
        };

        let mut frame = vec![0f32; FRAME];
        while !stop.load(Ordering::SeqCst) {
            if !reader(&mut frame)? {
                break;
            }
            let p = vad.speech_prob(&frame);
            if !seg.is_empty() {
                seg.extend_from_slice(&frame);
                if p > SPEECH_KEEP {
                    speech_frames += 1;
                    silence = 0;
                } else {
                    silence += 1;
                }
                if silence >= END_SILENCE_FRAMES || seg.len() >= MAX_SEGMENT_FRAMES * FRAME {
                    flush(&mut seg, &mut speech_frames, &mut silence, seg_start);
                }
            } else if p > SPEECH_START {
                seg_start = frame_idx - pre.len();
                seg = pre.concat();
                seg.extend_from_slice(&frame);
                pre.clear();
                speech_frames = 1;
                silence = 0;
            } else {
                pre.push(frame.clone());
                if pre.len() > PRE_ROLL_FRAMES {
                    pre.remove(0);
                }
            }
            frame_idx += 1;
        }
        flush(&mut seg, &mut speech_frames, &mut silence, seg_start);
        Ok(())
    }

    fn test_source_done(self: &Arc<Self>, meeting: &str) {
        let all_done = self.meeting.lock().as_ref().filter(|m| m.id == meeting).map(|m| {
            m.sources.iter().filter(|s| s.thread.as_ref().is_some_and(|t| !t.is_finished())).count() <= 1
        });
        if all_done == Some(true) {
            let e = self.clone();
            std::thread::spawn(move || e.stop());
        }
    }

    fn enqueue(&self, meeting: &str, kind: Option<Kind>, label: Option<&str>, offset: f64, audio: Vec<f32>) {
        let slot = self.meeting.lock();
        let Some(m) = slot.as_ref().filter(|m| m.id == meeting) else { return };
        let label = match (label, kind) {
            (Some(l), _) => l.to_string(),
            _ if m.mode == Mode::Room => "room".into(),
            (None, Some(Kind::Mic)) => if m.in_call { "me".into() } else { "room".into() },
            // Speaker audio outside a call is music, videos...
            (None, _) if !m.in_call => return,
            _ => "remote".into(),
        };
        self.pending.fetch_add(1, Ordering::SeqCst);
        let _ = self.jobs.send(Job { meeting: m.id.clone(), started: m.started, label, offset, audio });
        drop(slot);
        self.emit(Event::State);
    }

    // --- call detection

    fn call_detector(&self, meeting: String, stop: Arc<AtomicBool>) {
        loop {
            for _ in 0..(CALL_POLL.as_millis() / 100) {
                if stop.load(Ordering::SeqCst) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            let changed = {
                let mut slot = self.meeting.lock();
                let Some(m) = slot.as_mut().filter(|m| m.id == meeting) else { return };
                let changed = poll_call(m);
                if changed {
                    self.save_meta(m, serde_json::Value::Null);
                }
                changed
            };
            if changed {
                self.emit(Event::State);
            }
        }
    }

    // --- transcription worker

    fn request_model(&self) {
        let (lock, cv) = &self.want_model;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }

    fn set_model(&self, f: impl FnOnce(&mut ModelState)) {
        f(&mut self.model.lock());
        self.emit(Event::State);
    }

    fn load_transcriber(&self) -> Result<Transcriber> {
        let last = std::sync::Mutex::new(Instant::now());
        let progress = |done: u64, total: Option<u64>| {
            let mut t = last.lock().unwrap();
            if t.elapsed() > Duration::from_millis(250) {
                *t = Instant::now();
                self.set_model(|s| {
                    s.status = "downloading".into();
                    s.progress = total.map(|t| done as f32 / t as f32);
                });
            }
        };
        speech::ensure_model(speech::VAD_MODEL, &progress)?;
        let name = speech::whisper_model_name();
        let path = speech::ensure_model(&format!("ggml-{name}.bin"), &progress)?;
        self.set_model(|s| {
            s.status = "loading".into();
            s.progress = None;
        });
        Transcriber::new(&path, &name)
    }

    fn worker(self: Arc<Self>, rx: Receiver<Job>) {
        {
            let (lock, cv) = &self.want_model;
            let _g = cv.wait_while(lock.lock().unwrap(), |want| !*want).unwrap();
        }
        let mut transcriber = match self.load_transcriber() {
            Ok(t) => {
                let (device, name) = (t.device.clone(), t.name.clone());
                self.set_model(|s| {
                    s.status = "ready".into();
                    s.device = Some(device);
                    s.name = Some(name);
                });
                Some(t)
            }
            Err(e) => {
                log::error!("speech model failed: {e:#}");
                self.set_model(|s| {
                    s.status = "failed".into();
                    s.error = Some(format!("Could not load speech model: {e:#}"));
                });
                None
            }
        };
        for job in rx {
            self.process(transcriber.as_mut(), job);
            self.pending.fetch_sub(1, Ordering::SeqCst);
            self.emit(Event::State);
        }
    }

    fn process(&self, transcriber: Option<&mut Transcriber>, job: Job) {
        let prompt = {
            let mut slot = self.meeting.lock();
            let m = slot.as_mut().filter(|m| m.id == job.meeting);
            match m {
                Some(m) => {
                    m.stats.heard += 1;
                    [m.prompt.as_str(), m.last_text.get(&job.label).map(|s| s.as_str()).unwrap_or("")]
                        .iter().filter(|s| !s.is_empty()).cloned().collect::<Vec<_>>().join(" ")
                }
                None => String::new(),
            }
        };
        let result = match transcriber {
            Some(t) => t.transcribe(&job.audio, &prompt),
            None => Err(anyhow::anyhow!(self.model.lock().error.clone().unwrap_or_default())),
        };
        let mut slot = self.meeting.lock();
        let mut m = slot.as_mut().filter(|m| m.id == job.meeting);
        let mut text = match result {
            Ok(t) => {
                if let Some(m) = m.as_mut() {
                    m.stats.transcribed += 1;
                }
                t
            }
            Err(e) => {
                log::warn!("transcribe failed: {e:#}");
                if let Some(m) = m.as_mut() {
                    m.stats.failed += 1;
                    m.error = Some(format!("transcribe failed: {e:#}"));
                    self.save_meta(m, serde_json::Value::Null);
                }
                return;
            }
        };
        if let Some(m) = m.as_mut() {
            if !text.is_empty() && job.label == "remote" {
                m.recent_remote.retain(|(o, _)| job.offset - o < 30.0);
                m.recent_remote.push((job.offset, text.clone()));
            } else if !text.is_empty() && job.label == "me" && is_echo(&m.recent_remote, job.offset, &text) {
                text.clear();
            }
            if !text.is_empty() {
                let tail: String = text.chars().rev().take(200).collect::<Vec<_>>().into_iter().rev().collect();
                m.last_text.insert(job.label.clone(), tail);
            }
            self.save_meta(m, serde_json::Value::Null);
        }
        drop(slot);
        if text.is_empty() {
            return;
        }
        let clock = (job.started + chrono::Duration::milliseconds((job.offset * 1000.0) as i64)).format("%H:%M:%S").to_string();
        let line = Line {
            offset: (job.offset * 10.0).round() / 10.0,
            end: Some(((job.offset + job.audio.len() as f64 / RATE as f64) * 10.0).round() / 10.0),
            clock,
            src: job.label,
            text,
        };
        store::append_line(&job.meeting, &line);
        self.emit(Event::Line(line));
    }
}

fn stop_sources(sources: Vec<SourceHandle>) {
    for s in &sources {
        s.stop.store(true, Ordering::SeqCst);
    }
    for mut s in sources {
        if let Some(t) = s.thread.take() {
            let _ = t.join();
        }
    }
}

/// Updates the meeting's call state; true if it changed.
fn poll_call(m: &mut Meeting) -> bool {
    let apps = audio::mic_users();
    let in_call = apps.as_ref().map(|a| !a.is_empty()).unwrap_or(true); // can't tell: behave like a call
    let app = apps.and_then(|a| a.into_iter().next());
    let changed = (in_call, &app) != (m.in_call, &m.call_app);
    m.in_call = in_call;
    m.call_app = app;
    changed
}

/// On speakers, the mic re-hears the remote side. Spot those copies.
fn is_echo(recent_remote: &[(f64, String)], offset: f64, text: &str) -> bool {
    let words = |s: &str| -> Vec<String> {
        s.split_whitespace().map(|w| w.trim_matches(|c: char| ".,!?".contains(c)).to_lowercase()).collect()
    };
    let w = words(text);
    if w.len() < 4 {
        return false; // too short to tell an echo from agreement ("sounds good")
    }
    recent_remote.iter().any(|(o, rt)| {
        if (o - offset).abs() > 6.0 {
            return false;
        }
        let r = words(rt);
        let common = w.iter().filter(|x| r.contains(x)).count();
        2.0 * common as f64 / (w.len() + r.len()) as f64 > 0.75
    })
}
