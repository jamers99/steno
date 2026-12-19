//! Recording engine: capture → voice detection → Whisper (+ who's speaking) → transcript.
//!
//! One meeting at a time. The speech model is loaded when a meeting starts and unloaded
//! after a while with nothing to do, so the service costs nothing between meetings.
//! Listeners (UIs) hear about every state change and transcript line.
//!
//! Nothing is lost if the app dies: audio is written to disk as it's captured
//! (archive.rs) and each line as it's transcribed. On the next start, a meeting that was
//! still recording is marked interrupted and the audio not yet transcribed is.
//!
//! Modes:
//! - `auto`: mic + speaker audio; lines are "me"/"remote" while another app (a call)
//!   is using the mic, "room" otherwise (speaker audio is ignored outside a call)
//! - `call`: always mic ("me") + speaker audio ("remote")
//! - `room`: mic only ("room")

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Result;
use chrono::{DateTime, Local};
use crossbeam_channel::{Receiver, Sender, select_biased, unbounded};
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::json;

use crate::archive::{self, AudioWriter};
use crate::audio::{self, Kind, RATE};
use crate::finalize;
use crate::speakers::{self, Embedder, Tracker};
use crate::speech::{self, FRAME, FRAME_SEC, Segmenter, Transcriber};
use crate::store::{self, Line};

pub const MAX_SEGMENT_SECS: f64 = 20.0; // force a cut every 20 s
const CALL_POLL: Duration = Duration::from_secs(3);
const DEFAULT_MODEL_IDLE_MINUTES: f64 = 15.0;
pub const MARK_TAGS: &[&str] = &["action", "decision", "important"];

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
#[cfg_attr(not(feature = "gui"), allow(dead_code))] // the window app shows them all
pub enum Event {
    State,
    Line(Line),
    Started { by: String },
    Stopped { id: String, lines: usize },
    Recovered { id: String, title: String, lines: usize },
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Stats {
    pub heard: usize,
    pub transcribed: usize,
    pub failed: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub meeting: String,
    pub progress: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Snapshot {
    pub status: &'static str, // idle | recording | muted
    pub model_status: String, // unloaded | downloading | loading | ready | failed
    pub model_progress: Option<f32>,
    pub model_error: Option<String>,
    pub device: Option<String>,
    pub model: Option<String>,
    pub pending: usize,
    pub meeting_id: Option<String>,
    pub meeting_dir: Option<String>,
    pub title: Option<String>,
    pub mode: Option<Mode>,
    pub in_call: bool,
    pub call_app: Option<String>,
    pub started_by: Option<String>,
    pub started_at: Option<String>,
    pub elapsed_secs: u64,
    pub lines: usize,
    pub stats: Stats,
    pub error: Option<String>,
    /// Meetings whose leftover audio is being transcribed after a crash.
    pub recovering: Vec<String>,
    /// The after-meeting pass that improves a transcript, while it runs.
    pub finalizing: Option<Progress>,
    /// The most recent meeting, if it was cut short by a crash and can be continued.
    pub resumable: Option<String>,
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
    prompt: String,
    sources: Vec<SourceHandle>,
    muted: bool,
    in_call: bool,
    call_app: Option<String>,
    stats: Stats,
    lines: usize,
    error: Option<String>,
    last_text: HashMap<String, String>,
    recent_remote: Vec<(f64, String)>,
    tracker: Tracker,
    stop: Arc<AtomicBool>,
}

impl Meeting {
    /// Seconds since the meeting started (wall clock, so a resumed meeting's times stay right).
    fn elapsed(&self) -> f64 {
        (Local::now() - self.started).num_milliseconds().max(0) as f64 / 1000.0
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

/// The models the transcription thread owns. Loaded on demand.
#[derive(Default)]
pub struct Models {
    pub transcriber: Option<Transcriber>,
    embedder: Option<Embedder>,
    embedder_failed: bool,
    last_used: Option<Instant>,
}

impl Models {
    /// The speaker model, loaded the first time it's needed (None if it can't be).
    pub fn embedder(&mut self) -> Option<&Embedder> {
        if self.embedder.is_none() && !self.embedder_failed && speakers::enabled() {
            match Embedder::load() {
                Ok(e) => self.embedder = Some(e),
                Err(e) => {
                    log::warn!("speaker identification unavailable: {e:#}");
                    self.embedder_failed = true;
                }
            }
        }
        self.embedder.as_ref()
    }
}

/// Work for the transcription thread that isn't live audio (recovery, the after-meeting
/// pass). Live audio always goes first.
pub type Task = Box<dyn FnOnce(&Engine, &mut Models) + Send>;

enum Msg {
    Job(Job),
    Warm,
}

type Listener = Box<dyn Fn(&Event) + Send + Sync>;

pub struct Engine {
    meeting: Mutex<Option<Meeting>>,
    model: Mutex<ModelState>,
    live: Sender<Msg>,
    tasks: Sender<Task>,
    pending: AtomicUsize,
    listeners: Mutex<Vec<Listener>>,
    recovering: Mutex<Vec<String>>,
    pub(crate) finalizing: Mutex<Option<Progress>>,
}

pub fn clock_at(started: DateTime<Local>, offset: f64) -> String {
    (started + chrono::Duration::milliseconds((offset * 1000.0) as i64)).format("%H:%M:%S").to_string()
}

pub fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

pub fn started_at(meta: &serde_json::Map<String, serde_json::Value>) -> DateTime<Local> {
    DateTime::parse_from_rfc3339(&store::meta_str(meta, "started_at"))
        .map(|d| d.with_timezone(&Local))
        .unwrap_or_else(|_| Local::now())
}

/// The transcript label for audio from an archived source, in a meeting whose meta is `meta`.
pub fn label_for_source(source: &str, meta: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    let mode = store::meta_str(meta, "mode");
    let in_call = meta.get("in_call").and_then(|v| v.as_bool()).unwrap_or(false);
    match source {
        "mic" if mode == "room" || (mode == "auto" && !in_call) => Some("room".into()),
        "mic" => Some("me".into()),
        "monitor" if mode == "call" || in_call => Some("remote".into()),
        "monitor" => None,
        other => Some(other.to_string()),
    }
}

impl Engine {
    /// `preload`: load the speech model now rather than when the first meeting starts.
    pub fn new(preload: bool) -> Arc<Self> {
        let (tx, rx) = unbounded();
        let (ttx, trx) = unbounded();
        let engine = Arc::new(Self {
            meeting: Mutex::new(None),
            model: Mutex::new(ModelState { status: "unloaded".into(), progress: None, error: None, device: None, name: None }),
            live: tx,
            tasks: ttx,
            pending: AtomicUsize::new(0),
            listeners: Mutex::new(vec![]),
            recovering: Mutex::new(vec![]),
            finalizing: Mutex::new(None),
        });
        let e = engine.clone();
        std::thread::Builder::new().name("transcriber".into()).spawn(move || e.worker(rx, trx)).unwrap();
        if preload {
            let _ = engine.live.send(Msg::Warm);
        }
        engine
    }

    pub fn subscribe(&self, f: impl Fn(&Event) + Send + Sync + 'static) {
        self.listeners.lock().push(Box::new(f));
    }

    pub(crate) fn emit(&self, ev: Event) {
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
        let recovering = self.recovering.lock().clone();
        let finalizing = self.finalizing.lock().clone();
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
            meeting_dir: None,
            title: None,
            mode: None,
            in_call: false,
            call_app: None,
            started_by: None,
            started_at: None,
            elapsed_secs: 0,
            lines: 0,
            stats: Stats::default(),
            error: None,
            recovering,
            finalizing,
            resumable: None,
        };
        match m.as_ref() {
            Some(m) => {
                s.status = if m.muted { "muted" } else { "recording" };
                s.meeting_id = Some(m.id.clone());
                s.meeting_dir = Some(store::meeting_dir(&m.id).display().to_string());
                s.title = m.title.clone();
                s.mode = Some(m.mode);
                s.in_call = m.in_call;
                s.call_app = m.call_app.clone();
                s.started_by = Some(m.started_by.clone());
                s.started_at = Some(m.started.to_rfc3339());
                s.elapsed_secs = m.elapsed() as u64;
                s.lines = m.lines;
                s.stats = m.stats.clone();
                s.error = m.error.clone();
            }
            None => {
                s.resumable = store::latest_meeting_id().filter(|id| {
                    store::get_meta(id).get("interrupted").and_then(|v| v.as_bool()) == Some(true)
                        && !s.recovering.contains(id)
                });
            }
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

    /// Starts a meeting, or with `resume` continues the most recent one (after a crash, or
    /// stopped by mistake) under the same id.
    pub fn start(self: &Arc<Self>, mode: Mode, title: &str, vocabulary: &str, started_by: &str,
                 test_inputs: &[(String, String)], resume: bool) -> Result<String> {
        let id;
        {
            let mut slot = self.meeting.lock();
            if slot.is_some() {
                anyhow::bail!("A meeting is already being recorded.");
            }
            let (started, title, vocabulary, mode) = if resume {
                id = store::latest_meeting_id().ok_or_else(|| anyhow::anyhow!("There's no meeting to continue."))?;
                anyhow::ensure!(!self.recovering.lock().contains(&id),
                                "'{id}' is still being recovered; try again in a minute.");
                anyhow::ensure!(self.finalizing.lock().as_ref().is_none_or(|f| f.meeting != id),
                                "'{id}' is still being improved after the meeting; try again in a minute.");
                let meta = store::get_meta(&id);
                // Earlier audio goes back to chunks, so the whole meeting ends up in one file.
                archive::uncompress(&id)?;
                let t = store::meta_str(&meta, "title");
                let v = store::meta_str(&meta, "vocabulary");
                let mode = Mode::parse(&store::meta_str(&meta, "mode")).unwrap_or(mode);
                store::update_meta(&id, json!({ "status": "recording", "interrupted": false, "final": null,
                                                "resumed_at": Local::now().to_rfc3339() }));
                (started_at(&meta), t, v, mode)
            } else {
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
                (started, title.to_string(), vocabulary.to_string(), mode)
            };
            let mut m = Meeting {
                id: id.clone(),
                mode,
                title: (!title.is_empty()).then(|| title.clone()),
                started_by: started_by.into(),
                started,
                prompt: speech::vocabulary_prompt(&vocabulary),
                sources: vec![],
                muted: false,
                in_call: mode == Mode::Call,
                call_app: None,
                stats: Stats::default(),
                lines: store::read_lines(&id).len(),
                error: None,
                last_text: HashMap::new(),
                recent_remote: vec![],
                tracker: Tracker::load(&id),
                stop: Arc::new(AtomicBool::new(false)),
            };
            if test_inputs.is_empty() {
                if mode == Mode::Auto {
                    poll_call(&mut m);
                }
                m.sources = self.open_sources(&m);
            } else {
                for (label, path) in test_inputs {
                    m.sources.push(self.spawn_source(None, Some(label.clone()), Some(path.clone()), m.elapsed(), &m.id));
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
        let _ = self.live.send(Msg::Warm);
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

    /// Adds a marker (action item, decision, important) at the current moment.
    pub fn mark(&self, tag: &str) -> Result<Line> {
        let tag = tag.trim().to_lowercase();
        anyhow::ensure!(MARK_TAGS.contains(&tag.as_str()), "tag must be one of: {}", MARK_TAGS.join(", "));
        let line = {
            let mut slot = self.meeting.lock();
            let m = slot.as_mut().ok_or_else(|| anyhow::anyhow!("No meeting is being recorded."))?;
            let offset = round1(m.elapsed());
            let line = Line { offset, end: Some(offset), clock: clock_at(m.started, offset), src: "mark".into(),
                              speaker: None, text: tag };
            store::append_line(&m.id, &line);
            m.lines += 1;
            line
        };
        self.emit(Event::Line(line.clone()));
        self.emit(Event::State);
        Ok(line)
    }

    /// Stop recording and wait for in-flight speech to be transcribed. Then, in the
    /// background, the audio is compressed and the after-meeting pass improves the transcript.
    pub fn stop(self: &Arc<Self>) -> Option<(String, u64, usize)> {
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
        m.tracker.save(&m.id);
        let lines = store::read_lines(&m.id).len();
        let minutes = (stopped - m.started).num_minutes().max(0) as u64;
        self.emit(Event::Stopped { id: m.id.clone(), lines });
        self.emit(Event::State);
        self.after_meeting(&m.id);
        Some((m.id, minutes, lines))
    }

    /// Compresses the audio, then queues the after-meeting pass.
    fn after_meeting(self: &Arc<Self>, id: &str) {
        let (e, id) = (self.clone(), id.to_string());
        std::thread::spawn(move || {
            if let Err(err) = archive::compress(&id) {
                log::error!("{id}: compressing audio failed: {err:#}");
            }
            finalize::queue(&e, &id);
        });
    }

    // --- recovery

    /// Meetings left "recording" by a crash: marks them interrupted, transcribes the audio
    /// heard after their last line, then finishes them like a normal stop.
    pub fn recover(self: &Arc<Self>) {
        for id in store::list_meeting_ids() {
            let status = store::meta_str(&store::get_meta(&id), "status");
            if matches!(status.as_str(), "recording" | "recovering" | "interrupted") {
                let (e, id) = (self.clone(), id.clone());
                self.recovering.lock().push(id.clone());
                std::thread::spawn(move || {
                    let lines = e.recover_one(&id).unwrap_or_else(|err| {
                        log::error!("{id}: recovery failed: {err:#}");
                        store::update_meta(&id, json!({ "status": "stopped", "interrupted": true,
                                                        "error": format!("recovery failed: {err:#}") }));
                        0
                    });
                    e.recovering.lock().retain(|r| *r != id);
                    let title = store::meta_str(&store::get_meta(&id), "title");
                    e.emit(Event::Recovered { id: id.clone(), title, lines });
                    e.emit(Event::State);
                    e.after_meeting(&id);
                });
            }
        }
        self.emit(Event::State);
        archive::apply_retention(None);
    }

    fn recover_one(self: &Arc<Self>, id: &str) -> Result<usize> {
        let meta = store::get_meta(id);
        let started = started_at(&meta);
        store::update_meta(id, json!({ "status": "recovering", "interrupted": true }));
        let lines = store::read_lines(id);
        let tracker = Arc::new(Mutex::new(Tracker::load(id)));
        let prompt = speech::vocabulary_prompt(&store::meta_str(&meta, "vocabulary"));
        let mut added = 0;
        let mut last_end = lines.last().and_then(|l| l.end).unwrap_or(0.0);
        for source in archive::sources(id) {
            let Some(label) = label_for_source(&source, &meta) else { continue };
            // Where live transcription of this source got to.
            let done = lines.iter().filter(|l| l.src == label).filter_map(|l| l.end).fold(0.0, f64::max);
            last_end = last_end.max(archive::duration(id, &source));
            let mut seg = Segmenter::new(MAX_SEGMENT_SECS);
            let mut segments = vec![];
            archive::stream(id, &source, done, FRAME, |offset, frame| {
                if let Some(s) = seg.push(offset, frame) {
                    segments.push(s);
                }
                true
            })?;
            segments.extend(seg.finish());
            log::info!("{id}: recovering {} utterances of {source} after {done:.0}s", segments.len());
            let (tx, rx) = unbounded();
            for (offset, audio) in segments {
                let (id, label, prompt, tracker, tx) = (id.to_string(), label.clone(), prompt.clone(), tracker.clone(), tx.clone());
                self.run_task(Box::new(move |e: &Engine, models: &mut Models| {
                    let speaker_id = speakers::enabled() && label != "me";
                    let mut tr = tracker.lock();
                    let lines = e.transcribe_segment(models, started, &label, offset, &audio, &prompt,
                                                     if speaker_id { Some(&mut tr) } else { None });
                    let lines = lines.unwrap_or_default();
                    for l in &lines {
                        store::append_line(&id, l);
                    }
                    let _ = tx.send(lines.len());
                }));
            }
            drop(tx);
            added += rx.iter().sum::<usize>();
        }
        tracker.lock().save(id);
        let stopped = started + chrono::Duration::milliseconds((last_end * 1000.0) as i64);
        store::update_meta(id, json!({ "status": "stopped", "interrupted": true,
                                       "stopped_at": stopped.to_rfc3339(),
                                       "recovered_at": Local::now().to_rfc3339(), "recovered_lines": added }));
        Ok(added)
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
        let source_name = match (label, kind) {
            (Some(l), _) => l.to_string(),
            (None, Some(Kind::Mic)) => "mic".into(),
            _ => "monitor".into(),
        };
        let mut writer = AudioWriter::new(meeting, &source_name, base_offset);
        let mut seg = Segmenter::new(MAX_SEGMENT_SECS);

        let mut reader: Box<dyn FnMut(&mut [f32]) -> Result<bool>> = match test_file {
            Some(path) => {
                let mut wav = hound::WavReader::open(path)?;
                let spec = wav.spec();
                anyhow::ensure!(spec.sample_rate == RATE && spec.channels == 1 && spec.bits_per_sample == 16,
                                "test input must be 16 kHz mono 16-bit WAV");
                let samples: Vec<f32> = wav.samples::<i16>().filter_map(|s| s.ok()).map(|s| s as f32 / 32768.0).collect();
                let speed: f64 = store::env_f64("TEST_SPEED", 1.0);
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
        let mut frame_idx = 0usize;
        while !stop.load(Ordering::SeqCst) {
            if !reader(&mut frame)? {
                break;
            }
            writer.write(&frame);
            if let Some((offset, audio)) = seg.push(base_offset + frame_idx as f64 * FRAME_SEC, &frame) {
                self.enqueue(meeting, kind, label, offset, audio);
            }
            frame_idx += 1;
        }
        if let Some((offset, audio)) = seg.finish() {
            self.enqueue(meeting, kind, label, offset, audio);
        }
        Ok(())
    }

    fn test_source_done(self: &Arc<Self>, meeting: &str) {
        let all_done = self.meeting.lock().as_ref().filter(|m| m.id == meeting).map(|m| {
            m.sources.iter().filter(|s| s.thread.as_ref().is_some_and(|t| !t.is_finished())).count() <= 1
        });
        if all_done == Some(true) && store::env("TEST_KEEP_RUNNING").is_none() {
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
        let _ = self.live.send(Msg::Job(Job { meeting: m.id.clone(), started: m.started, label, offset, audio }));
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

    /// Queues work for the transcription thread (it runs after any live audio).
    pub fn run_task(&self, task: Task) {
        let _ = self.tasks.send(task);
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

    /// Makes sure the speech model is loaded (loading it if needed).
    pub fn ensure_transcriber(&self, models: &mut Models) {
        models.last_used = Some(Instant::now());
        if models.transcriber.is_some() {
            return;
        }
        match self.load_transcriber() {
            Ok(t) => {
                let (device, name) = (t.device.clone(), t.name.clone());
                self.set_model(|s| {
                    s.status = "ready".into();
                    s.error = None;
                    s.device = Some(device);
                    s.name = Some(name);
                });
                models.transcriber = Some(t);
            }
            Err(e) => {
                log::error!("speech model failed: {e:#}");
                self.set_model(|s| {
                    s.status = "failed".into();
                    s.error = Some(format!("Could not load speech model: {e:#}"));
                });
            }
        }
    }

    fn worker(self: Arc<Self>, live: Receiver<Msg>, tasks: Receiver<Task>) {
        let idle = Duration::from_secs_f64(store::env_f64("MODEL_IDLE_MINUTES", DEFAULT_MODEL_IDLE_MINUTES) * 60.0);
        let mut models = Models::default();
        let mut failed_at: Option<Instant> = None;
        loop {
            let msg = select_biased! {
                recv(live) -> m => m.ok().map(Ok),
                recv(tasks) -> t => t.ok().map(Err),
                default(Duration::from_secs(20)) => None,
            };
            match msg {
                Some(Ok(Msg::Warm)) => {
                    failed_at = None;
                    self.ensure_transcriber(&mut models);
                }
                Some(Ok(Msg::Job(job))) => {
                    // After a failed load, retry at most once a minute rather than per utterance.
                    if models.transcriber.is_none() && failed_at.is_none_or(|t| t.elapsed() > Duration::from_secs(60)) {
                        self.ensure_transcriber(&mut models);
                        failed_at = models.transcriber.is_none().then(Instant::now);
                    }
                    self.process(&mut models, job);
                    self.pending.fetch_sub(1, Ordering::SeqCst);
                    self.emit(Event::State);
                }
                Some(Err(task)) => {
                    task(&self, &mut models);
                    models.last_used = Some(Instant::now());
                }
                None => {
                    let busy = self.meeting.lock().is_some() || !tasks.is_empty() || self.finalizing.lock().is_some();
                    let stale = models.last_used.is_none_or(|t| t.elapsed() >= idle);
                    if (models.transcriber.is_some() || models.embedder.is_some()) && !busy && stale {
                        log::info!("unloading models after {:.0} idle minutes", idle.as_secs_f64() / 60.0);
                        models.transcriber = None;
                        models.embedder = None;
                        self.set_model(|s| {
                            s.status = "unloaded".into();
                            s.progress = None;
                        });
                    }
                }
            }
        }
    }

    /// Transcribes one utterance. Given a tracker, works out who said each part of it, and
    /// returns a line per speaker turn; else one line. Empty means nothing was said.
    #[allow(clippy::too_many_arguments)]
    pub fn transcribe_segment(&self, models: &mut Models, started: DateTime<Local>, label: &str, offset: f64,
                              audio: &[f32], prompt: &str, tracker: Option<&mut Tracker>) -> Result<Vec<Line>> {
        if models.transcriber.is_none() {
            self.ensure_transcriber(models);
        }
        models.last_used = Some(Instant::now());
        let t = models.transcriber.as_mut()
            .ok_or_else(|| anyhow::anyhow!(self.model.lock().error.clone().unwrap_or_else(|| "no speech model".into())))?;
        let pieces = t.transcribe_pieces(audio, prompt, true, tracker.is_some())?;
        if pieces.is_empty() {
            return Ok(vec![]);
        }
        let end = audio.len() as f64 / RATE as f64;
        let Some(tr) = tracker else {
            return Ok(vec![Line { offset: round1(offset), end: Some(round1(offset + end)), clock: clock_at(started, offset),
                                  src: label.to_string(), speaker: None, text: speech::join(&pieces) }]);
        };
        let turns = match models.embedder() {
            Some(e) => speakers::turns(e, audio),
            None => vec![speakers::Turn { start: 0.0, end, embedding: None }],
        };
        let who: Vec<String> = turns.iter()
            .map(|t| tr.assign(label, t.embedding.as_deref(), offset + t.start, offset + t.end))
            .collect();
        Ok(speakers::split_words(&turns, &who, &pieces).into_iter().map(|(start, stop, speaker, text)| Line {
            offset: round1(offset + start), end: Some(round1(offset + stop)), clock: clock_at(started, offset + start),
            src: label.to_string(), speaker: Some(speaker), text,
        }).collect())
    }

    fn process(&self, models: &mut Models, job: Job) {
        let speaker_id = speakers::enabled() && job.label != "me";
        // Who's speaking is worked out outside the meeting lock, on a copy of the speakers
        // heard so far (a few small vectors).
        let (prompt, mut tracker) = {
            let mut slot = self.meeting.lock();
            match slot.as_mut().filter(|m| m.id == job.meeting) {
                Some(m) => {
                    m.stats.heard += 1;
                    let prompt = [m.prompt.as_str(), m.last_text.get(&job.label).map(|s| s.as_str()).unwrap_or("")]
                        .iter().filter(|s| !s.is_empty()).cloned().collect::<Vec<_>>().join(" ");
                    (prompt, speaker_id.then(|| m.tracker.clone()))
                }
                None => (String::new(), None),
            }
        };
        if models.transcriber.is_none() {
            // Loading failed (ensure_transcriber was tried in the worker): count it as failed.
            let mut slot = self.meeting.lock();
            if let Some(m) = slot.as_mut().filter(|m| m.id == job.meeting) {
                m.stats.failed += 1;
                m.error = self.model.lock().error.clone();
            }
            return;
        }
        let result = self.transcribe_segment(models, job.started, &job.label, job.offset, &job.audio, &prompt,
                                             tracker.as_mut());
        let mut slot = self.meeting.lock();
        let mut m = slot.as_mut().filter(|m| m.id == job.meeting);
        let mut lines = match result {
            Ok(l) => {
                if let Some(m) = m.as_mut() {
                    m.stats.transcribed += 1;
                }
                l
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
        if let (Some(m), false) = (m.as_mut(), lines.is_empty()) {
            let text = lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" ");
            if job.label == "remote" {
                m.recent_remote.retain(|(o, _)| job.offset - o < 30.0);
                m.recent_remote.push((job.offset, text.clone()));
            } else if job.label == "me" && is_echo(&m.recent_remote, job.offset, &text) {
                lines.clear();
            }
            if !lines.is_empty() {
                let tail: String = text.chars().rev().take(200).collect::<Vec<_>>().into_iter().rev().collect();
                m.last_text.insert(job.label.clone(), tail);
                if let Some(t) = tracker.take() {
                    m.tracker = t;
                    m.tracker.save(&m.id);
                }
                m.lines += lines.len();
            }
            self.save_meta(m, serde_json::Value::Null);
        }
        drop(slot);
        for line in lines {
            store::append_line(&job.meeting, &line);
            self.emit(Event::Line(line));
        }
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
