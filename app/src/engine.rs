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
use crate::audio::{self, Device, Devices, Kind, RATE};
use crate::diarize::{self, Diarizer, Span};
use crate::finalize;
use crate::speakers::{self, Tracker};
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

#[derive(Debug, Clone, Default, Serialize)]
pub struct Snapshot {
    pub version: &'static str,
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
    /// The mic being recorded.
    pub mic: Option<String>,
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

impl Snapshot {
    pub fn model_loading(&self) -> bool {
        matches!(self.model_status.as_str(), "downloading" | "loading")
    }
}

/// Where a source's audio comes from: a device (its id, or None for the default one), or
/// (tests) a WAV file with its own label.
enum Input {
    Device(Kind, Option<String>),
    File(String, String),
}

impl Input {
    /// The name its audio is saved under.
    fn name(&self) -> String {
        match self {
            Input::Device(Kind::Mic, _) => "mic".into(),
            Input::Device(..) => "monitor".into(),
            Input::File(label, _) => label.clone(),
        }
    }
}

struct SourceHandle {
    /// The device it records, if it isn't a test file.
    device: Option<(Kind, Option<String>)>,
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
    /// The devices to record: the ones the call uses, or None for the default.
    call_mic: Option<String>,
    call_speaker: Option<String>,
    mic: Option<String>,
    stats: Stats,
    lines: usize,
    error: Option<String>,
    recent_remote: Vec<(f64, String)>,
    tracker: Tracker,
    stop: Arc<AtomicBool>,
}

impl Meeting {
    /// Seconds since the meeting started (wall clock, so a resumed meeting's times stay right).
    fn elapsed(&self) -> f64 {
        (Local::now() - self.started).num_milliseconds().max(0) as f64 / 1000.0
    }

    /// The device to record, or None for the default one.
    fn device(&self, kind: Kind) -> &Option<String> {
        if kind == Kind::Mic { &self.call_mic } else { &self.call_speaker }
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
    diarizer: Option<Diarizer>,
    diarizer_failed: bool,
    last_used: Option<Instant>,
}

impl Models {
    /// The speaker models, loaded the first time they're needed (None if they can't be).
    fn diarizer(&mut self) -> Option<&Diarizer> {
        if self.diarizer.is_none() && !self.diarizer_failed && speakers::enabled() {
            match Diarizer::load() {
                Ok(d) => self.diarizer = Some(d),
                Err(e) => {
                    log::warn!("speaker identification unavailable: {e:#}");
                    self.diarizer_failed = true;
                }
            }
        }
        self.diarizer.as_ref()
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

/// The transcript label for audio from a source ("mic", "monitor", or a test input's own
/// label). None: drop it (speaker audio outside a call is music, videos...).
pub fn label_for(source: &str, mode: Mode, in_call: bool) -> Option<String> {
    let in_call = mode == Mode::Call || (mode == Mode::Auto && in_call);
    match source {
        "mic" => Some(if in_call { "me" } else { "room" }.into()),
        "monitor" => in_call.then(|| "remote".into()),
        test => Some(test.into()),
    }
}

/// The label for an archived source of a finished meeting, given its live transcript. It was
/// a call if any of it was: people hang up before they stop the recording.
pub fn label_in(source: &str, meta: &serde_json::Map<String, serde_json::Value>, live: &[Line]) -> Option<String> {
    let mode = Mode::parse(&store::meta_str(meta, "mode")).unwrap_or(Mode::Auto);
    let in_call = meta.get("in_call").and_then(|v| v.as_bool()).unwrap_or(false);
    label_for(source, mode, in_call || live.iter().any(|l| l.src == "remote"))
}

/// A transcript line spoken from `start` to `end` seconds into the meeting.
pub fn spoken(started: DateTime<Local>, src: &str, start: f64, end: f64, speaker: Option<String>, text: String) -> Line {
    Line { offset: round1(start), end: Some(round1(end)), clock: clock_at(started, start), src: src.into(), speaker, text }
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
            version: crate::VERSION,
            status: "idle",
            model_status: status,
            model_progress: progress,
            model_error: error,
            device,
            model: name,
            pending: self.pending.load(Ordering::Relaxed),
            recovering,
            finalizing,
            ..Default::default()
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
                s.mic = m.mic.clone();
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

    /// The meeting being recorded, without the rest of the snapshot.
    pub fn meeting_id(&self) -> Option<String> {
        self.meeting.lock().as_ref().map(|m| m.id.clone())
    }

    fn save_meta(&self, m: &Meeting, extra: serde_json::Value) {
        let model = self.model.lock();
        store::update_meta(&m.id, json!({
            "mode": m.mode, "in_call": m.in_call, "call_app": m.call_app, "mic": m.mic, "muted": m.muted,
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
                call_mic: None,
                call_speaker: None,
                mic: None,
                stats: Stats::default(),
                lines: store::lines_as_heard(&id).len(),
                error: None,
                recent_remote: vec![],
                tracker: Tracker::load(&id),
                stop: Arc::new(AtomicBool::new(false)),
            };
            if test_inputs.is_empty() {
                update_devices(&mut m, &audio::devices());
                m.sources = self.open_sources(&m);
            } else {
                for (label, path) in test_inputs {
                    m.sources.push(self.spawn_source(Input::File(label.clone(), path.clone()), m.elapsed(), &m.id));
                }
            }
            if test_inputs.is_empty() {
                let e = self.clone();
                let stop = m.stop.clone();
                let mid = m.id.clone();
                std::thread::spawn(move || e.watch_devices(mid, stop));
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
        kinds.iter().map(|&k| self.spawn_source(Input::Device(k, m.device(k).clone()), m.elapsed(), &m.id)).collect()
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

    /// Renames a meeting, the live one included.
    pub fn set_title(&self, id: &str, title: &str) {
        if let Some(m) = self.meeting.lock().as_mut().filter(|m| m.id == id) {
            m.title = Some(title.to_string());
        }
        store::update_meta(id, json!({ "title": title }));
        self.emit(Event::State);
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
        let lines = store::lines_as_heard(&m.id).len();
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
            let meta = store::get_meta(&id);
            let status = store::meta_str(&meta, "status");
            if status == "stopped" && finalize::was_cut_short(&meta) {
                self.after_meeting(&id);
            }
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
        let lines = store::lines_as_heard(id);
        let tracker = Arc::new(Mutex::new(Tracker::load(id)));
        let prompt = speech::vocabulary_prompt(&store::meta_str(&meta, "vocabulary"));
        let mut added = 0;
        let mut last_end = lines.last().and_then(|l| l.end).unwrap_or(0.0);
        for source in archive::sources(id) {
            let Some(label) = label_in(&source, &meta, &lines) else { continue };
            // Where live transcription of this source got to.
            let done = lines.iter().filter(|l| l.same_side(&label)).filter_map(|l| l.end).fold(0.0, f64::max);
            last_end = last_end.max(archive::duration(id, &source));
            let mut segments = vec![];
            archive::utterances(id, &source, done, MAX_SEGMENT_SECS, |o, a| {
                segments.push((o, a));
                Ok(())
            })?;
            log::info!("{id}: recovering {} utterances of {source} after {done:.0}s", segments.len());
            let (tx, rx) = unbounded();
            for (offset, audio) in segments {
                let (id, label, prompt, tracker, tx) = (id.to_string(), label.clone(), prompt.clone(), tracker.clone(), tx.clone());
                self.run_task(Box::new(move |e: &Engine, models: &mut Models| {
                    let mut tr = tracker.lock();
                    let lines = e.transcribe_segment(models, started, &label, offset, &audio, &prompt,
                                                     speakers::enabled().then_some(&mut *tr));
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

    fn spawn_source(self: &Arc<Self>, input: Input, base_offset: f64, meeting: &str) -> SourceHandle {
        let stop = Arc::new(AtomicBool::new(false));
        let (e, s, mid) = (self.clone(), stop.clone(), meeting.to_string());
        let device = match &input {
            Input::Device(kind, id) => Some((*kind, id.clone())),
            Input::File(..) => None,
        };
        let thread = std::thread::Builder::new()
            .name(format!("src-{}", input.name()))
            .spawn(move || {
                if let Err(err) = e.run_source(&input, base_offset, &mid, &s) {
                    if !s.load(Ordering::SeqCst) {
                        log::error!("capture failed: {err:#}");
                        if let Some(m) = e.meeting.lock().as_mut().filter(|m| m.id == mid) {
                            m.error = Some(format!("{}: {err:#}", input.name()));
                        }
                        e.emit(Event::State);
                    }
                }
                if matches!(input, Input::File(..)) {
                    e.test_source_done(&mid);
                }
            })
            .unwrap();
        SourceHandle { device, stop, thread: Some(thread) }
    }

    fn run_source(&self, input: &Input, base_offset: f64, meeting: &str, stop: &AtomicBool) -> Result<()> {
        let source = input.name();
        let mut writer = AudioWriter::new(meeting, &source, base_offset);
        let mut seg = Segmenter::new(MAX_SEGMENT_SECS);

        let mut reader: Box<dyn FnMut(&mut [f32]) -> Result<bool>> = match input {
            Input::File(_, path) => {
                let mut wav = hound::WavReader::open(path)?;
                let spec = wav.spec();
                anyhow::ensure!(spec.sample_rate == RATE && spec.channels == 1 && spec.bits_per_sample == 16,
                                "test input must be 16 kHz mono 16-bit WAV");
                let samples: Vec<f32> = wav.samples::<i16>().filter_map(|s| s.ok()).map(audio::sample).collect();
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
            Input::Device(kind, device) => {
                let mut cap = audio::open_capture(*kind, device.as_deref())?;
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
                self.enqueue(meeting, &source, offset, audio);
            }
            frame_idx += 1;
        }
        if let Some((offset, audio)) = seg.finish() {
            self.enqueue(meeting, &source, offset, audio);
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

    fn enqueue(&self, meeting: &str, source: &str, offset: f64, audio: Vec<f32>) {
        let slot = self.meeting.lock();
        let Some(m) = slot.as_ref().filter(|m| m.id == meeting) else { return };
        let Some(label) = label_for(source, m.mode, m.in_call) else { return };
        self.pending.fetch_add(1, Ordering::SeqCst);
        let _ = self.live.send(Msg::Job(Job { meeting: m.id.clone(), started: m.started, label, offset, audio }));
        drop(slot);
        self.emit(Event::State);
    }

    // --- call detection

    /// Keeps up with calls starting and ending, and with the devices they use.
    fn watch_devices(self: &Arc<Self>, meeting: String, stop: Arc<AtomicBool>) {
        loop {
            for _ in 0..(CALL_POLL.as_millis() / 100) {
                if stop.load(Ordering::SeqCst) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            let now = audio::devices();
            let changed = {
                let mut slot = self.meeting.lock();
                let Some(m) = slot.as_mut().filter(|m| m.id == meeting) else { return };
                let changed = update_devices(m, &now);
                if changed {
                    self.save_meta(m, serde_json::Value::Null);
                }
                changed
            };
            if changed {
                self.emit(Event::State);
            }
            self.switch_devices(&meeting, &now);
        }
    }

    /// Moves the recording to the devices the call uses now. The old device is let go first,
    /// so a source never records two at once.
    fn switch_devices(self: &Arc<Self>, meeting: &str, now: &Devices) {
        let default = |kind: Kind| now.default(kind).map(|d| &d.id);
        for tries in 0..100 {
            {
                let mut slot = self.meeting.lock();
                let Some(m) = slot.as_mut().filter(|m| m.id == meeting && !m.stop.load(Ordering::SeqCst)) else { return };
                let mut waiting = false;
                for i in 0..m.sources.len() {
                    let s = &m.sources[i];
                    let Some((kind, recorded)) = &s.device else { continue };
                    let (kind, wanted) = (*kind, m.device(*kind).clone());
                    if tries == 0 && recorded.as_ref().or(default(kind)) != wanted.as_ref().or(default(kind)) {
                        s.stop.store(true, Ordering::SeqCst);
                    }
                    if !s.stop.load(Ordering::SeqCst) {
                        continue;
                    }
                    if s.thread.as_ref().is_some_and(|t| !t.is_finished()) {
                        waiting = true;
                        continue;
                    }
                    log::info!("recording {} now", wanted.as_deref().unwrap_or("the default device"));
                    m.sources[i] = self.spawn_source(Input::Device(kind, wanted), m.elapsed(), meeting);
                }
                if !waiting {
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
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
                    models.diarizer_failed = false;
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
                    if (models.transcriber.is_some() || models.diarizer.is_some()) && !busy && stale {
                        log::info!("unloading models after {:.0} idle minutes", idle.as_secs_f64() / 60.0);
                        models.transcriber = None;
                        models.diarizer = None;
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
        self.ensure_transcriber(models);
        let t = models.transcriber.as_mut()
            .ok_or_else(|| anyhow::anyhow!(self.model.lock().error.clone().unwrap_or_else(|| "no speech model".into())))?;
        let pieces = t.transcribe_pieces(audio, prompt)?;
        if pieces.is_empty() {
            return Ok(vec![]);
        }
        let end = audio.len() as f64 / RATE as f64;
        let Some(tr) = tracker else {
            return Ok(vec![spoken(started, label, offset, offset + end, None, speech::join(&pieces))]);
        };
        let voices = models.diarizer().map(|d| d.voices(audio)).unwrap_or_default();
        let mut spans: Vec<Span> = tr.assign_all(label, &voices, offset).iter().zip(&voices)
            .flat_map(|(who, v)| v.turns.iter().map(|&(start, end)| Span { start, end, who: who.clone() }))
            .collect();
        if spans.is_empty() {
            spans.push(Span { start: 0.0, end, who: tr.assign(label, None, end, offset, offset + end) });
        }
        let mut lines = diarize::split_words(&spans, &pieces);
        // The lines cover the whole utterance (recovery starts after the last one).
        if let Some(l) = lines.first_mut() { l.0 = 0.0; }
        if let Some(l) = lines.last_mut() { l.1 = end; }
        Ok(lines.into_iter()
            .map(|(start, stop, speaker, text)| spoken(started, label, offset + start, offset + stop, Some(speaker), text))
            .collect())
    }

    fn process(&self, models: &mut Models, job: Job) {
        let speaker_id = speakers::enabled();
        // Who's speaking is worked out outside the meeting lock, on a copy of the speakers
        // heard so far (a few small vectors).
        let (prompt, mut tracker) = {
            let mut slot = self.meeting.lock();
            match slot.as_mut().filter(|m| m.id == job.meeting) {
                Some(m) => {
                    m.stats.heard += 1;
                    (m.prompt.clone(), speaker_id.then(|| m.tracker.clone()))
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
                if let Some(t) = tracker.take() {
                    m.tracker = t;
                    m.tracker.save(&m.id);
                }
                m.lines += lines.len();
            }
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

/// Updates the devices to record and, in `auto` mode, whether this is a call. True if what
/// the user sees changed.
fn update_devices(m: &mut Meeting, now: &Devices) -> bool {
    let before = (m.in_call, m.call_app.clone(), m.mic.clone());
    // If several apps use the mic, the call is the one that's also playing something.
    let app = now.apps.iter().flatten().min_by_key(|a| (a.speaker.is_none(), Some(&a.name) != m.call_app.as_ref()));
    if m.mode == Mode::Auto {
        m.in_call = now.apps.as_ref().is_none_or(|a| !a.is_empty()); // can't tell: behave like a call
        m.call_app = app.map(|a| a.name.clone());
    }
    if m.mode != Mode::Room {
        m.call_mic = follow(app.and_then(|a| a.mic.as_ref()), m.call_mic.take(), now.all(Kind::Mic));
        m.call_speaker = follow(app.and_then(|a| a.speaker.as_ref()), m.call_speaker.take(), now.all(Kind::Monitor));
    }
    m.mic = match &m.call_mic {
        Some(id) => now.mics.iter().find(|d| d.id == *id),
        None => now.default(Kind::Mic),
    }.map(|d| d.name.clone());
    (m.in_call, m.call_app.clone(), m.mic.clone()) != before
}

/// The device to record: the one the call uses. After the call, or while the app isn't using
/// one, still that one as long as it's there: people often keep talking when they've hung up.
fn follow(used: Option<&Device>, before: Option<String>, all: &[Device]) -> Option<String> {
    used.map(|d| d.id.clone()).or_else(|| before.filter(|id| all.iter().any(|d| d.id == *id)))
}

/// The words of a text, to compare it with another.
pub fn words(s: &str) -> Vec<String> {
    s.split_whitespace().map(|w| w.trim_matches(|c: char| ".,!?".contains(c)).to_lowercase()).collect()
}

/// On speakers, the mic re-hears the remote side. Spot those copies.
fn is_echo(recent_remote: &[(f64, String)], offset: f64, text: &str) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hanging_up_first_is_still_a_call() {
        let meta = |mode: &str| json!({ "mode": mode, "in_call": false }).as_object().unwrap().clone();
        let line = |src: &str| spoken(Local::now(), src, 0.0, 1.0, None, "Hi.".into());
        let label = |source: &str, mode: &str, live: &[Line]| label_in(source, &meta(mode), live);
        assert_eq!(label("mic", "auto", &[line("me"), line("remote")]).as_deref(), Some("me"));
        assert_eq!(label("monitor", "auto", &[line("me"), line("remote")]).as_deref(), Some("remote"));
        assert_eq!(label("mic", "auto", &[line("room")]).as_deref(), Some("room"));
        assert_eq!(label("monitor", "auto", &[line("room")]), None);
    }
}
