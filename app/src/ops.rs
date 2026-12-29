//! Everything Steno Live can do, defined once.
//!
//! Each operation has typed arguments (with a JSON schema) and returns readable text plus
//! JSON data. Three thin doors lead here:
//! - MCP (server.rs): the operations marked `tool` are Claude's tools; Claude gets the text.
//! - HTTP (server.rs): `POST /api/op/<name>` with JSON arguments returns `{ok, text, data}`;
//!   this is what UIs use.
//! - CLI (cli.rs): `steno <op> [args]` posts to that route and prints the text (or `--json`).
//!
//! So adding something means adding it here, and it's available everywhere.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::cleanup::{self, Status};
use crate::engine::{Engine, MARK_TAGS, Mode, Snapshot};
use crate::speakers;
use crate::store::{self, Line, PageQuery};

const MAX_CHARS: usize = 24_000;

/// What an operation returns: text for people and Claude, data for programs.
pub struct Output {
    pub text: String,
    pub data: Value,
}

impl Output {
    fn text(text: impl Into<String>) -> Self {
        Self { text: text.into(), data: Value::Null }
    }
    fn with(text: impl Into<String>, data: Value) -> Self {
        Self { text: text.into(), data }
    }
}

/// Who's asking: decides how a meeting started from here is attributed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Caller {
    Claude,
    User,
}

pub struct Op {
    pub name: &'static str,
    /// The MCP tool name, for operations offered to Claude.
    pub tool: Option<&'static str>,
    pub description: &'static str,
    /// For the CLI: a bare word after the operation fills this argument (`steno mark action`).
    pub positional: Option<&'static str>,
    pub schema: fn() -> Map<String, Value>,
    pub run: fn(&Arc<Engine>, Value, Caller) -> Result<Output>,
}

fn schema<T: JsonSchema>() -> Map<String, Value> {
    let mut v = serde_json::to_value(schemars::schema_for!(T)).unwrap_or_default();
    if let Some(m) = v.as_object_mut() {
        m.remove("$schema");
        m.remove("title");
        m.entry("type").or_insert(json!("object"));
        m.entry("properties").or_insert(json!({}));
    }
    match v {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

fn args<T: DeserializeOwned + Default>(v: Value) -> Result<T> {
    if v.is_null() || v.as_object().is_some_and(|m| m.is_empty()) {
        return Ok(T::default());
    }
    serde_json::from_value(v).context("invalid arguments")
}

macro_rules! op {
    ($name:literal, $tool:expr, $pos:expr, $args:ty, $f:ident, $desc:expr) => {
        Op {
            name: $name,
            tool: $tool,
            description: $desc,
            positional: $pos,
            schema: schema::<$args>,
            run: |e, v, c| $f(e, args::<$args>(v)?, c),
        }
    };
}

pub fn all() -> &'static [Op] {
    static OPS: std::sync::OnceLock<Vec<Op>> = std::sync::OnceLock::new();
    OPS.get_or_init(|| vec![
        op!("status", Some("meeting_status"), None, NoArgs, status,
            "Whether a meeting is being recorded or muted, and how it's going."),
        op!("start", Some("start_meeting"), Some("title"), StartArgs, start,
            "Start listening to a meeting (or continue the last one with resume). The Steno Live \
             bar icon turns red so the user can see it's recording."),
        op!("stop", Some("stop_meeting"), None, NoArgs, stop,
            "Stop listening. Waits for the last few seconds of speech to be transcribed."),
        op!("mute", Some("mute_meeting"), None, NoArgs, mute,
            "Pause capturing audio (the mic is released) without ending the meeting."),
        op!("resume", Some("resume_meeting"), None, NoArgs, unmute,
            "Resume capturing audio after mute_meeting, or after the user muted it."),
        op!("toggle-mute", None, None, NoArgs, toggle_mute, "Mute if recording, resume if muted."),
        op!("mark", Some("mark"), Some("tag"), MarkArgs, mark,
            "Mark this moment in the transcript as an action item, a decision or important. \
             Only when the user asks you to."),
        op!("catch_up", Some("catch_up"), None, NoArgs, catch_up,
            "Return everything said in the active meeting since Claude last saw the transcript. \
             Call this before answering each user message while a meeting is active."),
        op!("read", Some("read_transcript"), None, ReadArgs, read_transcript,
            "Read the transcript of the active meeting or a past one, a page at a time from the \
             start (or a window of minutes). Says where the next page starts."),
        op!("search", Some("search_transcript"), Some("query"), SearchArgs, search,
            "Find lines in a meeting transcript containing all words of the query (case-insensitive)."),
        op!("meetings", Some("list_meetings"), None, ListArgs, list_meetings,
            "List recent recorded meetings, newest first."),
        op!("clean-up", Some("clean_up_transcript"), Some("meeting"), MeetingArg, clean_up,
            "Clean up a finished meeting's transcript: transcribe the saved audio again, more \
             carefully, and work out who spoke when from the whole recording. It runs in the \
             background and can take several minutes, and the live transcript is usually good \
             enough, so only when the user asks."),
        op!("speakers", Some("list_speakers"), None, MeetingArg, list_speakers,
            "Who spoke in a meeting: each speaker label (S1, S2..., or a recognized name), how much \
             they said, and a sample line, plus the voices saved for recognizing people."),
        op!("name", Some("name_speaker"), None, NameArgs, name_speaker,
            "Give a speaker label (like S2) a person's name in a meeting's transcript. With \
             remember: true, also save their voice so they're recognized automatically next time \
             (ask the user first)."),
        op!("rename", Some("rename_meeting"), Some("title"), RenameArgs, rename,
            "Change a meeting's title (the active meeting unless one is given)."),
        op!("forget", Some("forget_voice"), Some("name"), ForgetArgs, forget_voice,
            "Delete a saved voice, so that person is no longer recognized."),
        op!("series", Some("list_series"), None, NoArgs, list_series,
            "List recurring meetings (series) with their vocabulary and expected people."),
        op!("save-series", Some("save_series"), Some("name"), SeriesArgs, save_series,
            "Create or update a recurring meeting (series): names and terms that come up, and the \
             people who usually attend. start_meeting with series uses them."),
        op!("lines", None, None, LinesArgs, lines,
            "A transcript's lines, as data (for UIs)."),
    ])
}

pub fn find(name: &str) -> Option<&'static Op> {
    all().iter().find(|o| o.name == name || o.tool == Some(name))
}

/// Runs an operation. Blocking: some (stop) wait for transcription to finish.
pub fn call(engine: &Arc<Engine>, name: &str, args: Value, caller: Caller) -> Result<Output> {
    let op = find(name).with_context(|| format!("unknown operation '{name}'"))?;
    (op.run)(engine, args, caller)
}

// ---------------------------------------------------------------- arguments

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct NoArgs {}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct StartArgs {
    /// "auto" (default): mic and computer audio, labeled Me/Remote while a call app (Teams, Zoom,
    /// Meet in a browser...) is using the mic, Room otherwise. "call": always treat it as a call.
    /// "room": microphone only, for an in-person conversation.
    #[serde(default)]
    pub mode: Option<String>,
    /// Optional short name for the meeting.
    #[serde(default)]
    pub title: Option<String>,
    /// Optional comma-separated names and terms likely to come up (attendees, product names),
    /// to help the speech model spell them right.
    #[serde(default)]
    pub vocabulary: Option<String>,
    /// Optional recurring meeting (from list_series) whose vocabulary and people to use.
    #[serde(default)]
    pub series: Option<String>,
    /// Continue the most recent meeting instead of starting a new one (after the app was
    /// interrupted, or it was stopped by mistake).
    #[serde(default)]
    pub resume: Option<bool>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct MarkArgs {
    /// "action", "decision" or "important".
    pub tag: String,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct ReadArgs {
    /// Id of a past meeting from list_meetings; empty means the active or most recent one.
    #[serde(default)]
    pub meeting: Option<String>,
    /// Only the last N minutes.
    #[serde(default)]
    pub last_minutes: Option<f64>,
    /// Only from this many minutes into the meeting.
    #[serde(default)]
    pub from_minute: Option<f64>,
    /// Only up to this many minutes into the meeting.
    #[serde(default)]
    pub to_minute: Option<f64>,
    /// Start at this line of the selection (from a previous call's "next" hint).
    #[serde(default)]
    pub offset: Option<usize>,
    /// At most this many lines.
    #[serde(default)]
    pub limit: Option<usize>,
    /// Read the live transcript even if there's a cleaned-up one.
    #[serde(default)]
    pub live: Option<bool>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct SearchArgs {
    /// Words that must all appear in a line (case-insensitive).
    pub query: String,
    /// Id of a past meeting from list_meetings; empty means the active or most recent one.
    #[serde(default)]
    pub meeting: Option<String>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct ListArgs {
    /// How many meetings to list (default 10).
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct MeetingArg {
    /// Id of a past meeting from list_meetings; empty means the active or most recent one.
    #[serde(default)]
    pub meeting: Option<String>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct NameArgs {
    /// The label in the transcript, e.g. "S2" or "Remote S1".
    pub speaker: String,
    /// The person's name. Empty removes the name.
    pub name: String,
    /// Also save their voice to recognize them in later meetings. Ask the user first.
    #[serde(default)]
    pub remember: Option<bool>,
    /// Id of a past meeting from list_meetings; empty means the active or most recent one.
    #[serde(default)]
    pub meeting: Option<String>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct RenameArgs {
    /// The new title.
    pub title: String,
    /// Meeting id (default: the active or latest meeting).
    #[serde(default)]
    pub meeting: Option<String>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct ForgetArgs {
    /// The name the voice was saved under.
    pub name: String,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct SeriesArgs {
    /// The series' name, e.g. "STP board".
    pub name: String,
    /// Comma-separated names and terms that come up in these meetings.
    #[serde(default)]
    pub vocabulary: Option<String>,
    /// Comma-separated names of the people who usually attend.
    #[serde(default)]
    pub people: Option<String>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct LinesArgs {
    /// Id of a meeting; empty means the active or most recent one.
    #[serde(default)]
    pub meeting: Option<String>,
    /// Only this many of the latest lines (all of them if not given).
    #[serde(default)]
    pub last: Option<usize>,
}

// ---------------------------------------------------------------- helpers

fn pick_meeting(engine: &Engine, meeting: Option<String>) -> Result<String> {
    let id = meeting.filter(|m| !m.trim().is_empty())
        .or(engine.meeting_id())
        .or_else(store::latest_meeting_id)
        .context("No meetings recorded yet.")?;
    anyhow::ensure!(store::valid_meeting(&id), "No meeting with id '{id}'.");
    Ok(id)
}

fn clip_tail(text: String, limit: usize) -> String {
    if text.len() <= limit {
        return text;
    }
    let cut = text.len() - limit;
    let start = (cut..text.len()).find(|&i| text.is_char_boundary(i)).unwrap_or(cut);
    let tail = &text[start..];
    let tail = tail.split_once('\n').map(|(_, t)| t).unwrap_or(tail);
    format!("…(earlier lines omitted; use read_transcript for them)…\n{tail}")
}

fn title_of(id: &str) -> String {
    let t = store::meta_str(&store::get_meta(id), "title");
    if t.is_empty() { "untitled".into() } else { t }
}

pub fn status_line(s: &Snapshot) -> String {
    let model = match s.model_status.as_str() {
        "downloading" => format!("Downloading the speech model ({}%); audio is buffered meanwhile.",
                                 (s.model_progress.unwrap_or(0.0) * 100.0) as u32),
        "loading" => "Speech model loading; audio is buffered meanwhile.".into(),
        "failed" => format!("Speech model failed: {}", s.model_error.clone().unwrap_or_default()),
        _ => String::new(),
    };
    let mut extra = String::new();
    if !s.recovering.is_empty() {
        extra += &format!(" Recovering interrupted meeting {}.", s.recovering.join(", "));
    }
    match &s.cleanup {
        Some(c) if c.under_way() => {
            extra += &format!(" Cleaning up the transcript of {} ({}%).", c.meeting, (c.progress * 100.0) as u32);
        }
        Some(c) if c.status == Status::Failed => {
            extra += &format!(" Cleaning up the transcript of {} failed: {}.", c.meeting, c.error.as_deref().unwrap_or("unknown error"));
        }
        _ => {}
    }
    let Some(id) = s.meeting_id.clone() else {
        let last = store::latest_meeting_id().map(|l| {
            let resumable = if s.resumable.as_deref() == Some(l.as_str()) {
                " It was interrupted; start with resume to continue it."
            } else { "" };
            format!(" Most recent: {l}.{resumable}")
        }).unwrap_or_default();
        return format!("No meeting is being recorded.{last}{extra} {model}").trim().to_string();
    };
    let mode = match s.mode {
        Some(Mode::Auto) if s.in_call => format!("auto: on a call ({})", s.call_app.clone().unwrap_or_default()),
        Some(Mode::Auto) => "auto: no call detected, room mode".into(),
        Some(Mode::Call) => "call".into(),
        _ => "room".into(),
    };
    let state = if s.status == "muted" { "MUTED by the user, not capturing audio" } else { "listening" };
    let mut out = format!(
        "Meeting '{}' ({mode}): {state}. {} lines so far, saved as they're heard in {}. {} utterances heard, {} failed.",
        s.title.clone().unwrap_or(id.clone()), s.lines, s.meeting_dir.clone().unwrap_or_default(),
        s.stats.heard, s.stats.failed
    );
    if let Some(mic) = &s.mic {
        out += &format!(" Mic: {mic}.");
    }
    if let (Some(m), Some(d)) = (&s.model, &s.device) {
        out += &format!(" Model {m} on {d}.");
    }
    if !model.is_empty() {
        out += &format!(" {model}");
    }
    out += &extra;
    if let Some(e) = &s.error {
        out += &format!("\nError: {e}");
    }
    out
}

fn status_output(engine: &Engine) -> Output {
    let s = engine.snapshot();
    Output::with(status_line(&s), serde_json::to_value(&s).unwrap_or_default())
}

// ---------------------------------------------------------------- operations

fn status(engine: &Arc<Engine>, _: NoArgs, _: Caller) -> Result<Output> {
    Ok(status_output(engine))
}

fn split_list(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split([',', '\n']).map(str::trim).filter(|t| !t.is_empty()).map(String::from)
}

fn start(engine: &Arc<Engine>, a: StartArgs, caller: Caller) -> Result<Output> {
    let mode = Mode::parse(a.mode.as_deref().unwrap_or("auto"))?;
    let mut vocabulary: Vec<String> = split_list(a.vocabulary.as_deref().unwrap_or("")).collect();
    let mut title = a.title.unwrap_or_default();
    if let Some(series) = a.series.as_deref().filter(|s| !s.trim().is_empty()) {
        let s = read_series(series).with_context(|| format!("no series called '{series}' (see list_series)"))?;
        vocabulary.extend(s.vocabulary.iter().cloned());
        vocabulary.extend(s.people.iter().cloned());
        if title.is_empty() {
            title = s.name.clone();
        }
    }
    let by = match caller {
        Caller::Claude => "Claude",
        Caller::User => "you",
    };
    let started = engine.start(mode, &title, &vocabulary.join(", "), by, &[], a.resume.unwrap_or(false));
    if let (Ok(id), Some(series)) = (&started, a.series.as_deref().filter(|s| !s.trim().is_empty())) {
        store::update_meta(id, json!({ "series": store::slug(series, 60) }));
    }
    let out = status_output(engine);
    match started {
        Ok(_) => Ok(out),
        Err(e) => Ok(Output::with(format!("{e}\n{}", out.text), json!({ "error": e.to_string(), "status": out.data }))),
    }
}

fn stop(engine: &Arc<Engine>, _: NoArgs, caller: Caller) -> Result<Output> {
    let Some((id, minutes, lines)) = engine.stop() else { bail!("No meeting is being recorded.") };
    let mut text = format!("Stopped after {minutes} min. The transcript ({lines} lines) is saved in {}.",
                           store::meeting_dir(&id).display());
    if caller == Caller::Claude {
        let unseen = store::take_new_lines(&id, "mcp");
        if !unseen.is_empty() {
            text += &format!("\n\nFinal lines you hadn't seen yet:\n{}",
                             clip_tail(store::format_lines(&unseen, &store::speaker_names(&id)), MAX_CHARS));
        }
    }
    Ok(Output::with(text, json!({ "meeting": id, "minutes": minutes, "lines": lines })))
}

fn mute(engine: &Arc<Engine>, _: NoArgs, _: Caller) -> Result<Output> {
    engine.set_muted(true);
    Ok(status_output(engine))
}

fn unmute(engine: &Arc<Engine>, _: NoArgs, _: Caller) -> Result<Output> {
    engine.set_muted(false);
    Ok(status_output(engine))
}

fn toggle_mute(engine: &Arc<Engine>, _: NoArgs, _: Caller) -> Result<Output> {
    let s = engine.snapshot();
    anyhow::ensure!(s.status != "idle", "No meeting is being recorded.");
    engine.set_muted(s.status != "muted");
    Ok(status_output(engine))
}

fn mark(engine: &Arc<Engine>, a: MarkArgs, _: Caller) -> Result<Output> {
    let line = engine.mark(&a.tag)?;
    Ok(Output::with(format!("Marked {} at {}.", store::mark_label(&line.text).to_lowercase(), line.clock),
                    json!(line)))
}

fn catch_up(engine: &Arc<Engine>, _: NoArgs, _: Caller) -> Result<Output> {
    Ok(Output::text(new_lines(engine, "mcp", MAX_CHARS).unwrap_or_else(|| "No meeting is being recorded.".into())))
}

/// What was said since `reader` last looked, with notes about muting and errors; None when no
/// meeting is being recorded. Used by `catch_up` and by the prompt hook.
pub fn new_lines(engine: &Engine, reader: &str, max_chars: usize) -> Option<String> {
    let s = engine.snapshot();
    let id = s.meeting_id.clone()?;
    let new = store::take_new_lines(&id, reader);
    let mut text = if !new.is_empty() {
        clip_tail(store::format_lines(&new, &store::speaker_names(&id)), max_chars)
    } else if s.model_loading() {
        "Nothing new yet: the speech model is still loading, and audio is being buffered.".into()
    } else {
        "Nothing new has been said since you last looked.".into()
    };
    if s.status == "muted" {
        text += "\n(The user has muted recording; nothing is being captured right now.)";
    }
    if let Some(e) = s.error.or(if s.model_status == "failed" { s.model_error } else { None }) {
        text += &format!("\nRecorder error: {e}");
    }
    Some(text)
}

/// Said with a transcript that has speaker labels, to whoever reads it.
const SPEAKERS_ARE_GUESSES: &str = "Speaker labels are guesses from people's voices: one person can have two, two \
people can share one, and short replies can land on the wrong one. Go by the words for who said or owns something.";

fn read_transcript(engine: &Arc<Engine>, a: ReadArgs, _: Caller) -> Result<Output> {
    let id = pick_meeting(engine, a.meeting)?;
    let (lines, cleaned_up) = if a.live == Some(true) { (store::read_lines(&id), false) } else { store::best_lines(&id) };
    if lines.is_empty() {
        return Ok(Output::text(format!("The transcript of '{}' is empty so far.", title_of(&id))));
    }
    let q = PageQuery { last_minutes: a.last_minutes, from_minute: a.from_minute, to_minute: a.to_minute,
                        offset: a.offset, limit: a.limit, max_chars: MAX_CHARS };
    let page = store::page(&lines, &store::speaker_names(&id), &q);
    let kind = if cleaned_up {
        "the cleaned-up transcript"
    } else if cleanup::state(&id).is_ok_and(|c| c.under_way()) {
        "the live transcript (it's still being cleaned up)"
    } else {
        "the live transcript"
    };
    if page.shown == 0 {
        return Ok(Output::text(format!("No lines in that part of '{}' ({} lines in all).", title_of(&id), page.total)));
    }
    let guesses = if lines.iter().any(|l| l.speaker.is_some()) { format!(" {SPEAKERS_ARE_GUESSES}") } else { String::new() };
    let mut text = format!("Meeting '{}' ({id}), {kind}.{guesses} Lines {}–{} of {}{}:\n{}",
                           title_of(&id), page.first + 1, page.first + page.shown, page.total,
                           if q.last_minutes.is_some() || q.from_minute.is_some() || q.to_minute.is_some() {
                               " in that window" } else { "" },
                           page.text);
    if let Some(next) = page.next {
        text += &format!("\n(More: call read_transcript again with offset={next} and the same window.)");
    }
    Ok(Output::with(text, json!({ "meeting": id, "first": page.first, "shown": page.shown, "total": page.total,
                                  "next": page.next, "cleaned_up": cleaned_up })))
}

fn search(engine: &Arc<Engine>, a: SearchArgs, _: Caller) -> Result<Output> {
    let id = pick_meeting(engine, a.meeting)?;
    let words: Vec<String> = a.query.to_lowercase().split_whitespace().map(String::from).collect();
    let names = store::speaker_names(&id);
    let hits: Vec<Line> = store::best_lines(&id).0.into_iter()
        .filter(|l| {
            let t = format!("{} {}", l.text, store::speaker_of(l, &names)).to_lowercase();
            words.iter().all(|w| t.contains(w))
        })
        .collect();
    if hits.is_empty() {
        return Ok(Output::text(format!("No lines in '{}' mention '{}'.", title_of(&id), a.query)));
    }
    let text = store::page(&hits, &names, &PageQuery { max_chars: MAX_CHARS, ..Default::default() });
    let more = if text.next.is_some() { format!("\n({} more matches not shown; narrow the query.)", text.total - text.shown) } else { String::new() };
    Ok(Output::with(text.text + &more, json!({ "meeting": id, "matches": hits.len() })))
}

fn list_meetings(_: &Arc<Engine>, a: ListArgs, _: Caller) -> Result<Output> {
    let ids: Vec<String> = store::list_meeting_ids().into_iter().rev().take(a.limit.unwrap_or(10)).collect();
    if ids.is_empty() {
        return Ok(Output::text("No meetings recorded yet."));
    }
    let mut data = vec![];
    let text = ids.iter().map(|id| {
        let meta = store::get_meta(id);
        let s = |k: &str| store::meta_str(&meta, k);
        let lines = store::lines_as_heard(id).len();
        let mut flags = vec![s("mode"), s("status")];
        if meta.get("interrupted").and_then(|v| v.as_bool()) == Some(true) {
            flags.push("interrupted".into());
        }
        if cleanup::state(id).is_ok_and(|c| c.status == Status::Done) {
            flags.push("cleaned up".into());
        }
        data.push(json!({ "id": id, "title": s("title"), "mode": s("mode"), "status": s("status"), "lines": lines,
                          "started_at": s("started_at"), "series": s("series") }));
        format!("{id} — {} ({}, {lines} lines)", title_of(id), flags.into_iter().filter(|f| !f.is_empty()).collect::<Vec<_>>().join(", "))
    }).collect::<Vec<_>>().join("\n");
    Ok(Output::with(text, json!(data)))
}

fn clean_up(engine: &Arc<Engine>, a: MeetingArg, _: Caller) -> Result<Output> {
    let id = pick_meeting(engine, a.meeting)?;
    let title = title_of(&id);
    let before = cleanup::state(&id)?;
    let now = cleanup::start(engine, &id)?;
    let text = match before.status {
        Status::Done => format!("The transcript of '{title}' has already been cleaned up."),
        Status::Queued | Status::Running => format!("The transcript of '{title}' is already being cleaned up ({}%).",
                                                    (now.progress * 100.0) as u32),
        Status::Available | Status::Failed => format!("Cleaning up the transcript of '{title}' in the background. The live \
            one stays in use until that's done, which can take several minutes for a long meeting."),
    };
    Ok(Output::with(text, json!(now)))
}

fn list_speakers(engine: &Arc<Engine>, a: MeetingArg, _: Caller) -> Result<Output> {
    let id = pick_meeting(engine, a.meeting)?;
    let names = store::speaker_names(&id);
    let (lines, _) = store::best_lines(&id);
    let mut order: Vec<String> = vec![];
    let mut stats: std::collections::HashMap<String, (usize, usize, String)> = Default::default();
    for l in lines.iter().filter(|l| !l.is_mark()) {
        let key = l.speaker.clone().unwrap_or_else(|| store::source_label(&l.src).to_string());
        let e = stats.entry(key.clone()).or_insert_with(|| { order.push(key.clone()); (0, 0, String::new()) });
        e.0 += 1;
        e.1 += l.text.split_whitespace().count();
        if l.text.len() > e.2.len() && l.text.len() < 200 {
            e.2 = l.text.clone();
        }
    }
    let voices = speakers::load_voices();
    let tracker = speakers::Tracker::load(&id);
    let mut data = vec![];
    let mut text = format!("Speakers in '{}':\n", title_of(&id));
    for key in &order {
        let (n, words, sample) = &stats[key];
        let name = names.get(key);
        let label = match name { Some(n) => format!("{key} = {n}"), None => key.clone() };
        text += &format!("- {label}: {n} lines, {words} words. e.g. \"{sample}\"\n");
        data.push(json!({ "speaker": key, "name": name, "lines": n, "words": words, "sample": sample,
                          "has_voiceprint": tracker.centroid(key).is_some() }));
    }
    text += &if lines.iter().all(|l| l.speaker.is_none()) {
        "(No voice identification for this meeting.)\n".to_string()
    } else {
        format!("{SPEAKERS_ARE_GUESSES}\n")
    };
    let saved: Vec<String> = voices.iter().map(|v| v.name.clone()).collect();
    text += &if saved.is_empty() { "No saved voices yet.".to_string() } else { format!("Saved voices: {}.", saved.join(", ")) };
    Ok(Output::with(text, json!({ "meeting": id, "speakers": data, "voices": saved })))
}

fn name_speaker(engine: &Arc<Engine>, a: NameArgs, _: Caller) -> Result<Output> {
    let id = pick_meeting(engine, a.meeting)?;
    let speaker = a.speaker.trim();
    let known = store::best_lines(&id).0.iter().chain(store::lines_as_heard(&id).iter())
        .any(|l| l.speaker.as_deref() == Some(speaker));
    anyhow::ensure!(known, "'{speaker}' isn't a speaker in '{}' (see list_speakers).", title_of(&id));
    let name = a.name.trim();
    if name.is_empty() {
        store::set_speaker_name(&id, speaker, None)?;
        return Ok(Output::text(format!("{speaker} no longer has a name in '{}'.", title_of(&id))));
    }
    store::set_speaker_name(&id, speaker, Some(name))?;
    let mut text = format!("{speaker} is now shown as {name} in '{}'.", title_of(&id));
    if a.remember == Some(true) {
        speakers::remember_voice(&id, speaker, name)?;
        text += &format!(" Saved {name}'s voice to recognize them in later meetings.");
    }
    let series = store::meta_str(&store::get_meta(&id), "series");
    if let Some(mut s) = (!series.is_empty()).then(|| read_series(&series)).flatten() {
        if !s.people.iter().any(|p| p.eq_ignore_ascii_case(name)) {
            s.people.push(name.to_string());
            write_series(&s)?;
        }
    }
    Ok(Output::with(text, json!({ "meeting": id, "speaker": speaker, "name": name })))
}

fn rename(engine: &Arc<Engine>, a: RenameArgs, _: Caller) -> Result<Output> {
    let id = pick_meeting(engine, a.meeting)?;
    let title = a.title.trim();
    anyhow::ensure!(!title.is_empty(), "The title can't be empty.");
    engine.set_title(&id, title);
    Ok(Output::with(format!("The meeting is now called '{title}'."), json!({ "meeting": id, "title": title })))
}

fn forget_voice(_: &Arc<Engine>, a: ForgetArgs, _: Caller) -> Result<Output> {
    Ok(Output::text(if speakers::forget_voice(&a.name)? {
        format!("Deleted {}'s saved voice.", a.name)
    } else {
        format!("There's no saved voice called '{}'.", a.name)
    }))
}

// --- series

#[derive(Debug, Default, Clone, serde::Serialize, Deserialize)]
pub struct Series {
    pub name: String,
    #[serde(default)]
    pub vocabulary: Vec<String>,
    #[serde(default)]
    pub people: Vec<String>,
}

fn series_path(name: &str) -> std::path::PathBuf {
    store::series_dir().join(format!("{}.json", store::slug(name, 60)))
}

pub fn read_series(name: &str) -> Option<Series> {
    store::read_json(&series_path(name)).and_then(|v| serde_json::from_value(v).ok())
}

fn write_series(s: &Series) -> Result<()> {
    anyhow::ensure!(!store::slug(&s.name, 60).is_empty(), "a series needs a name");
    store::write_json(&series_path(&s.name), &json!(s))?;
    Ok(())
}

fn list_series(_: &Arc<Engine>, _: NoArgs, _: Caller) -> Result<Output> {
    let mut all: Vec<Series> = std::fs::read_dir(store::series_dir()).map(|rd| {
        rd.filter_map(|e| e.ok())
            .filter_map(|e| store::read_json(&e.path()).and_then(|v| serde_json::from_value(v).ok()))
            .collect()
    }).unwrap_or_default();
    all.sort_by(|a, b| a.name.cmp(&b.name));
    if all.is_empty() {
        return Ok(Output::text("No series yet."));
    }
    let text = all.iter().map(|s| format!("- {} (series: {}): people {}; vocabulary {}", s.name, store::slug(&s.name, 60),
                                          if s.people.is_empty() { "none".into() } else { s.people.join(", ") },
                                          if s.vocabulary.is_empty() { "none".into() } else { s.vocabulary.join(", ") }))
        .collect::<Vec<_>>().join("\n");
    Ok(Output::with(text, json!(all)))
}

fn save_series(_: &Arc<Engine>, a: SeriesArgs, _: Caller) -> Result<Output> {
    let mut s = read_series(&a.name).unwrap_or_else(|| Series { name: a.name.trim().to_string(), ..Default::default() });
    for v in split_list(a.vocabulary.as_deref().unwrap_or("")) {
        if !s.vocabulary.iter().any(|x| x.eq_ignore_ascii_case(&v)) {
            s.vocabulary.push(v);
        }
    }
    for p in split_list(a.people.as_deref().unwrap_or("")) {
        if !s.people.iter().any(|x| x.eq_ignore_ascii_case(&p)) {
            s.people.push(p);
        }
    }
    write_series(&s)?;
    Ok(Output::with(format!("Saved series '{}' (use series: \"{}\" when starting). People: {}. Vocabulary: {}.",
                            s.name, store::slug(&s.name, 60), s.people.join(", "), s.vocabulary.join(", ")), json!(s)))
}

// --- for UIs

fn lines(engine: &Arc<Engine>, a: LinesArgs, _: Caller) -> Result<Output> {
    let id = match pick_meeting(engine, a.meeting) {
        Ok(id) => id,
        Err(_) => return Ok(Output::with("", json!({ "meeting": null, "lines": [] }))),
    };
    let names = store::speaker_names(&id);
    let (all, _) = store::best_lines(&id);
    let shown = &all[all.len().saturating_sub(a.last.unwrap_or(all.len()))..];
    let rows: Vec<Value> = shown.iter().map(|l| json!({
        "offset": l.offset, "clock": l.clock, "src": l.src, "speaker": l.speaker,
        "who": if l.is_mark() { "★".into() } else { store::speaker_of(l, &names) },
        "text": if l.is_mark() { store::mark_label(&l.text) } else { l.text.clone() },
        "mark": l.is_mark(),
    })).collect();
    let text = store::format_lines(shown, &names);
    Ok(Output::with(text, json!({ "meeting": id, "title": store::meta_str(&store::get_meta(&id), "title"),
                                  "lines": rows, "names": names, "tags": MARK_TAGS })))
}
