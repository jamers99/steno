//! Meeting storage on disk.
//!
//! Layout (`~/.local/share/steno` on Linux, `%LOCALAPPDATA%\steno` on Windows):
//!
//! ```text
//! meetings/<id>/meta.json              title, mode, started/stopped, status, stats
//! meetings/<id>/transcript.jsonl       one utterance (or marker) per line, written as it's heard
//! meetings/<id>/transcript.final.jsonl the improved transcript made after the meeting
//! meetings/<id>/speakers.json          {"S2": "Beth"}  names given to this meeting's speakers
//! meetings/<id>/audio/                 the recorded audio (see archive.rs)
//! meetings/<id>/cursors/<s>.json       {"line": N}  lines already handed to each Claude session
//! models/                              downloaded speech and speaker models
//! voices/<name>.json                   saved voiceprints, to recognize people in later meetings
//! series/<slug>.json                   recurring meetings: vocabulary and expected people
//! skills/                              the Claude skills this app serves (rewritten at startup)
//! vocabulary.txt                       optional names/terms, one per line
//! ```

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const MERGE_GAP_SEC: f64 = 1.5;
pub const APP_DIR: &str = "steno";

/// A setting from the environment: `STENO_<NAME>`.
pub fn env(name: &str) -> Option<String> {
    std::env::var(format!("STENO_{name}")).ok().filter(|v| !v.is_empty())
}

/// An on/off setting; anything but off/0/false counts as on.
pub fn env_on(name: &str) -> bool {
    !matches!(env(name).as_deref(), Some("off" | "0" | "false"))
}

pub fn env_f64(name: &str, default: f64) -> f64 {
    env(name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Line {
    pub offset: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
    #[serde(default)]
    pub clock: String,
    /// me | remote | room | mark (or a test label)
    pub src: String,
    /// Who spoke, from voice identification: "S2", "Remote S1", or a saved voice's name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    pub text: String,
}

impl Line {
    pub fn is_mark(&self) -> bool {
        self.src == "mark"
    }

    /// Whether it was heard on the same side of a call as audio labelled `src`. ("room" and
    /// "me" are both the mic: before or after a call, and during one.)
    pub fn same_side(&self, src: &str) -> bool {
        !self.is_mark() && (self.src == "remote") == (src == "remote")
    }
}

pub fn data_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let root = if cfg!(test) {
            // Tests never touch real meetings.
            std::env::temp_dir().join(format!("steno-test-{}", std::process::id()))
        } else {
            env("HOME").map(PathBuf::from)
                .unwrap_or_else(|| dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join(APP_DIR))
        };
        let _ = fs::create_dir_all(root.join("meetings"));
        root
    })
    .clone()
}

fn sub_dir(name: &str) -> PathBuf {
    let d = data_dir().join(name);
    let _ = fs::create_dir_all(&d);
    d
}

pub fn models_dir() -> PathBuf {
    sub_dir("models")
}

pub fn voices_dir() -> PathBuf {
    sub_dir("voices")
}

pub fn series_dir() -> PathBuf {
    sub_dir("series")
}

pub fn meeting_dir(id: &str) -> PathBuf {
    data_dir().join("meetings").join(id)
}

pub fn slug(text: &str, max: usize) -> String {
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).collect();
    words.join("-").chars().take(max).collect()
}

pub fn new_meeting_id(title: &str) -> String {
    let stamp = chrono::Local::now().format("%Y-%m-%d_%H%M%S").to_string();
    let slug = slug(title, 40);
    if slug.is_empty() { stamp } else { format!("{stamp}_{slug}") }
}

pub fn list_meeting_ids() -> Vec<String> {
    let mut ids: Vec<String> = fs::read_dir(data_dir().join("meetings"))
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.path().is_dir())
                .filter_map(|e| e.file_name().into_string().ok())
                .collect()
        })
        .unwrap_or_default();
    ids.sort();
    ids
}

pub fn latest_meeting_id() -> Option<String> {
    list_meeting_ids().pop()
}

/// Rejects ids that would reach outside the meetings folder.
pub fn valid_meeting(id: &str) -> bool {
    !id.is_empty() && !id.contains(['/', '\\']) && !id.starts_with('.') && meeting_dir(id).is_dir()
}

// ---------- json helpers ----------

pub fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
}

pub fn write_json(path: &Path, data: &Value) -> std::io::Result<()> {
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_string(data)?)?;
    fs::rename(tmp, path)
}

pub fn get_meta(id: &str) -> Map<String, Value> {
    match read_json(&meeting_dir(id).join("meta.json")) {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    }
}

pub fn meta_str(meta: &Map<String, Value>, key: &str) -> String {
    meta.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string()
}

pub fn update_meta(id: &str, fields: Value) {
    let mut meta = get_meta(id);
    if let Value::Object(f) = fields {
        meta.extend(f);
    }
    let _ = write_json(&meeting_dir(id).join("meta.json"), &Value::Object(meta));
}

// ---------- transcript ----------

/// Appends one line and flushes it to disk, so a crash loses nothing already transcribed.
pub fn append_line(id: &str, line: &Line) {
    append_to(&meeting_dir(id).join("transcript.jsonl"), line);
}

pub fn append_to(path: &Path, line: &Line) {
    if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{}", serde_json::to_string(line).unwrap_or_default());
        let _ = f.sync_data();
    }
}

fn read_jsonl(path: &Path) -> Vec<Line> {
    let Ok(text) = fs::read_to_string(path) else {
        return vec![];
    };
    let mut out = vec![];
    for raw in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        match serde_json::from_str(raw) {
            Ok(l) => out.push(l),
            Err(_) => break, // a line still being written; pick it up next time
        }
    }
    out
}

/// The live transcript as shown: see `by_person` and `just_me`.
pub fn read_lines(id: &str) -> Vec<Line> {
    just_me(lines_by_person(id), &speaker_names(id))
}

/// If only one person used the mic on a call, that's "Me": takes their label off. (Someone
/// the user gave a name keeps it.)
fn just_me(mut lines: Vec<Line>, names: &Names) -> Vec<Line> {
    let mut people: Vec<&str> = lines.iter().filter(|l| l.same_side("me"))
        .filter_map(|l| l.speaker.as_deref()).filter(|s| *s != "?").collect();
    people.sort();
    people.dedup();
    if people.len() <= 1 && !people.iter().any(|p| names.contains_key(*p)) {
        lines.iter_mut().filter(|l| l.src == "me").for_each(|l| l.speaker = None);
    }
    lines
}

/// The live transcript, see `by_person`.
pub fn lines_by_person(id: &str) -> Vec<Line> {
    by_person(id, lines_as_heard(id)).into_iter().map(|(_, l)| l).collect()
}

/// Lines of the live transcript, with labels that turned out to be the same person made one,
/// and without what the mic heard of the far side of the call. With each line's index in the
/// transcript as it was written.
fn by_person(id: &str, lines: Vec<Line>) -> Vec<(usize, Line)> {
    let mut people = crate::speakers::Tracker::load(id).clusters;
    let (remote, also_remote) = (crate::echo::Remote::new(&lines), crate::speakers::also_remote(&people));
    people.retain(|p| !also_remote.contains(&p.key));
    let shown = crate::speakers::shown_as(people, &speaker_names(id));
    lines.into_iter().enumerate()
        .filter(|(_, l)| !remote.is_heard_in(l, &also_remote))
        .map(|(i, mut l)| {
            if let Some(s) = l.speaker.as_ref().and_then(|who| shown.get(who)) {
                l.speaker = Some(s.clone());
            }
            (i, l)
        })
        .collect()
}

/// The live transcript, as it was written during the meeting.
pub fn lines_as_heard(id: &str) -> Vec<Line> {
    read_jsonl(&meeting_dir(id).join("transcript.jsonl"))
}

pub fn final_path(id: &str) -> PathBuf {
    meeting_dir(id).join("transcript.final.jsonl")
}

/// The best transcript available: the improved one once the after-meeting pass has
/// finished, else the live one. The bool says whether it's the improved one.
pub fn best_lines(id: &str) -> (Vec<Line>, bool) {
    if get_meta(id).get("final").and_then(|f| f["status"].as_str()) == Some("done") {
        let lines = read_jsonl(&final_path(id));
        if !lines.is_empty() {
            return (just_me(lines, &speaker_names(id)), true);
        }
    }
    (read_lines(id), false)
}

// ---------- speakers ----------

/// Names given to a meeting's speakers ("S2" → "Beth").
pub type Names = HashMap<String, String>;

pub fn speaker_names(id: &str) -> Names {
    read_json(&meeting_dir(id).join("speakers.json"))
        .and_then(|v| serde_json::from_value(v).ok())
        .unwrap_or_default()
}

pub fn set_speaker_name(id: &str, speaker: &str, name: Option<&str>) -> std::io::Result<()> {
    let mut names = speaker_names(id);
    match name {
        Some(n) => names.insert(speaker.to_string(), n.to_string()),
        None => names.remove(speaker),
    };
    write_json(&meeting_dir(id).join("speakers.json"), &json!(names))
}

pub fn source_label(src: &str) -> &str {
    match src {
        "me" => "Me",
        "remote" => "Remote",
        "room" => "Room",
        other => other,
    }
}

pub fn mark_label(tag: &str) -> String {
    match tag {
        "action" => "Action item".into(),
        "decision" => "Decision".into(),
        "important" => "Important".into(),
        other => {
            let mut c = other.chars();
            c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
        }
    }
}

/// Who said a line, as shown to people and Claude.
pub fn speaker_of(line: &Line, names: &Names) -> String {
    match &line.speaker {
        Some(s) => names.get(s).cloned().unwrap_or_else(|| s.clone()),
        None => source_label(&line.src).to_string(),
    }
}

/// Join consecutive lines from the same speaker split by a short pause.
pub fn merge_lines(lines: &[Line]) -> Vec<Line> {
    let mut out: Vec<Line> = vec![];
    for ln in lines {
        if let Some(prev) = out.last_mut() {
            if !ln.is_mark() && !prev.is_mark() && prev.src == ln.src && prev.speaker == ln.speaker {
                if let Some(end) = prev.end {
                    if ln.offset - end <= MERGE_GAP_SEC {
                        prev.text = format!("{} {}", prev.text.trim_end(), ln.text.trim());
                        prev.end = ln.end.or(Some(ln.offset));
                        continue;
                    }
                }
            }
        }
        out.push(ln.clone());
    }
    out
}

pub fn format_line(l: &Line, names: &Names) -> String {
    if l.is_mark() {
        format!("[{}] ★ {}", l.clock, mark_label(&l.text))
    } else {
        format!("[{}] {}: {}", l.clock, speaker_of(l, names), l.text.trim())
    }
}

/// Lines (already merged or not) as text, one per line.
pub fn format_lines(lines: &[Line], names: &Names) -> String {
    merge_lines(lines).iter().map(|l| format_line(l, names)).collect::<Vec<_>>().join("\n")
}

/// Transcript lines `reader` hasn't seen yet; advances its cursor. Each Claude session that
/// follows the meeting is its own reader, so one session reading doesn't hide lines from another.
pub fn take_new_lines(id: &str, reader: &str) -> Vec<Line> {
    let safe: String = reader.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(64).collect();
    let dir = meeting_dir(id).join("cursors");
    let _ = fs::create_dir_all(&dir);
    let cursor = dir.join(format!("{}.json", if safe.is_empty() { "default" } else { &safe }));
    let seen = read_json(&cursor).and_then(|v| v["line"].as_u64()).unwrap_or(0) as usize;
    let lines = lines_as_heard(id);
    if lines.len() <= seen {
        return vec![];
    }
    let _ = write_json(&cursor, &json!({ "line": lines.len() }));
    let (at, lines): (Vec<usize>, Vec<Line>) = by_person(id, lines).into_iter().unzip();
    let first_new = at.partition_point(|i| *i < seen);
    just_me(lines, &speaker_names(id)).split_off(first_new)
}

// ---------- paging ----------

#[derive(Debug, Default, Clone)]
pub struct PageQuery {
    pub last_minutes: Option<f64>,
    pub from_minute: Option<f64>,
    pub to_minute: Option<f64>,
    /// Index into the (merged) lines of the selected range.
    pub offset: Option<usize>,
    pub limit: Option<usize>,
    /// Stop adding lines once the text reaches this many characters.
    pub max_chars: usize,
}

#[derive(Debug, Clone)]
pub struct Page {
    pub text: String,
    /// Index of the first line shown, within the selected range.
    pub first: usize,
    pub shown: usize,
    pub total: usize,
    /// Where the next page starts, if there's more.
    pub next: Option<usize>,
}

/// A window of a transcript: by minutes from the start, the last N minutes, and/or line
/// offset and limit. Never cuts lines off silently: `next` says where to continue.
pub fn page(lines: &[Line], names: &Names, q: &PageQuery) -> Page {
    let merged = merge_lines(lines);
    let end_offset = merged.last().map(|l| l.offset).unwrap_or(0.0);
    let selected: Vec<Line> = merged
        .into_iter()
        .filter(|l| q.last_minutes.filter(|m| *m > 0.0).is_none_or(|m| l.offset >= end_offset - m * 60.0))
        .filter(|l| q.from_minute.is_none_or(|m| l.offset >= m * 60.0))
        .filter(|l| q.to_minute.is_none_or(|m| l.offset < m * 60.0))
        .collect();
    let total = selected.len();
    let first = q.offset.unwrap_or(0).min(total);
    let limit = q.limit.filter(|l| *l > 0).unwrap_or(usize::MAX);
    let mut text = String::new();
    let mut shown = 0usize;
    for l in selected.iter().skip(first).take(limit) {
        let row = format_line(l, names);
        if shown > 0 && q.max_chars > 0 && text.len() + row.len() + 1 > q.max_chars {
            break;
        }
        if !text.is_empty() {
            text.push('\n');
        }
        text += &row;
        shown += 1;
    }
    let next = (first + shown < total).then_some(first + shown);
    Page { text, first, shown, total, next }
}

pub fn vocabulary_file_terms() -> String {
    fs::read_to_string(data_dir().join("vocabulary.txt")).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ln(offset: f64, src: &str, speaker: Option<&str>, text: &str) -> Line {
        Line { offset, end: Some(offset + 1.0), clock: format!("{offset}"), src: src.into(),
               speaker: speaker.map(String::from), text: text.into() }
    }

    #[test]
    fn one_person_on_the_mic_is_me() {
        let who = |lines: &[Line], names: &[(&str, &str)]| -> Vec<String> {
            let names: Names = names.iter().map(|(k, n)| (k.to_string(), n.to_string())).collect();
            just_me(lines.to_vec(), &names).iter().map(|l| speaker_of(l, &names)).collect()
        };
        let mut lines = vec![ln(0.0, "me", Some("S1"), "a"), ln(1.0, "remote", Some("Remote S1"), "b"),
                             ln(2.0, "me", Some("?"), "c"), ln(3.0, "remote", Some("Remote S2"), "d")];
        assert_eq!(who(&lines, &[]), ["Me", "Remote S1", "Me", "Remote S2"]);
        assert_eq!(who(&lines, &[("S1", "Beth")]), ["Beth", "Remote S1", "?", "Remote S2"]);
        // Someone else in the room, on the call or before it.
        lines.push(ln(4.0, "room", Some("S2"), "e"));
        assert_eq!(who(&lines, &[]), ["S1", "Remote S1", "?", "Remote S2", "S2"]);
    }

    #[test]
    fn merges_same_speaker_only() {
        let lines = vec![ln(0.0, "room", Some("S1"), "a"), ln(1.5, "room", Some("S1"), "b"),
                         ln(3.0, "room", Some("S2"), "c"), ln(4.0, "mark", None, "action"),
                         ln(4.1, "room", Some("S2"), "d")];
        let m = merge_lines(&lines);
        assert_eq!(m.len(), 4);
        assert_eq!(m[0].text, "a b");
    }

    #[test]
    fn names_and_marks() {
        let mut names = Names::new();
        names.insert("S2".into(), "Beth".into());
        let lines = vec![ln(0.0, "room", Some("S2"), "hi"), ln(5.0, "mark", None, "action"),
                         ln(9.0, "me", None, "yo")];
        let t = format_lines(&lines, &names);
        assert_eq!(t, "[0] Beth: hi\n[5] ★ Action item\n[9] Me: yo");
    }

    #[test]
    fn pages_forward_without_dropping_the_start() {
        let lines: Vec<Line> = (0..100).map(|i| ln(i as f64 * 10.0, "room", Some(&format!("S{}", i % 2)), "word")).collect();
        let names = Names::new();
        let p = page(&lines, &names, &PageQuery { max_chars: 200, ..Default::default() });
        assert_eq!(p.first, 0);
        assert!(p.shown > 0 && p.shown < 100);
        assert_eq!(p.next, Some(p.shown));
        let p2 = page(&lines, &names, &PageQuery { offset: p.next, max_chars: 200, ..Default::default() });
        assert_eq!(p2.first, p.shown);
        let mins = page(&lines, &names, &PageQuery { from_minute: Some(5.0), to_minute: Some(6.0), ..Default::default() });
        assert_eq!(mins.total, 6);
        let last = page(&lines, &names, &PageQuery { last_minutes: Some(1.0), ..Default::default() });
        assert_eq!(last.total, 7);
        let lim = page(&lines, &names, &PageQuery { limit: Some(3), ..Default::default() });
        assert_eq!((lim.shown, lim.next), (3, Some(3)));
    }
}
