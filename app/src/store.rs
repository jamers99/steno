//! Meeting storage on disk.
//!
//! Layout (`~/.local/share/live-meeting` on Linux, `%LOCALAPPDATA%\live-meeting` on Windows):
//!
//! ```text
//! meetings/<id>/meta.json         title, mode, started/stopped, status, stats
//! meetings/<id>/transcript.jsonl  one utterance per line
//! meetings/<id>/cursors/<s>.json  {"line": N}  lines already handed to each Claude session
//! models/                         downloaded speech models
//! vocabulary.txt                  optional names/terms, one per line
//! ```

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const MERGE_GAP_SEC: f64 = 1.5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Line {
    pub offset: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
    #[serde(default)]
    pub clock: String,
    pub src: String,
    pub text: String,
}

pub fn data_dir() -> PathBuf {
    let root = std::env::var_os("LIVE_MEETING_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join("live-meeting"));
    let _ = fs::create_dir_all(root.join("meetings"));
    root
}

pub fn models_dir() -> PathBuf {
    let d = data_dir().join("models");
    let _ = fs::create_dir_all(&d);
    d
}

pub fn meeting_dir(id: &str) -> PathBuf {
    data_dir().join("meetings").join(id)
}

pub fn new_meeting_id(title: &str) -> String {
    let stamp = chrono::Local::now().format("%Y-%m-%d_%H%M%S").to_string();
    let re = regex::Regex::new(r"[^a-z0-9]+").unwrap();
    let slug: String = re.replace_all(&title.to_lowercase(), "-").trim_matches('-').chars().take(40).collect();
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

// ---------- json helpers ----------

pub fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
}

pub fn write_json(path: &Path, data: &Value) -> std::io::Result<()> {
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(data)?)?;
    fs::rename(tmp, path)
}

pub fn get_meta(id: &str) -> Map<String, Value> {
    match read_json(&meeting_dir(id).join("meta.json")) {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    }
}

pub fn update_meta(id: &str, fields: Value) {
    let mut meta = get_meta(id);
    if let Value::Object(f) = fields {
        meta.extend(f);
    }
    let _ = write_json(&meeting_dir(id).join("meta.json"), &Value::Object(meta));
}

// ---------- transcript ----------

pub fn append_line(id: &str, line: &Line) {
    if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(meeting_dir(id).join("transcript.jsonl")) {
        let _ = writeln!(f, "{}", serde_json::to_string(line).unwrap_or_default());
    }
}

pub fn read_lines(id: &str) -> Vec<Line> {
    let Ok(text) = fs::read_to_string(meeting_dir(id).join("transcript.jsonl")) else {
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

/// Join consecutive lines from the same speaker split by a short pause.
pub fn merge_lines(lines: &[Line]) -> Vec<Line> {
    let mut out: Vec<Line> = vec![];
    for ln in lines {
        if let Some(prev) = out.last_mut() {
            if prev.src == ln.src {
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

pub fn speaker(src: &str) -> &str {
    match src {
        "me" => "Me",
        "remote" => "Remote",
        "room" => "Room",
        other => other,
    }
}

pub fn format_lines(lines: &[Line]) -> String {
    merge_lines(lines)
        .iter()
        .map(|l| format!("[{}] {}: {}", l.clock, speaker(&l.src), l.text.trim()))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Transcript lines `reader` hasn't seen yet; advances its cursor. Each Claude session that
/// follows the meeting is its own reader, so one session reading doesn't hide lines from another.
pub fn take_new_lines(id: &str, reader: &str) -> Vec<Line> {
    let safe: String = reader.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(64).collect();
    let dir = meeting_dir(id).join("cursors");
    let _ = fs::create_dir_all(&dir);
    let cursor = dir.join(format!("{}.json", if safe.is_empty() { "default" } else { &safe }));
    let seen = read_json(&cursor).and_then(|v| v["line"].as_u64()).unwrap_or(0) as usize;
    let lines = read_lines(id);
    if lines.len() <= seen {
        return vec![];
    }
    let _ = write_json(&cursor, &json!({ "line": lines.len() }));
    lines[seen..].to_vec()
}

pub fn lines_since_minutes(id: &str, minutes: f64) -> Vec<Line> {
    let lines = read_lines(id);
    match lines.last() {
        Some(last) if minutes > 0.0 => {
            let from = last.offset - minutes * 60.0;
            lines.into_iter().filter(|l| l.offset >= from).collect()
        }
        _ => lines,
    }
}

pub fn vocabulary_file_terms() -> String {
    fs::read_to_string(data_dir().join("vocabulary.txt")).unwrap_or_default()
}
