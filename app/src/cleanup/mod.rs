//! Cleaning up a transcript: a better one, made from the saved audio when the user asks.
//!
//! Live transcription hears up to 20 seconds at a time with little context. Afterwards
//! there's time to do better: the saved audio is transcribed again with longer windows.
//! (Not with the previous lines as context: far from the mic, Whisper starts repeating
//! itself, and then each window repeats what the one before it did.) Who spoke when is
//! worked out again from the whole recording (people.rs), which can put right what the live
//! labels, decided on the spot, got wrong. The result goes to `transcript.final.jsonl`; the
//! live transcript is kept as it was.
//!
//! On a call, the mic may hear the far side from the speakers. What it heard of them is
//! dropped (echo.rs), as the call's own audio has it too.
//!
//! The words are transcribed on the transcription thread between live utterances, so a
//! meeting that starts meanwhile doesn't wait for them. Speakers are worked out on a thread
//! of their own, as that takes minutes at a time.
//!
//! Everything about it is in this folder, including how it's kept on disk.

mod echo;
mod people;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, ensure};
use crossbeam_channel::bounded;
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::archive;
use crate::diarize::{self, Span};
use crate::engine::{self, Engine, Models};
use crate::priority;
use crate::speakers::{self, Tracker};
use crate::speech;
use crate::store::{self, Line};

const MAX_SEGMENT_SECS: f64 = 30.0;
/// How often to start again if it's cut short, in case it's what stops Steno.
const MAX_TRIES: u64 = 3;
/// How long to wait before starting it again. A computer that's still starting has better
/// things to do, and one that keeps restarting shouldn't use up the tries.
const WAIT_TO_RETRY: Duration = Duration::from_secs(120);
const IN_FLIGHT: usize = 6;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
/// The meeting being cleaned up, and how far it is (in percent).
static RUNNING: Mutex<Option<(String, u32)>> = Mutex::new(None);

// ---------------------------------------------------------------- how it's going

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// It can be cleaned up (again, if there's an `error`).
    Available,
    /// Queued or running.
    Busy,
    Done,
}

#[derive(Debug, Clone, Serialize)]
pub struct State {
    pub meeting: String,
    pub status: Status,
    pub percent: u32,
    /// Why it failed the last time.
    pub error: Option<String>,
}

/// How a meeting's clean-up is going; an error says why it can't be cleaned up.
pub fn state(id: &str) -> Result<State> {
    if let Some(s) = running().filter(|s| s.meeting == id) {
        return Ok(s);
    }
    let meta = store::get_meta(id);
    let error = meta.get("final").and_then(|f| f["error"].as_str()).map(String::from);
    let state = |status| Ok(State { meeting: id.into(), status, percent: 0, error });
    if is_queued(&meta) {
        return state(Status::Busy);
    }
    if is_done(&meta) {
        return state(Status::Done);
    }
    ensure!(store::meta_str(&meta, "status") == "stopped", "The meeting isn't over yet.");
    ensure!(!archive::sources(id).is_empty(), "The meeting's audio is gone, so its transcript can't be cleaned up.");
    ensure!(store::has_lines(id), "The meeting's transcript is empty.");
    state(Status::Available)
}

/// Whether it still has to run, or was running when Steno (or the computer) stopped.
fn is_queued(meta: &Map<String, Value>) -> bool {
    meta.get("final").is_some_and(|f| f["status"] == "queued")
}

pub fn is_done(meta: &Map<String, Value>) -> bool {
    meta.get("final").is_some_and(|f| f["status"] == "done")
}

/// The clean-up that's running, if any.
pub fn running() -> Option<State> {
    RUNNING.lock().clone().map(|(meeting, percent)| State { meeting, status: Status::Busy, percent, error: None })
}

/// What UIs show: the clean-up that's running, else that of the `latest` meeting.
pub fn current(latest: Option<&str>) -> Option<State> {
    running().or_else(|| state(latest?).ok())
}

pub fn is_failed(meta: &Map<String, Value>) -> bool {
    meta.get("final").is_some_and(|f| f["status"] == "failed")
}

/// The cleaned-up transcript, if there is one.
pub fn lines(id: &str) -> Option<Vec<Line>> {
    is_done(&store::get_meta(id)).then(|| store::read_jsonl(&path(id))).filter(|l| !l.is_empty())
}

fn path(id: &str) -> PathBuf {
    store::meeting_dir(id).join("transcript.final.jsonl")
}

// ---------------------------------------------------------------- starting it

/// Starts cleaning up a meeting's transcript in the background (one meeting at a time),
/// unless that's done or under way. Returns how it was before.
pub fn start(engine: &Arc<Engine>, id: &str) -> Result<State> {
    let before = state(id)?;
    if before.status == Status::Available {
        queue(engine, id, 0, Duration::ZERO);
    }
    Ok(before)
}

/// Forgets a meeting's clean-up, queued or done, as the meeting is being continued.
pub fn discard(id: &str) -> Result<()> {
    ensure!(running().is_none_or(|c| c.meeting != id),
            "The transcript of '{id}' is being cleaned up; try again once that's done.");
    store::update_meta(id, json!({ "final": null }));
    Ok(())
}

/// Starts again if it was cut short.
pub fn resume(engine: &Arc<Engine>, id: &str) {
    let meta = store::get_meta(id);
    if !is_queued(&meta) {
        return;
    }
    match meta["final"]["tries"].as_u64().unwrap_or(1) {
        MAX_TRIES.. => store::update_meta(id, json!({ "final": { "status": "failed", "error": "it was cut short" } })),
        tries => queue(engine, id, tries, WAIT_TO_RETRY),
    }
}

fn queue(engine: &Arc<Engine>, id: &str, tries: u64, wait: Duration) {
    store::update_meta(id, json!({ "final": { "status": "queued", "tries": tries } }));
    engine.emit(engine::Event::State);
    let (e, id) = (engine.clone(), id.to_string());
    priority::spawn("clean-up", move || {
        std::thread::sleep(wait);
        let _one = ONE_AT_A_TIME.lock();
        if !is_queued(&store::get_meta(&id)) {
            return; // the meeting was continued meanwhile
        }
        store::update_meta(&id, json!({ "final": { "status": "queued", "tries": tries + 1 } }));
        *RUNNING.lock() = Some((id.clone(), 0));
        e.emit(engine::Event::State);
        // Right after a meeting, its audio may still be being compressed: this waits for it.
        archive::compress(&id);
        let started = std::time::Instant::now();
        match run(&e, &id) {
            Ok(n) => {
                log::info!("{id}: cleaned up ({n} lines, {:.0}s)", started.elapsed().as_secs_f64());
                store::update_meta(&id, json!({ "final": { "status": "done", "lines": n,
                                                           "finished_at": chrono::Local::now().to_rfc3339() } }));
            }
            Err(err) => {
                log::error!("{id}: cleaning up failed: {err:#}");
                store::update_meta(&id, json!({ "final": { "status": "failed", "error": format!("{err:#}") } }));
            }
        }
        *RUNNING.lock() = None;
        e.emit(engine::Event::State);
    });
}

// ---------------------------------------------------------------- doing it

/// A line of the cleaned-up transcript is cut here (at the end of a sentence once it's this long).
const LINE_SECS: f64 = 15.0;
/// Words further apart than this start a new line.
const LINE_GAP: f64 = 1.5;

fn run(engine: &Arc<Engine>, id: &str) -> Result<usize> {
    // It may have been deleted since, if this was cut short.
    ensure!(!archive::sources(id).is_empty(), "the audio is gone");
    let meta = store::get_meta(id);
    let started = engine::started_at(&meta);
    let vocab = speech::vocabulary_prompt(&store::meta_str(&meta, "vocabulary"));
    let live = store::lines_by_person(id);
    let mut sources: Vec<(String, String)> = archive::sources(id).into_iter()
        .filter_map(|s| engine::label_in(&s, &meta, &live).map(|l| (s, l)))
        .collect();
    // The far side of a call first, to know what the mic may have heard of it.
    sources.sort_by_key(|(_, label)| label != "remote");
    // Each source is heard once for who's speaking and once for the words.
    let passes = if speakers::enabled() { 2.0 } else { 1.0 };
    let total = (sources.iter().map(|(s, _)| archive::duration(id, s)).sum::<f64>() * passes).max(1.0);
    let mut done_secs = 0.0;
    let mut out: Vec<Line> = vec![];

    for (source, label) in &sources {
        let spans = speakers::enabled().then(|| {
            let progress = |secs: f64| set_progress(engine, id, (done_secs + secs) / total);
            who_spoke(id, source, label, &live, &progress)
        });
        if spans.is_some() {
            done_secs += archive::duration(id, source);
        }
        let first = out.len();
        let (tx, rx) = bounded::<Result<Vec<Line>>>(IN_FLIGHT * 2);
        let mut in_flight = 0usize;
        let mut send = |offset: f64, audio: Vec<f32>| -> Result<()> {
            let (tx, label, vocab) = (tx.clone(), label.clone(), vocab.clone());
            engine.run_task(Box::new(move |e: &Engine, models: &mut Models| {
                let _ = tx.send(transcribe(e, models, started, &label, offset, &audio, &vocab));
            }));
            in_flight += 1;
            if in_flight >= IN_FLIGHT {
                out.extend(rx.recv()??);
                in_flight -= 1;
            }
            set_progress(engine, id, (done_secs + offset) / total);
            Ok(())
        };
        archive::utterances(id, source, 0.0, MAX_SEGMENT_SECS, &mut send)?;
        for _ in 0..in_flight {
            out.extend(rx.recv()??);
        }
        done_secs += archive::duration(id, source);
        if let Some(spans) = spans {
            let mut talking: Option<String> = None;
            for w in &mut out[first..] {
                talking = Some(diarize::who_at(&spans, w.offset, w.end.unwrap_or(w.offset), talking.as_deref()));
                w.speaker = talking.clone();
            }
        }
        if label == "me" {
            let heard = out.split_off(first);
            let kept = echo::drop(heard, &out, &speakers::also_remote(&Tracker::load(id).clusters));
            out.extend(kept);
        }
    }

    let mut lines = if speakers::enabled() { join_words(out) } else { out };
    lines.extend(live.iter().filter(|l| l.is_mark()).cloned());
    lines.sort_by(|a, b| a.offset.total_cmp(&b.offset));

    let path = path(id);
    let tmp = path.with_extension("jsonl.tmp");
    let text: String = lines.iter().filter_map(|l| serde_json::to_string(l).ok()).map(|l| l + "\n").collect();
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)?;
    Ok(lines.len())
}

/// Who spoke when in a source: from the whole recording, or if that fails, as it was live.
fn who_spoke(id: &str, source: &str, label: &str, live: &[Line], progress: &dyn Fn(f64)) -> Vec<Span> {
    let started = std::time::Instant::now();
    let live: Vec<&Line> = live.iter().filter(|l| l.same_side(label) && l.speaker.is_some()).collect();
    let mut tracker = Tracker::load(id);
    let taken = tracker.clusters.iter().map(|c| c.key.clone()).collect();
    match people::whole_meeting(id, source, label, &live, taken, progress) {
        Ok((spans, people)) => {
            log::info!("{id}: {} people spoke in {source} ({:.0}s)", people.len(), started.elapsed().as_secs_f64());
            tracker.replace(people);
            tracker.save(id);
            spans
        }
        Err(e) => {
            log::warn!("{id}: keeping the live speaker labels: {e:#}");
            live.iter().filter_map(|l| Some(Span { start: l.offset, end: l.end?, who: l.speaker.clone()? })).collect()
        }
    }
}

fn set_progress(engine: &Engine, id: &str, p: f64) {
    let now = Some((id.to_string(), ((p * 100.0) as u32).min(100)));
    let before = std::mem::replace(&mut *RUNNING.lock(), now.clone());
    if before != now {
        engine.emit(engine::Event::State);
    }
}

/// Transcribes a window of saved audio: a line per word when telling speakers apart (to be
/// given speakers and joined into lines afterwards), else a line per Whisper segment.
fn transcribe(e: &Engine, models: &mut Models, started: chrono::DateTime<chrono::Local>, label: &str, offset: f64,
              audio: &[f32], vocab: &str) -> Result<Vec<Line>> {
    e.ensure_transcriber(models);
    let t = models.transcriber.as_mut().ok_or_else(|| anyhow::anyhow!("speech model unavailable"))?;
    let pieces = t.transcribe_pieces(audio, vocab)?;
    Ok(pieces.into_iter().map(|p| engine::spoken(started, label, offset + p.start, offset + p.end, None, p.text)).collect())
}

/// Joins words into lines: same source and speaker, no long pause, and not too long.
fn join_words(mut words: Vec<Line>) -> Vec<Line> {
    words.sort_by(|a, b| a.src.cmp(&b.src).then(a.offset.total_cmp(&b.offset)));
    let mut lines: Vec<Line> = vec![];
    for w in words {
        if let Some(l) = lines.last_mut() {
            let end = l.end.unwrap_or(l.offset);
            let sentence_done = l.text.ends_with(['.', '?', '!']);
            let long = end - l.offset >= LINE_SECS;
            if l.src == w.src && l.speaker == w.speaker && w.offset - end <= LINE_GAP
                && !(long && sentence_done) && end - l.offset < 2.0 * LINE_SECS {
                l.text = format!("{} {}", l.text, w.text);
                l.end = w.end.or(l.end);
                continue;
            }
        }
        lines.push(w);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_what_can_be_cleaned_up() {
        let id = "cleanup-states";
        let status = || state(id).map(|s| s.status).map_err(|e| e.to_string());
        std::fs::create_dir_all(store::meeting_dir(id)).unwrap();
        store::update_meta(id, json!({ "status": "recording" }));
        assert!(status().unwrap_err().contains("isn't over"));
        store::update_meta(id, json!({ "status": "stopped" }));
        assert!(status().unwrap_err().contains("audio is gone"));
        archive::AudioWriter::new(id, "mic", 0.0).write(&[0.0; 160]);
        assert!(status().unwrap_err().contains("empty"));
        store::append_line(id, &engine::spoken(chrono::Local::now(), "room", 0.0, 1.0, None, "Hi.".into()));
        assert_eq!(status(), Ok(Status::Available));
        assert_eq!(current(Some(id)).unwrap().status, Status::Available);
        store::update_meta(id, json!({ "final": { "status": "queued", "tries": 0 } }));
        assert_eq!(status(), Ok(Status::Busy));
        store::update_meta(id, json!({ "final": { "status": "failed", "error": "no model" } }));
        assert_eq!(status(), Ok(Status::Available));
        assert_eq!(state(id).unwrap().error.as_deref(), Some("no model"));
        // Done stays done once the audio is deleted.
        store::update_meta(id, json!({ "final": { "status": "done", "lines": 1 } }));
        std::fs::remove_dir_all(archive::audio_dir(id)).unwrap();
        assert_eq!(status(), Ok(Status::Done));
        assert!(run(&Engine::new(false), id).unwrap_err().to_string().contains("audio is gone"));
        discard(id).unwrap();
        assert!(status().is_err());
        let _ = std::fs::remove_dir_all(store::meeting_dir(id));
    }
}
