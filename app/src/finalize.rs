//! The after-meeting pass: a better transcript once the meeting is over.
//!
//! Live transcription hears up to 20 seconds at a time with little context. Afterwards
//! there's time to do better: the saved audio is transcribed again with longer windows.
//! (Not with the previous lines as context: far from the mic, Whisper starts repeating
//! itself, and then each window repeats what the one before it did.) Who
//! spoke when is worked out again from the whole recording (diarize.rs, `whole_meeting`),
//! which can put right what the live labels, decided on the spot, got wrong. The result goes
//! to `transcript.final.jsonl`; the live transcript is kept as it was.
//!
//! On a call, the mic may hear the far side from the speakers. What it heard of them is
//! dropped (`drop_echo`), as the call's own audio has it too.
//!
//! The words are transcribed on the transcription thread between live utterances, so a
//! meeting that starts meanwhile doesn't wait for them. Speakers are worked out on a thread
//! of their own (on a few CPU cores), as that takes minutes at a time. `STENO_FINAL_PASS=off` turns it off.

use std::sync::Arc;
use std::time::Duration;

use crossbeam_channel::bounded;
use parking_lot::Mutex;
use serde_json::json;

use crate::archive;
use crate::diarize::{self, Span};
use crate::engine::{self, Engine, Models, Progress};
use crate::speakers::{self, Tracker};
use crate::speech;
use crate::store::{self, Line};

const MAX_SEGMENT_SECS: f64 = 30.0;
/// How often to start the pass again if it's cut short, in case it's what stops Steno.
const MAX_TRIES: u64 = 3;
/// How long to wait before starting it again. A computer that's still starting has better
/// things to do, and one that keeps restarting shouldn't use up the tries.
const WAIT_TO_RETRY: Duration = Duration::from_secs(120);
const IN_FLIGHT: usize = 6;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

pub fn enabled() -> bool {
    store::env_on("FINAL_PASS")
}

/// Whether the pass still has to run, or was running when Steno (or the computer) stopped.
pub fn was_cut_short(meta: &serde_json::Map<String, serde_json::Value>) -> bool {
    meta.get("final").is_some_and(|f| f["status"] == "queued")
}

/// Starts the pass for a meeting in the background (one meeting at a time).
pub fn queue(engine: &Arc<Engine>, id: &str) {
    let meta = store::get_meta(id);
    let again = was_cut_short(&meta);
    let tries = if again { meta["final"]["tries"].as_u64().unwrap_or(1) } else { 0 };
    if !enabled() || archive::sources(id).is_empty() || store::lines_as_heard(id).is_empty() || tries >= MAX_TRIES {
        if tries > 0 {
            store::update_meta(id, json!({ "final": { "status": "failed", "error": "it was cut short" } }));
        }
        return;
    }
    store::update_meta(id, json!({ "final": { "status": "queued", "tries": tries } }));
    let (e, id) = (engine.clone(), id.to_string());
    std::thread::spawn(move || {
        if again {
            std::thread::sleep(WAIT_TO_RETRY);
        }
        let _one = ONE_AT_A_TIME.lock();
        if !was_cut_short(&store::get_meta(&id)) {
            return; // the meeting was continued meanwhile
        }
        store::update_meta(&id, json!({ "final": { "status": "queued", "tries": tries + 1 } }));
        *e.finalizing.lock() = Some(Progress { meeting: id.clone(), progress: 0.0 });
        e.emit(engine::Event::State);
        let started = std::time::Instant::now();
        match run(&e, &id) {
            Ok(n) => {
                log::info!("{id}: improved transcript ready ({n} lines, {:.0}s)", started.elapsed().as_secs_f64());
                store::update_meta(&id, json!({ "final": { "status": "done", "lines": n,
                                                           "finished_at": chrono::Local::now().to_rfc3339() } }));
            }
            Err(err) => {
                log::error!("{id}: after-meeting pass failed: {err:#}");
                store::update_meta(&id, json!({ "final": { "status": "failed", "error": format!("{err:#}") } }));
            }
        }
        *e.finalizing.lock() = None;
        e.emit(engine::Event::State);
    });
}

/// A line of the final transcript is cut here (at the end of a sentence once it's this long).
const LINE_SECS: f64 = 15.0;
/// Words further apart than this start a new line.
const LINE_GAP: f64 = 1.5;

fn run(engine: &Arc<Engine>, id: &str) -> anyhow::Result<usize> {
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
        let (tx, rx) = bounded::<anyhow::Result<Vec<Line>>>(IN_FLIGHT * 2);
        let mut in_flight = 0usize;
        let mut send = |offset: f64, audio: Vec<f32>| -> anyhow::Result<()> {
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
            let kept = drop_echo(heard, out.iter().filter(|l| l.src == "remote"));
            out.extend(kept);
        }
    }

    let mut lines = if speakers::enabled() { join_words(out) } else { out };
    lines.extend(live.iter().filter(|l| l.is_mark()).cloned());
    lines.sort_by(|a, b| a.offset.total_cmp(&b.offset));

    let path = store::final_path(id);
    let tmp = path.with_extension("jsonl.tmp");
    let text: String = lines.iter().filter_map(|l| serde_json::to_string(l).ok()).map(|l| l + "\n").collect();
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)?;
    Ok(lines.len())
}

/// An echo is heard within this long of the original (word times are off by a little too).
const ECHO_SECS: f64 = 1.0;
/// A pause this long ends a phrase.
const PHRASE_GAP: f64 = 0.6;
/// A phrase is an echo if this much of it was said on the far side at that moment...
const ECHO_MATCH: f64 = 0.6;
/// ...and it's at least this many words. Fewer could be both saying "sounds good".
const ECHO_WORDS: usize = 4;

/// Drops what the mic heard of the far side of a call through the speakers, phrase by phrase:
/// the same words at the same moment. (Lines are words here, or whole Whisper segments when
/// not telling speakers apart.)
fn drop_echo<'a>(mut mic: Vec<Line>, remote: impl Iterator<Item = &'a Line>) -> Vec<Line> {
    mic.sort_by(|a, b| a.offset.total_cmp(&b.offset));
    let mut remote: Vec<(f64, String)> = remote.flat_map(timed_words).collect();
    remote.sort_by(|a, b| a.0.total_cmp(&b.0));
    let said = |(at, word): &(f64, String)| {
        let from = remote.partition_point(|(t, _)| *t < at - ECHO_SECS);
        remote[from..].iter().take_while(|(t, _)| *t <= at + ECHO_SECS).any(|(_, w)| w == word)
    };
    let same_phrase = |a: &Line, b: &Line| a.speaker == b.speaker && b.offset - a.end.unwrap_or(a.offset) <= PHRASE_GAP;
    let mut out = vec![];
    for phrase in mic.chunk_by(same_phrase) {
        let words: Vec<(f64, String)> = phrase.iter().flat_map(timed_words).collect();
        let echoed = words.iter().filter(|w| said(w)).count();
        if words.len() < ECHO_WORDS || (echoed as f64) < ECHO_MATCH * words.len() as f64 {
            out.extend_from_slice(phrase);
        }
    }
    out
}

/// The words of a line, and about when each was said.
fn timed_words(l: &Line) -> Vec<(f64, String)> {
    let words = engine::words(&l.text);
    let each = (l.end.unwrap_or(l.offset) - l.offset) / words.len().max(1) as f64;
    words.into_iter().enumerate().map(|(i, w)| (l.offset + i as f64 * each, w)).collect()
}

/// Who spoke when in a source: from the whole recording, or if that fails, as it was live.
fn who_spoke(id: &str, source: &str, label: &str, live: &[Line], progress: &dyn Fn(f64)) -> Vec<Span> {
    let started = std::time::Instant::now();
    let live: Vec<&Line> = live.iter().filter(|l| l.same_side(label) && l.speaker.is_some()).collect();
    let mut tracker = Tracker::load(id);
    let taken = tracker.clusters.iter().map(|c| c.key.clone()).collect();
    match diarize::whole_meeting(id, source, label, &live, taken, progress) {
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
    let mut f = engine.finalizing.lock();
    let changed = f.as_ref().is_none_or(|x| (p as f32 - x.progress).abs() >= 0.01);
    *f = Some(Progress { meeting: id.to_string(), progress: (p as f32).clamp(0.0, 1.0) });
    drop(f);
    if changed {
        engine.emit(engine::Event::State);
    }
}

/// Transcribes a window of saved audio: a line per word when telling speakers apart (to be
/// given speakers and joined into lines afterwards), else a line per Whisper segment.
fn transcribe(e: &Engine, models: &mut Models, started: chrono::DateTime<chrono::Local>, label: &str, offset: f64,
              audio: &[f32], vocab: &str) -> anyhow::Result<Vec<Line>> {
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

    fn said(src: &str, speaker: &str, from: f64, text: &str) -> Vec<Line> {
        text.split(' ').enumerate().map(|(i, w)| {
            let offset = from + i as f64 * 0.3;
            Line { offset, end: Some(offset + 0.3), clock: String::new(), src: src.into(), speaker: Some(speaker.into()), text: w.into() }
        }).collect()
    }

    #[test]
    fn what_the_mic_hears_of_the_far_side_is_dropped() {
        let remote = [said("remote", "Remote S1", 10.0, "Can we ship the new sales report by Friday?"),
                      said("remote", "Remote S1", 20.0, "Sounds good."),
                      said("remote", "Remote S1", 30.0, "I think we should wait for the data.")].concat();
        let mic = [said("me", "S2", 10.2, "can we ship a new sales report by Friday"), // the speakers
                   said("me", "S1", 13.5, "Yes, I can ship the report by Friday."), // an answer
                   said("me", "S1", 20.1, "Sounds good."), // both said it
                   said("me", "S1", 30.0, "No, the numbers are already in the folder.")].concat(); // at once
        let left = join_words(drop_echo(mic, remote.iter()));
        let text: Vec<&str> = left.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(text, ["Yes, I can ship the report by Friday.", "Sounds good.", "No, the numbers are already in the folder."]);
    }
}
