//! The after-meeting pass: a better transcript once the meeting is over.
//!
//! Live transcription hears up to 20 seconds at a time with little context. Afterwards
//! there's time to do better: the saved audio is transcribed again with longer windows
//! and the previous lines as context (names and numbers come out more consistent). Who
//! said each word comes from the live labels at that moment (they were worked out on
//! utterance-sized audio, which tells voices apart better than these longer windows), tidied
//! over the whole meeting (speakers.rs, `recluster`): stray labels folded in, and labels
//! that turn out to be the same voice merged. The result goes to `transcript.final.jsonl`;
//! the live transcript is kept as it was.
//!
//! It runs on the transcription thread between live utterances, so a meeting that starts
//! meanwhile isn't slowed down. `STENO_FINAL_PASS=off` turns it off.

use std::collections::HashMap;
use std::sync::Arc;

use crossbeam_channel::bounded;
use parking_lot::Mutex;
use serde_json::json;

use crate::archive;
use crate::engine::{self, Engine, Models, Progress};
use crate::speakers;
use crate::speech::{self, FRAME, Segmenter};
use crate::store::{self, Line};

const MAX_SEGMENT_SECS: f64 = 30.0;
const IN_FLIGHT: usize = 6;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

pub fn enabled() -> bool {
    !matches!(store::env("FINAL_PASS").as_deref(), Some("off" | "0" | "false"))
}

/// Starts the pass for a meeting in the background (one meeting at a time).
pub fn queue(engine: &Arc<Engine>, id: &str) {
    if !enabled() || archive::sources(id).is_empty() || store::read_lines(id).is_empty() {
        return;
    }
    store::update_meta(id, json!({ "final": { "status": "queued" } }));
    let (e, id) = (engine.clone(), id.to_string());
    std::thread::spawn(move || {
        let _one = ONE_AT_A_TIME.lock();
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
    let live = store::read_lines(id);
    let sources: Vec<(String, String)> = archive::sources(id).into_iter()
        .filter_map(|s| engine::label_for_source(&s, &meta).map(|l| (s, l)))
        .collect();
    let total: f64 = sources.iter().map(|(s, _)| archive::duration(id, s)).sum::<f64>().max(1.0);
    let mut done_secs = 0.0;
    let mut out: Vec<Line> = vec![];

    for (source, label) in &sources {
        let context: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
        let (tx, rx) = bounded::<anyhow::Result<Vec<Line>>>(IN_FLIGHT * 2);
        let mut in_flight = 0usize;
        let collect = |res: anyhow::Result<Vec<Line>>, out: &mut Vec<Line>| -> anyhow::Result<()> {
            out.extend(res?);
            Ok(())
        };
        let mut seg = Segmenter::new(MAX_SEGMENT_SECS);
        let send = |offset: f64, audio: Vec<f32>, out: &mut Vec<Line>, in_flight: &mut usize| -> anyhow::Result<()> {
            let (tx, label, vocab, context) = (tx.clone(), label.clone(), vocab.clone(), context.clone());
            let want_speaker = speakers::enabled() && label != "me";
            engine.run_task(Box::new(move |e: &Engine, models: &mut Models| {
                let _ = tx.send(transcribe(e, models, started, &label, offset, &audio, &vocab, &context, want_speaker));
            }));
            *in_flight += 1;
            if *in_flight >= IN_FLIGHT {
                collect(rx.recv()?, out)?;
                *in_flight -= 1;
            }
            Ok(())
        };
        let mut err = None;
        archive::stream(id, source, 0.0, FRAME, |offset, frame| {
            if let Some((o, a)) = seg.push(offset, frame) {
                if let Err(e) = send(o, a, &mut out, &mut in_flight) {
                    err = Some(e);
                    return false;
                }
                set_progress(engine, id, (done_secs + offset) / total);
            }
            true
        })?;
        if let Some(e) = err {
            return Err(e);
        }
        if let Some((o, a)) = seg.finish() {
            send(o, a, &mut out, &mut in_flight)?;
        }
        while in_flight > 0 {
            collect(rx.recv()?, &mut out)?;
            in_flight -= 1;
        }
        done_secs += archive::duration(id, source);
    }

    // Speakers: each word gets the live label of that moment, tidied over the whole meeting.
    let mut lines: Vec<Line> = if speakers::enabled() {
        let tidy = speakers::tidy_labels(id);
        let mut prev: HashMap<String, String> = HashMap::new();
        for w in out.iter_mut().filter(|w| w.src != "me") {
            let who = live_speaker_at(&live, &w.src, w.offset, w.end.unwrap_or(w.offset))
                .or_else(|| prev.get(&w.src).cloned())
                .unwrap_or_else(|| "?".into());
            let who = tidy.get(&who).cloned().unwrap_or(who);
            prev.insert(w.src.clone(), who.clone());
            w.speaker = Some(who);
        }
        join_words(out)
    } else {
        out
    };
    lines.extend(live.iter().filter(|l| l.is_mark()).cloned());
    lines.sort_by(|a, b| a.offset.total_cmp(&b.offset));

    let path = store::final_path(id);
    let tmp = path.with_extension("jsonl.tmp");
    let _ = std::fs::remove_file(&tmp);
    for l in &lines {
        store::append_to(&tmp, l);
    }
    std::fs::rename(&tmp, &path)?;
    Ok(lines.len())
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

/// Transcribes a window of saved audio: a line per word when speakers are wanted (to be
/// given speakers and joined into lines afterwards), else a line per Whisper segment.
#[allow(clippy::too_many_arguments)]
fn transcribe(e: &Engine, models: &mut Models, started: chrono::DateTime<chrono::Local>, label: &str, offset: f64,
              audio: &[f32], vocab: &str, context: &Mutex<String>, words: bool)
              -> anyhow::Result<Vec<Line>> {
    e.ensure_transcriber(models);
    let prompt = [vocab, context.lock().as_str()].iter().filter(|s| !s.is_empty()).cloned()
        .collect::<Vec<_>>().join(" ");
    let t = models.transcriber.as_mut().ok_or_else(|| anyhow::anyhow!("speech model unavailable"))?;
    let pieces = t.transcribe_pieces(audio, &prompt, false, words)?;
    if pieces.is_empty() {
        return Ok(vec![]);
    }
    {
        let mut c = context.lock();
        c.push(' ');
        c.push_str(&speech::join(&pieces));
        let keep: String = c.chars().rev().take(400).collect::<Vec<_>>().into_iter().rev().collect();
        *c = keep;
    }
    Ok(pieces.into_iter().map(|p| Line {
        offset: engine::round1(offset + p.start), end: Some(engine::round1(offset + p.end)),
        clock: engine::clock_at(started, offset + p.start), src: label.to_string(), speaker: None, text: p.text,
    }).collect())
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

/// Who the live transcript says was talking at this moment: the live line of the same source
/// covering most of it, else one ending or starting within a couple of seconds.
fn live_speaker_at(live: &[Line], src: &str, a: f64, b: f64) -> Option<String> {
    let mid = (a + b) / 2.0;
    let mut best: Option<(f64, &String)> = None;
    for l in live.iter().filter(|l| l.src == src && !l.is_mark()) {
        let Some(s) = &l.speaker else { continue };
        if s == "?" {
            continue;
        }
        let (c, d) = (l.offset, l.end.unwrap_or(l.offset));
        // Distance from the word to the line (0 inside it).
        let dist = if mid < c { c - mid } else if mid > d { mid - d } else { 0.0 };
        if dist <= 2.0 && best.is_none_or(|(bd, _)| dist < bd) {
            best = Some((dist, s));
        }
    }
    best.map(|(_, s)| s.clone())
}
