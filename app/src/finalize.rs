//! The after-meeting pass: a better transcript once the meeting is over.
//!
//! Live transcription hears up to 20 seconds at a time with little context. Afterwards
//! there's time to do better: the saved audio is transcribed again with longer windows
//! and the previous lines as context (names and numbers come out more consistent), and
//! speakers are re-grouped over the whole meeting (speakers.rs, `recluster`), keeping the
//! live labels and names. The result goes to `transcript.final.jsonl`; the live
//! transcript is kept as it was.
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

struct Done {
    line: Line,
    embedding: Option<Vec<f32>>,
}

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
    let mut out: Vec<Done> = vec![];

    for (source, label) in &sources {
        let context: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
        let (tx, rx) = bounded::<anyhow::Result<Vec<Done>>>(IN_FLIGHT * 2);
        let mut in_flight = 0usize;
        let collect = |res: anyhow::Result<Vec<Done>>, out: &mut Vec<Done>| -> anyhow::Result<()> {
            out.extend(res?);
            Ok(())
        };
        let mut seg = Segmenter::new(MAX_SEGMENT_SECS);
        let send = |offset: f64, audio: Vec<f32>, out: &mut Vec<Done>, in_flight: &mut usize| -> anyhow::Result<()> {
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

    // Speakers: start from what the live transcript said for the same moment, then re-group
    // over the whole meeting.
    let initial: Vec<String> = out.iter().map(|d| live_speaker(&live, &d.line)).collect();
    let items: Vec<(Option<Vec<f32>>, String)> = out.iter().zip(&initial)
        .map(|(d, l)| (d.embedding.clone(), l.clone()))
        .collect();
    let refined = speakers::recluster(&items);
    let mut lines: Vec<Line> = out.into_iter().zip(initial).zip(refined)
        .map(|((d, init), new)| {
            let mut l = d.line;
            if l.src != "me" && speakers::enabled() {
                l.speaker = Some(new.unwrap_or(init));
            }
            l
        })
        .collect();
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

#[allow(clippy::too_many_arguments)]
fn transcribe(e: &Engine, models: &mut Models, started: chrono::DateTime<chrono::Local>, label: &str, offset: f64,
              audio: &[f32], vocab: &str, context: &Mutex<String>, want_speaker: bool)
              -> anyhow::Result<Vec<Done>> {
    e.ensure_transcriber(models);
    let prompt = [vocab, context.lock().as_str()].iter().filter(|s| !s.is_empty()).cloned()
        .collect::<Vec<_>>().join(" ");
    let t = models.transcriber.as_mut().ok_or_else(|| anyhow::anyhow!("speech model unavailable"))?;
    let pieces = t.transcribe_pieces(audio, &prompt, false, want_speaker)?;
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
    let line = |start: f64, end: f64, text: String| Line {
        offset: engine::round1(offset + start), end: Some(engine::round1(offset + end)),
        clock: engine::clock_at(started, offset + start), src: label.to_string(), speaker: None, text,
    };
    let end = audio.len() as f64 / crate::audio::RATE as f64;
    let turns = match (want_speaker, models.embedder()) {
        (true, Some(e)) => speakers::turns(e, audio),
        _ => return Ok(vec![Done { line: line(0.0, end, speech::join(&pieces)), embedding: None }]),
    };
    // One entry per turn; who it is gets decided over the whole meeting afterwards.
    let ids: Vec<String> = (0..turns.len()).map(|i| i.to_string()).collect();
    Ok(speakers::split_words(&turns, &ids, &pieces).into_iter().map(|(a, b, i, text)| {
        let t = &turns[i.parse::<usize>().unwrap_or(0)];
        Done { line: line(a, b, text), embedding: t.embedding.clone() }
    }).collect())
}

/// The live speaker label covering most of a final line's time.
fn live_speaker(live: &[Line], line: &Line) -> String {
    let (a, b) = (line.offset, line.end.unwrap_or(line.offset));
    let mut overlap: HashMap<String, f64> = HashMap::new();
    for l in live.iter().filter(|l| l.src == line.src && !l.is_mark()) {
        let (c, d) = (l.offset, l.end.unwrap_or(l.offset));
        let o = (b.min(d) - a.max(c)).max(0.0);
        if o > 0.0 {
            if let Some(s) = &l.speaker {
                *overlap.entry(s.clone()).or_default() += o;
            }
        }
    }
    overlap.into_iter().max_by(|x, y| x.1.total_cmp(&y.1)).map(|(s, _)| s).unwrap_or_else(|| "?".into())
}
