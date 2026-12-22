//! Who spoke when.
//!
//! A segmentation model (pyannote, run with sherpa-onnx) hears where the voice changes, down
//! to short replies and people talking at once. It works a stretch of audio at a time, and
//! what it returns is split too finely: someone at the far end of a table comes out as
//! several voices. But each of those fragments is nearly always one person, so each gets a
//! voiceprint from all of its audio, and fragments that sound alike are put together.
//!
//! Live, that's done per utterance, and the tracker (speakers.rs) says who each voice is.
//! After the meeting it's done over the whole recording at once (`whole_meeting`).

use std::collections::HashMap;

use anyhow::Result;
use sherpa_onnx::{FastClusteringConfig, OfflineSpeakerDiarization, OfflineSpeakerDiarizationConfig,
                  OfflineSpeakerSegmentationModelConfig, OfflineSpeakerSegmentationPyannoteModelConfig};

use crate::archive;
use crate::audio::RATE;
use crate::speakers::{self, Cluster, Embedder};
use crate::speech::{self, Piece};
use crate::store::{self, Line};

pub const SEGMENTATION_MODEL: &str = "pyannote-segmentation-3.0.onnx";
/// Tells voices apart within a stretch. Much faster than the voiceprint model, which matters
/// here (it hears everything several times over) and accurate enough for a first split.
pub const SPLIT_MODEL: &str = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx";

/// How much of a voice's audio its voiceprint is made from.
const PRINT_SECS: f64 = 20.0;
/// The saved recording is heard this much at a time (it all has to fit in memory).
const BLOCK_SECS: f64 = 600.0;
/// After the meeting, a voice heard for less than this isn't a person of its own.
const MIN_PERSON_SECS: f64 = 20.0;
/// More speech than this doesn't make a voiceprint any surer.
const MAX_WEIGHT_SECS: f64 = 60.0;
/// A word this close to someone's speech is theirs, if nobody was speaking during it.
const NEAR_SECS: f64 = 2.0;

/// One voice: when it spoke (in seconds), and its voiceprint.
pub struct Voice {
    pub turns: Vec<(f64, f64)>,
    pub print: Vec<f32>,
}

impl Voice {
    pub fn secs(&self) -> f64 {
        self.turns.iter().map(|(a, b)| b - a).sum()
    }
}

/// Someone speaking from `start` to `end`.
#[derive(Debug, Clone)]
pub struct Span {
    pub start: f64,
    pub end: f64,
    pub who: String,
}

pub struct Diarizer {
    splitter: OfflineSpeakerDiarization,
    embedder: Embedder,
}

impl Diarizer {
    pub fn load() -> Result<Self> {
        let segmentation = speech::ensure_model(SEGMENTATION_MODEL, &|_, _| {})?.to_string_lossy().into_owned();
        let splitter = OfflineSpeakerDiarization::create(&OfflineSpeakerDiarizationConfig {
            segmentation: OfflineSpeakerSegmentationModelConfig {
                // Each 10 s window starts a quarter of a window after the last.
                pyannote: OfflineSpeakerSegmentationPyannoteModelConfig { model: Some(segmentation), window_shift_ratio: 0.25 },
                num_threads: speakers::threads(),
                ..Default::default()
            },
            embedding: speakers::embedding_config(SPLIT_MODEL)?,
            clustering: FastClusteringConfig { threshold: 0.5, ..Default::default() },
            ..Default::default()
        }).ok_or_else(|| anyhow::anyhow!("couldn't load the speaker segmentation model"))?;
        Ok(Self { splitter, embedder: Embedder::load()? })
    }

    /// The voices in a stretch of audio, in the order they first speak. One that only spoke
    /// too briefly for a voiceprint, or over others, is left out.
    pub fn voices(&self, audio: &[f32]) -> Vec<Voice> {
        combine(self.fragments(audio), speakers::cluster_threshold())
    }

    fn fragments(&self, audio: &[f32]) -> Vec<Voice> {
        let segments = self.splitter.process(audio).map(|r| r.sort_by_start_time()).unwrap_or_default();
        let len = audio.len() as f64 / RATE as f64;
        let mut turns: Vec<(i32, Vec<(f64, f64)>)> = vec![];
        for s in &segments {
            let turn = ((s.start as f64).clamp(0.0, len), (s.end as f64).clamp(0.0, len));
            match turns.iter_mut().find(|(who, _)| *who == s.speaker) {
                Some((_, t)) => t.push(turn),
                None => turns.push((s.speaker, vec![turn])),
            }
        }
        turns.iter().filter_map(|(who, mine)| {
            let others: Vec<(f64, f64)> = turns.iter().filter(|(o, _)| o != who).flat_map(|(_, t)| t.iter().copied()).collect();
            Some(Voice { print: self.embedder.embed(&alone(audio, mine, &others))?, turns: mine.clone() })
        }).collect()
    }
}

/// Up to `PRINT_SECS` of the audio in `turns` while nobody in `others` was speaking, from the
/// longest turns first.
fn alone(audio: &[f32], turns: &[(f64, f64)], others: &[(f64, f64)]) -> Vec<f32> {
    let at = |t: f64| ((t * RATE as f64) as usize).min(audio.len());
    let mut longest = turns.to_vec();
    longest.sort_by(|x, y| (y.1 - y.0).total_cmp(&(x.1 - x.0)));
    let most = (PRINT_SECS * RATE as f64) as usize;
    let mut out = vec![];
    for (start, end) in longest {
        let mut over: Vec<(f64, f64)> = others.iter().copied().filter(|(a, b)| *a < end && *b > start).collect();
        over.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut from = start;
        for (a, b) in over.into_iter().chain([(end, end)]) {
            if a > from {
                out.extend_from_slice(&audio[at(from)..at(a)]);
            }
            from = from.max(b);
        }
        if out.len() >= most {
            break;
        }
    }
    out.truncate(most);
    out
}

/// Who said something between `a` and `b`: whoever spoke for most of it (if several did,
/// whoever was already `talking`), else whoever spoke closest to it, else whoever was talking.
pub fn who_at(spans: &[Span], a: f64, b: f64, talking: Option<&str>) -> String {
    spans.iter()
        // How long they overlap; if they don't, minus the time between them.
        .map(|s| (b.min(s.end) - a.max(s.start) + if talking == Some(&s.who) { 0.01 } else { 0.0 }, s.who.as_str()))
        .max_by(|x, y| x.0.total_cmp(&y.0))
        .filter(|(overlap, _)| *overlap >= -NEAR_SECS)
        .map(|(_, who)| who)
        .or(talking)
        .unwrap_or("?")
        .to_string()
}

/// Gives each word to whoever was speaking. Returns (start, end, speaker, text) per run of
/// the same speaker.
pub fn split_words(spans: &[Span], words: &[Piece]) -> Vec<(f64, f64, String, String)> {
    let mut out: Vec<(f64, f64, String, String)> = vec![];
    for w in words {
        let who = who_at(spans, w.start, w.end, out.last().map(|l| l.2.as_str()));
        match out.last_mut() {
            Some(last) if last.2 == who => {
                last.1 = w.end;
                last.3 = format!("{} {}", last.3, w.text);
            }
            _ => out.push((w.start, w.end, who, w.text.clone())),
        }
    }
    out
}

// ---------------------------------------------------------------- the whole meeting

/// Works out who spoke when in a saved recording. People keep the label they had live
/// (`live`: this source's lines), so names given during the meeting still apply; someone new
/// gets one that isn't `taken`. Returns when each spoke, and their voiceprints.
pub fn whole_meeting(id: &str, source: &str, label: &str, live: &[&Line], taken: Vec<String>,
                     progress: &dyn Fn(f64)) -> Result<(Vec<Span>, Vec<Cluster>)> {
    let diarizer = Diarizer::load()?;
    let mut fragments: Vec<Voice> = vec![];
    let mut block: Vec<f32> = vec![];
    let mut start = 0.0;
    let mut hear = |start: f64, audio: &[f32]| {
        for mut v in diarizer.fragments(audio) {
            v.turns.iter_mut().for_each(|t| *t = (t.0 + start, t.1 + start));
            fragments.push(v);
        }
        progress(start + audio.len() as f64 / RATE as f64);
    };
    archive::stream(id, source, 0.0, RATE as usize, |offset, second| {
        if offset - start >= BLOCK_SECS {
            hear(start, &block);
            block.clear();
            start = offset;
        }
        // Silence where recording was muted.
        block.resize(((offset - start) * RATE as f64).round() as usize, 0.0);
        block.extend_from_slice(second);
        true
    })?;
    hear(start, &block);

    let (named, voices) = (store::speaker_names(id), speakers::load_voices());
    let claims = |people: &[Voice]| claims(people, label, live, &named, &voices);
    let people = combine(fragments, speakers::person_threshold());
    let known = claims(&people).into_iter().filter(|c| c.by != By::LiveLabel).map(|c| c.person).collect::<Vec<_>>();
    let people = fold_brief(people, &known);
    let names = name_people(people.len(), claims(&people), label, taken);
    let spans = people.iter().zip(&names)
        .flat_map(|(p, who)| p.turns.iter().map(|&(start, end)| Span { start, end, who: who.clone() }))
        .collect();
    let clusters = people.into_iter().zip(names)
        .map(|(p, key)| Cluster { key, count: p.turns.len(), secs: p.secs() as f32, centroid: p.print })
        .collect();
    Ok((spans, clusters))
}

/// Puts voices that are the same person together: the two most alike, over and over, until
/// no two are as alike as `threshold`.
fn combine(mut voices: Vec<Voice>, threshold: f32) -> Vec<Voice> {
    // How alike each is to each one before it.
    let mut alike: Vec<Vec<f32>> = (0..voices.len())
        .map(|i| (0..i).map(|j| speakers::dot(&voices[i].print, &voices[j].print)).collect())
        .collect();
    loop {
        let most = alike.iter().enumerate()
            .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, s)| (i, j, *s)))
            .max_by(|x, y| x.2.total_cmp(&y.2));
        let Some((i, j, _)) = most.filter(|m| m.2 >= threshold) else { return voices };
        join(&mut voices, i, j);
        alike.remove(i);
        alike[i..].iter_mut().for_each(|row| { row.remove(i); });
        for k in (0..voices.len()).filter(|&k| k != j) {
            alike[k.max(j)][k.min(j)] = speakers::dot(&voices[k].print, &voices[j].print);
        }
    }
}

/// Makes voice `from` part of voice `to`.
fn join(voices: &mut Vec<Voice>, from: usize, to: usize) {
    let weight = |v: &Voice| v.secs().min(MAX_WEIGHT_SECS) as f32;
    let print = speakers::blend(&voices[to].print, weight(&voices[to]), &voices[from].print, weight(&voices[from]));
    let turns = std::mem::take(&mut voices[from].turns);
    voices[to].print = print;
    voices[to].turns.extend(turns);
    voices.remove(from);
}

/// Gives what was said by anyone heard too briefly to be sure of to whoever they sound most
/// like, unless we know who they are (`known`).
fn fold_brief(people: Vec<Voice>, known: &[usize]) -> Vec<Voice> {
    // In a short meeting, nobody says much.
    let longest = people.iter().map(Voice::secs).fold(0.0, f64::max);
    let enough = MIN_PERSON_SECS.min(longest / 3.0);
    let (mut sure, brief): (Vec<_>, Vec<_>) = people.into_iter().enumerate()
        .partition(|(i, p)| p.secs() >= enough || known.contains(i));
    for (_, b) in brief {
        let alike = |p: &Voice| speakers::dot(&p.print, &b.print);
        if let Some((_, closest)) = sure.iter_mut().max_by(|x, y| alike(&x.1).total_cmp(&alike(&y.1))) {
            closest.turns.extend(&b.turns);
        }
    }
    sure.into_iter().map(|(_, p)| p).collect()
}

/// Why someone may be given a label, the best reason last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum By {
    LiveLabel,
    SavedVoice,
    /// A live label that the user gave a name.
    NamedLabel,
}

#[derive(Debug)]
struct Claim {
    by: By,
    /// How alike the voices are, or how long they had the live label.
    score: f64,
    person: usize,
    who: String,
}

/// Who should get each saved voice's name and each live label: the person it fits best, and
/// nobody else. Someone who only had a little of a live label must not get the name that was
/// given to its owner.
fn claims(people: &[Voice], label: &str, live: &[&Line], named: &store::Names, voices: &[speakers::Voice]) -> Vec<Claim> {
    let mut all: Vec<Claim> = vec![];
    for (person, p) in people.iter().enumerate() {
        all.extend(speakers::matches(voices, label, &p.print)
            .map(|(s, who)| Claim { by: By::SavedVoice, score: s as f64, person, who: who.into() }));
        let mut had: HashMap<&str, f64> = HashMap::new();
        for l in live {
            let Some(who) = l.speaker.as_deref().filter(|s| *s != "?") else { continue };
            let end = l.end.unwrap_or(l.offset);
            *had.entry(who).or_default() += p.turns.iter()
                .map(|(a, b)| (b.min(end) - a.max(l.offset)).max(0.0)).sum::<f64>();
        }
        all.extend(had.into_iter().filter(|(_, secs)| *secs > 0.0).map(|(who, score)| Claim {
            by: if named.contains_key(who) { By::NamedLabel } else { By::LiveLabel }, score, person, who: who.into(),
        }));
    }
    all.sort_by(|a, b| b.by.cmp(&a.by).then(b.score.total_cmp(&a.score)));
    let mut seen: Vec<(By, String)> = vec![];
    all.retain(|c| {
        let first = !seen.contains(&(c.by, c.who.clone()));
        seen.push((c.by, c.who.clone()));
        first
    });
    all
}

/// A label for each person: the best one they have a claim to, else a new one.
fn name_people(people: usize, claims: Vec<Claim>, label: &str, mut taken: Vec<String>) -> Vec<String> {
    let mut names: Vec<Option<String>> = vec![None; people];
    for c in claims {
        if names[c.person].is_none() && !names.iter().flatten().any(|n| *n == c.who) {
            names[c.person] = Some(c.who);
        }
    }
    names.into_iter().map(|n| n.unwrap_or_else(|| {
        let new = speakers::new_label(label, taken.iter().map(String::as_str));
        taken.push(new.clone());
        new
    })).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice(turns: &[(f64, f64)], print: &[f32]) -> Voice {
        Voice { turns: turns.to_vec(), print: speakers::normalize(print.to_vec()) }
    }

    fn span(start: f64, end: f64, who: &str) -> Span {
        Span { start, end, who: who.into() }
    }

    fn line(offset: f64, end: f64, who: &str) -> Line {
        Line { offset, end: Some(end), clock: String::new(), src: "room".into(), speaker: Some(who.into()), text: "...".into() }
    }

    #[test]
    fn fragments_of_a_voice_become_one_person() {
        let fragments = || vec![
            voice(&[(0.0, 40.0)], &[1.0, 0.1, 0.0]),
            voice(&[(40.0, 80.0)], &[0.0, 1.0, 0.1]),
            voice(&[(600.0, 640.0)], &[1.0, 0.0, 0.1]),
            voice(&[(640.0, 642.0)], &[0.3, 0.6, 1.0]), // brief, and most like the second
            voice(&[(700.0, 730.0)], &[0.1, 0.9, 0.0]),
        ];
        let starts = |v: Vec<Voice>| {
            let mut out: Vec<Vec<i32>> = v.iter().map(|p| p.turns.iter().map(|t| t.0 as i32).collect()).collect();
            out.iter_mut().for_each(|t| t.sort());
            out.sort();
            out
        };
        assert_eq!(starts(combine(fragments(), 0.7)), [vec![0, 600], vec![40, 700], vec![640]]);
        assert_eq!(starts(fold_brief(combine(fragments(), 0.7), &[])), [vec![0, 600], vec![40, 640, 700]]);
        // Unless we know who the brief one is. In a short meeting, less is enough.
        assert_eq!(starts(fold_brief(combine(fragments(), 0.7), &[2])), [vec![0, 600], vec![40, 700], vec![640]]);
        let short = vec![voice(&[(0.0, 15.0)], &[1.0, 0.0]), voice(&[(15.0, 28.0)], &[0.0, 1.0]), voice(&[(28.0, 30.0)], &[0.5, 1.0])];
        assert_eq!(starts(fold_brief(short, &[])), [vec![0], vec![15, 28]]);
        assert!(fold_brief(vec![], &[]).is_empty());
    }

    #[test]
    fn people_keep_their_live_labels() {
        let people = [voice(&[(0.0, 50.0)], &[1.0, 0.0, 0.0]), voice(&[(50.0, 90.0)], &[0.0, 1.0, 0.0]),
                      voice(&[(90.0, 120.0)], &[0.0, 0.0, 1.0])];
        // Live, S2 was the first person and half of the second, and S5 the rest of the second.
        let live = [line(0.0, 70.0, "S2"), line(70.0, 90.0, "S5"), line(90.0, 120.0, "?")];
        let live: Vec<&Line> = live.iter().collect();
        let names = |live: &[&Line], named: &[(&str, &str)], voices: &[speakers::Voice]| {
            let named = named.iter().map(|(k, n)| (k.to_string(), n.to_string())).collect();
            name_people(3, claims(&people, "room", live, &named, voices), "room", vec!["S2".into(), "S5".into(), "S7".into()])
        };
        assert_eq!(names(&live, &[], &[]), ["S2", "S5", "S8"]);
        // The first is Beth by voice. S2 was mostly hers, so the second doesn't get it.
        let beth = speakers::Voice { name: "Beth".into(), embedding: vec![1.0, 0.0, 0.0], count: 5, updated: String::new() };
        let all_s2 = line(0.0, 90.0, "S2");
        assert_eq!(names(&[&all_s2], &[], &[beth.clone()]), ["Beth", "S8", "S9"]);
        // What the user called them counts for more than how they sound.
        assert_eq!(names(&live, &[("S2", "Carol")], &[beth]), ["S2", "S5", "S8"]);
    }

    #[test]
    fn words_go_to_whoever_was_speaking() {
        let w = |start: f64, end: f64, text: &str| Piece { start, end, text: text.into() };
        let spans = [span(0.0, 2.0, "S1"), span(2.0, 5.0, "S2"), span(3.0, 3.6, "S1")];
        let out = split_words(&spans, &[w(0.1, 0.5, "Hi"), w(0.6, 1.5, "there."), w(1.9, 2.6, "Hello"),
                                        w(3.1, 3.4, "again"), w(5.5, 6.0, "back.")]);
        let got: Vec<(&str, &str)> = out.iter().map(|l| (l.2.as_str(), l.3.as_str())).collect();
        // "again" was said while both spoke: S2 was already talking.
        assert_eq!(got, [("S1", "Hi there."), ("S2", "Hello again back.")]);
        assert_eq!(who_at(&spans, 9.0, 9.5, None), "?");
    }

    #[test]
    fn a_voiceprint_leaves_out_talking_over_each_other() {
        let audio: Vec<f32> = (0..10).flat_map(|s| vec![s as f32; RATE as usize]).collect();
        let out = alone(&audio, &[(1.0, 2.0), (4.0, 8.0)], &[(5.0, 6.0), (7.5, 9.0)]);
        let secs = |v: f32| out.iter().filter(|x| **x == v).count() as f64 / RATE as f64;
        assert_eq!([1.0, 4.0, 5.0, 6.0, 7.0, 8.0].map(secs), [1.0, 1.0, 0.0, 1.0, 0.5, 0.0]);
    }
}
