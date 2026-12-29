//! Who spoke when.
//!
//! A segmentation model (pyannote, run with sherpa-onnx) hears where the voice changes, down
//! to short replies and people talking at once. It works a stretch of audio at a time, and
//! what it returns is split too finely: someone at the far end of a table comes out as
//! several voices. But each of those fragments is nearly always one person, so each gets a
//! voiceprint from all of its audio, and fragments that sound alike are put together.
//!
//! Live, that's done per utterance, and the tracker (speakers.rs) says who each voice is.
//! Cleaning up does it over the whole recording at once (cleanup/people.rs).

use anyhow::Result;
use sherpa_onnx::{FastClusteringConfig, OfflineSpeakerDiarization, OfflineSpeakerDiarizationConfig,
                  OfflineSpeakerSegmentationModelConfig, OfflineSpeakerSegmentationPyannoteModelConfig};

use crate::audio::RATE;
use crate::speakers::{self, Embedder};
use crate::speech::{self, Piece};

pub const SEGMENTATION_MODEL: &str = "pyannote-segmentation-3.0.onnx";
/// Tells voices apart within a stretch. Much faster than the voiceprint model, which matters
/// here (it hears everything several times over) and accurate enough for a first split.
pub const SPLIT_MODEL: &str = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx";

/// How much of a voice's audio its voiceprint is made from.
const PRINT_SECS: f64 = 20.0;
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
                num_threads: speakers::THREADS,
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

    /// The voices as the segmentation model splits them: too finely.
    pub fn fragments(&self, audio: &[f32]) -> Vec<Voice> {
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

/// Puts voices that are the same person together: the two most alike, over and over, until
/// no two are as alike as `threshold`.
pub fn combine(mut voices: Vec<Voice>, threshold: f32) -> Vec<Voice> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: f64, end: f64, who: &str) -> Span {
        Span { start, end, who: who.into() }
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
