//! Telling speakers apart, on this computer.
//!
//! Each utterance gets a voiceprint (a speaker embedding from a small model run on the CPU
//! with sherpa-onnx). It's compared with saved voices (`voices/<name>.json`) first, then
//! with the people heard so far in this meeting, so lines are labelled as they're
//! transcribed: "Beth" for a saved voice, else "S1", "S2"... (or "Remote S1" on a call).
//!
//! Naming a speaker ("S2 is Beth") is stored per meeting in `speakers.json`, never by
//! rewriting the transcript. Saving their voice keeps the voiceprint so they're recognized
//! in later meetings. Voiceprints never leave this computer and `forget_voice` deletes them.

use std::fs;
use std::path::PathBuf;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::audio::RATE;
use crate::store;

pub const EMBEDDING_MODEL: &str = "wespeaker_en_voxceleb_resnet34_LM.onnx";

/// Utterances shorter than this don't give a reliable voiceprint.
const MIN_SECS: f64 = 1.0;
/// A short utterance this soon after someone spoke is probably still them.
const FOLLOW_GAP: f64 = 2.0;

fn cluster_threshold() -> f32 {
    store::env_f64("SPEAKER_THRESHOLD", 0.5) as f32
}

fn voice_threshold() -> f32 {
    store::env_f64("VOICE_THRESHOLD", 0.55) as f32
}

pub fn enabled() -> bool {
    !matches!(store::env("SPEAKERS").as_deref(), Some("off" | "0" | "false"))
}

// ---------------------------------------------------------------- embeddings

pub struct Embedder {
    extractor: sherpa_onnx::SpeakerEmbeddingExtractor,
}

impl Embedder {
    pub fn load() -> Result<Self> {
        let path = crate::speech::ensure_model(EMBEDDING_MODEL, &|_, _| {})?;
        let threads = std::thread::available_parallelism().map(|n| (n.get() / 4).clamp(1, 4) as i32).unwrap_or(2);
        let config = sherpa_onnx::SpeakerEmbeddingExtractorConfig {
            model: Some(path.to_string_lossy().into_owned()),
            num_threads: threads,
            ..Default::default()
        };
        let extractor = sherpa_onnx::SpeakerEmbeddingExtractor::create(&config)
            .ok_or_else(|| anyhow::anyhow!("couldn't load the speaker model {}", path.display()))?;
        Ok(Self { extractor })
    }

    /// The voiceprint of a stretch of audio (unit length), or None if it's too short.
    pub fn embed(&self, audio: &[f32]) -> Option<Vec<f32>> {
        if (audio.len() as f64) < MIN_SECS * RATE as f64 {
            return None;
        }
        let stream = self.extractor.create_stream()?;
        stream.accept_waveform(RATE as i32, audio);
        stream.input_finished();
        if !self.extractor.is_ready(&stream) {
            return None;
        }
        self.extractor.compute(&stream).map(normalize)
    }
}

pub fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

// ---------------------------------------------------------------- turns within an utterance

const WINDOW_SECS: f64 = 1.5;
const HOP_SECS: f64 = 0.75;
/// Shorter turns are merged into a neighbour: too short to be sure who it was.
const MIN_TURN_SECS: f64 = 1.0;

/// A stretch of an utterance spoken by one person (seconds from its start), with the
/// voiceprint of that stretch.
#[derive(Debug, Clone)]
pub struct Turn {
    pub start: f64,
    pub end: f64,
    pub embedding: Option<Vec<f32>>,
}

/// Splits an utterance where the speaker changes: voiceprints of overlapping 1.5 s windows
/// are grouped by similarity, smoothed, and each resulting turn gets its own voiceprint.
pub fn turns(embedder: &Embedder, audio: &[f32]) -> Vec<Turn> {
    let rate = RATE as f64;
    let len = audio.len() as f64 / rate;
    let whole = || vec![Turn { start: 0.0, end: len, embedding: embedder.embed(audio) }];
    if len < 2.0 * WINDOW_SECS {
        return whole();
    }
    let n = ((len - WINDOW_SECS) / HOP_SECS).floor() as usize + 1;
    let windows: Vec<Option<Vec<f32>>> = (0..n).map(|i| {
        let a = (i as f64 * HOP_SECS * rate) as usize;
        let b = ((i as f64 * HOP_SECS + WINDOW_SECS) * rate) as usize;
        embedder.embed(&audio[a..b.min(audio.len())])
    }).collect();
    // Group the windows: agglomerative clustering with average linkage, so a window that
    // straddles two voices doesn't pull them together.
    let threshold = cluster_threshold() - 0.05;
    let mut labels = agglomerate(&windows, threshold);
    let groups = labels.iter().flatten().max().map(|m| m + 1).unwrap_or(0);
    // A window unlike both its neighbours (which agree) is noise.
    for i in 1..labels.len().saturating_sub(1) {
        if labels[i - 1].is_some() && labels[i - 1] == labels[i + 1] && labels[i] != labels[i - 1] {
            labels[i] = labels[i - 1];
        }
    }
    // Windows without a voiceprint follow the one before.
    for i in 1..labels.len() {
        if labels[i].is_none() {
            labels[i] = labels[i - 1];
        }
    }
    if groups <= 1 {
        return whole();
    }
    // Runs of the same group become turns; a boundary falls between two window centres.
    let mut runs: Vec<(f64, f64, Option<usize>)> = vec![];
    for (i, l) in labels.iter().enumerate() {
        let boundary = i as f64 * HOP_SECS + WINDOW_SECS / 2.0 - HOP_SECS / 2.0;
        match runs.last_mut() {
            Some(r) if r.2 == *l => {}
            Some(r) => {
                r.1 = boundary;
                runs.push((boundary, len, *l));
            }
            None => runs.push((0.0, len, *l)),
        }
    }
    // Merge turns too short to trust into the one before (or after, for the first).
    let mut merged: Vec<(f64, f64, Option<usize>)> = vec![];
    for r in runs {
        match merged.last_mut() {
            Some(m) if r.1 - r.0 < MIN_TURN_SECS || m.2 == r.2 => m.1 = r.1,
            Some(m) if m.1 - m.0 < MIN_TURN_SECS => *m = (m.0, r.1, r.2),
            _ => merged.push(r),
        }
    }
    if merged.len() <= 1 {
        return whole();
    }
    merged.into_iter().map(|(a, b, _)| {
        let slice = &audio[(a * rate) as usize..((b * rate) as usize).min(audio.len())];
        Turn { start: a, end: b, embedding: embedder.embed(slice) }
    }).collect()
}

/// Average-linkage agglomerative clustering: merges the two most similar groups while
/// their mean pairwise similarity is at least `threshold`. Returns a group per item
/// (numbered by first appearance), None for items without a voiceprint.
pub fn agglomerate(items: &[Option<Vec<f32>>], threshold: f32) -> Vec<Option<usize>> {
    let idx: Vec<usize> = (0..items.len()).filter(|&i| items[i].is_some()).collect();
    let n = idx.len();
    let sim: Vec<Vec<f32>> = idx.iter().map(|&i| idx.iter()
        .map(|&j| cosine(items[i].as_ref().unwrap(), items[j].as_ref().unwrap())).collect()).collect();
    let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    loop {
        let mut best: Option<(usize, usize, f32)> = None;
        for a in 0..groups.len() {
            for b in (a + 1)..groups.len() {
                let total: f32 = groups[a].iter().flat_map(|&x| groups[b].iter().map(move |&y| (x, y)))
                    .map(|(x, y)| sim[x][y]).sum();
                let avg = total / (groups[a].len() * groups[b].len()) as f32;
                if best.is_none_or(|(_, _, s)| avg > s) {
                    best = Some((a, b, avg));
                }
            }
        }
        match best {
            Some((a, b, s)) if s >= threshold => {
                let moved = groups.remove(b);
                groups[a].extend(moved);
            }
            _ => break,
        }
    }
    let mut out = vec![None; items.len()];
    let mut order: Vec<&Vec<usize>> = groups.iter().collect();
    order.sort_by_key(|g| g.iter().min().copied());
    for (label, g) in order.into_iter().enumerate() {
        for &x in g {
            out[idx[x]] = Some(label);
        }
    }
    out
}

/// Splits transcribed words between speaker turns (by when each word was said). Returns
/// (start, end, speaker, text) per run of the same speaker.
pub fn split_words(turns: &[Turn], who: &[String], words: &[crate::speech::Piece]) -> Vec<(f64, f64, String, String)> {
    let mut out: Vec<(f64, f64, String, String)> = vec![];
    for w in words {
        let mid = (w.start + w.end) / 2.0;
        let i = turns.iter().position(|t| mid < t.end).unwrap_or(turns.len() - 1);
        match out.last_mut() {
            Some(last) if last.2 == who[i] => {
                last.1 = turns[i].end.max(w.end);
                last.3 = format!("{} {}", last.3, w.text);
            }
            _ => {
                let start = if out.is_empty() { 0.0 } else { turns[i].start.max(0.0).min(w.start) };
                out.push((start, turns[i].end.max(w.end), who[i].clone(), w.text.clone()));
            }
        }
    }
    out
}

// ---------------------------------------------------------------- saved voices

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Voice {
    pub name: String,
    pub embedding: Vec<f32>,
    /// How many utterances the voiceprint was averaged from.
    #[serde(default)]
    pub count: usize,
    #[serde(default)]
    pub updated: String,
}

fn voice_path(name: &str) -> PathBuf {
    store::voices_dir().join(format!("{}.json", store::slug(name, 60)))
}

pub fn load_voices() -> Vec<Voice> {
    let mut out: Vec<Voice> = fs::read_dir(store::voices_dir())
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
                .filter_map(|e| serde_json::from_str(&fs::read_to_string(e.path()).ok()?).ok())
                .collect()
        })
        .unwrap_or_default();
    out.sort_by(|a: &Voice, b| a.name.cmp(&b.name));
    out
}

/// Saves (or refines) a person's voiceprint.
pub fn save_voice(name: &str, embedding: &[f32], count: usize) -> Result<()> {
    anyhow::ensure!(!store::slug(name, 60).is_empty(), "a voice needs a name");
    let mut voice = Voice { name: name.to_string(), embedding: embedding.to_vec(), count,
                            updated: chrono::Local::now().to_rfc3339() };
    // Blend with what's already saved, weighted by how much audio each came from.
    if let Some(old) = load_voices().into_iter().find(|v| store::slug(&v.name, 60) == store::slug(name, 60)) {
        if old.embedding.len() == embedding.len() {
            let (a, b) = (old.count.max(1) as f32, count.max(1) as f32);
            voice.embedding = normalize(old.embedding.iter().zip(embedding).map(|(x, y)| x * a + y * b).collect());
            voice.count = old.count + count;
        }
    }
    store::write_json(&voice_path(name), &serde_json::to_value(&voice)?)?;
    Ok(())
}

pub fn forget_voice(name: &str) -> Result<bool> {
    let path = voice_path(name);
    if !path.exists() {
        return Ok(false);
    }
    fs::remove_file(path)?;
    Ok(true)
}

// ---------------------------------------------------------------- live tracking

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cluster {
    pub key: String,
    /// Unit-length mean of the voiceprints assigned to it.
    pub centroid: Vec<f32>,
    pub count: usize,
}

/// The speakers heard so far in one meeting, saved in `clusters.json` so they can be named
/// (and their voice saved) after the meeting too.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Tracker {
    pub clusters: Vec<Cluster>,
    #[serde(skip)]
    voices: Vec<Voice>,
    #[serde(skip)]
    last: Option<(String, f64)>, // speaker, end offset
}

fn clusters_path(id: &str) -> PathBuf {
    store::meeting_dir(id).join("clusters.json")
}

impl Tracker {
    /// Picks up where a meeting left off (after a crash or when it's resumed).
    pub fn load(id: &str) -> Self {
        let mut t: Tracker = store::read_json(&clusters_path(id))
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        t.voices = load_voices();
        t
    }

    pub fn save(&self, id: &str) {
        let _ = store::write_json(&clusters_path(id), &json!(self));
    }

    /// The speaker of an utterance from `src` ("room", "remote", ...), from its voiceprint.
    pub fn assign(&mut self, src: &str, embedding: Option<&[f32]>, offset: f64, end: f64) -> String {
        let prefix = if src == "remote" { "Remote S" } else { "S" };
        let Some(e) = embedding else {
            // Too short to tell: likely whoever just spoke.
            if let Some((who, last_end)) = self.last.clone() {
                if offset - last_end <= FOLLOW_GAP && who.starts_with("Remote") == (src == "remote") {
                    self.last = Some((who.clone(), end));
                    return who;
                }
            }
            return "?".into();
        };
        let key = self.best(e, prefix);
        self.last = Some((key.clone(), end));
        key
    }

    fn best(&mut self, e: &[f32], prefix: &str) -> String {
        let is_remote = prefix.starts_with("Remote");
        // Known voices first (only for the room / mic side; remote people could be anyone).
        let voice = self.voices.iter()
            .map(|v| (cosine(&v.embedding, e), v.name.clone()))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .filter(|(s, _)| *s >= voice_threshold());
        let cluster = self.clusters.iter_mut()
            .filter(|c| c.key.starts_with("Remote") == is_remote)
            .map(|c| (cosine(&c.centroid, e), c))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let key = match (voice, cluster) {
            (Some((vs, name)), Some((cs, _))) if vs >= cs => name,
            (Some((_, name)), None) => name,
            (_, Some((cs, c))) if cs >= cluster_threshold() => c.key.clone(),
            (Some((_, name)), _) => name,
            _ => {
                let n = self.clusters.iter().filter(|c| c.key.starts_with(prefix)
                    && c.key[prefix.len()..].parse::<usize>().is_ok()).count() + 1;
                format!("{prefix}{n}")
            }
        };
        match self.clusters.iter_mut().find(|c| c.key == key) {
            Some(c) => {
                let w = c.count as f32;
                c.centroid = normalize(c.centroid.iter().zip(e).map(|(x, y)| x * w + y).collect());
                c.count += 1;
            }
            None => self.clusters.push(Cluster { key: key.clone(), centroid: e.to_vec(), count: 1 }),
        }
        key
    }

    pub fn centroid(&self, key: &str) -> Option<&Cluster> {
        self.clusters.iter().find(|c| c.key == key)
    }
}

/// Saves the voice of a meeting's speaker under `name`, from what was heard in that meeting.
pub fn remember_voice(id: &str, speaker: &str, name: &str) -> Result<()> {
    let t = Tracker::load(id);
    let c = t.centroid(speaker)
        .ok_or_else(|| anyhow::anyhow!("no voiceprint was recorded for {speaker} in this meeting"))?;
    save_voice(name, &c.centroid, c.count)
}

// ---------------------------------------------------------------- whole-meeting clustering

/// Re-groups every utterance of a meeting once it's over, starting from the live labels:
/// recomputes each speaker's voiceprint from all their utterances, moves utterances to the
/// closest one, and merges speakers that turn out to be the same person. Returns the new
/// label for each utterance (None where there's no voiceprint: keep the live label).
pub fn recluster(items: &[(Option<Vec<f32>>, String)]) -> Vec<Option<String>> {
    let threshold = cluster_threshold();
    let mut labels: Vec<String> = items.iter().map(|(_, l)| l.clone()).collect();
    for _ in 0..5 {
        // Centroids per label.
        let mut keys: Vec<String> = labels.iter().filter(|l| l.as_str() != "?").cloned().collect();
        keys.sort();
        keys.dedup();
        let centroid = |k: &str, labels: &[String]| -> Option<Vec<f32>> {
            let mut sum: Option<Vec<f32>> = None;
            for ((e, _), l) in items.iter().zip(labels) {
                if let (Some(e), true) = (e, l == k) {
                    let s = sum.get_or_insert_with(|| vec![0.0; e.len()]);
                    s.iter_mut().zip(e).for_each(|(a, b)| *a += b);
                }
            }
            sum.map(normalize)
        };
        let mut cents: Vec<(String, Vec<f32>, usize)> = keys.iter()
            .filter_map(|k| centroid(k, &labels).map(|c| (k.clone(), c, labels.iter().filter(|l| *l == k).count())))
            .collect();
        // Merge speakers whose voices are the same; the more talkative label wins, but a
        // name always beats an "S2".
        let mut merged = false;
        'outer: for i in 0..cents.len() {
            for j in (i + 1)..cents.len() {
                let same_side = cents[i].0.starts_with("Remote") == cents[j].0.starts_with("Remote");
                if same_side && cosine(&cents[i].1, &cents[j].1) >= threshold + 0.1 {
                    let generic = |k: &str| k.starts_with('S') && k[1..].parse::<u32>().is_ok()
                        || k.starts_with("Remote S");
                    let (keep, drop) = match (generic(&cents[i].0), generic(&cents[j].0)) {
                        (true, false) => (j, i),
                        (false, true) => (i, j),
                        _ if cents[i].2 >= cents[j].2 => (i, j),
                        _ => (j, i),
                    };
                    let (k, d) = (cents[keep].0.clone(), cents[drop].0.clone());
                    labels.iter_mut().filter(|l| **l == d).for_each(|l| *l = k.clone());
                    merged = true;
                    break 'outer;
                }
            }
        }
        if merged {
            continue;
        }
        // Move each utterance to its closest speaker.
        let mut moved = false;
        for ((e, _), l) in items.iter().zip(labels.iter_mut()) {
            let Some(e) = e else { continue };
            let side = l.starts_with("Remote");
            if let Some((k, s)) = cents.iter_mut()
                .filter(|c| c.0.starts_with("Remote") == side)
                .map(|c| (c.0.clone(), cosine(&c.1, e)))
                .max_by(|a, b| a.1.total_cmp(&b.1)) {
                if k != *l && s >= threshold {
                    *l = k;
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }
    items.iter().zip(labels).map(|((e, _), l)| e.as_ref().map(|_| l)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: &[f32]) -> Vec<f32> {
        normalize(x.to_vec())
    }

    #[test]
    fn clusters_and_follows() {
        let mut t = Tracker::default();
        let a = v(&[1.0, 0.0, 0.0]);
        let b = v(&[0.0, 1.0, 0.0]);
        assert_eq!(t.assign("room", Some(&a), 0.0, 3.0), "S1");
        assert_eq!(t.assign("room", Some(&b), 4.0, 6.0), "S2");
        assert_eq!(t.assign("room", Some(&v(&[0.9, 0.1, 0.0])), 7.0, 9.0), "S1");
        assert_eq!(t.assign("room", None, 9.5, 10.0), "S1"); // short, right after S1
        assert_eq!(t.assign("room", None, 30.0, 30.5), "?");
        assert_eq!(t.assign("remote", Some(&a), 31.0, 33.0), "Remote S1");
    }

    #[test]
    fn known_voice_wins() {
        let mut t = Tracker::default();
        t.voices.push(Voice { name: "Beth".into(), embedding: v(&[0.0, 0.0, 1.0]), count: 5, updated: String::new() });
        assert_eq!(t.assign("room", Some(&v(&[0.1, 0.0, 1.0])), 0.0, 2.0), "Beth");
        assert_eq!(t.assign("room", Some(&v(&[1.0, 0.0, 0.0])), 3.0, 5.0), "S1");
    }

    #[test]
    fn recluster_merges_and_moves() {
        let a = v(&[1.0, 0.05, 0.0]);
        let a2 = v(&[1.0, 0.0, 0.05]);
        let b = v(&[0.0, 1.0, 0.0]);
        let items = vec![
            (Some(a.clone()), "S1".to_string()),
            (Some(a2.clone()), "S3".to_string()), // same person split live
            (Some(b.clone()), "S2".to_string()),
            (Some(a.clone()), "S2".to_string()),  // mislabelled live
            (None, "S2".to_string()),
        ];
        let out = recluster(&items);
        assert_eq!(out[0], out[1]);
        assert_eq!(out[3], out[0]);
        assert_eq!(out[2].as_deref(), Some("S2"));
        assert_eq!(out[4], None);
    }

    #[test]
    fn agglomerate_keeps_a_mixed_window_from_joining_two_voices() {
        let a = normalize(vec![1.0, 0.0, 0.0]);
        let b = normalize(vec![0.0, 1.0, 0.0]);
        let mixed = normalize(vec![1.0, 1.0, 0.0]); // half of each: 0.71 to both
        let items = vec![Some(mixed), Some(a.clone()), Some(a.clone()), Some(b.clone()), Some(b), None, Some(a)];
        let out = agglomerate(&items, 0.5);
        assert_eq!(out[1], out[2]);
        assert_eq!(out[1], out[6]);
        assert_eq!(out[3], out[4]);
        assert_ne!(out[1], out[3]);
        assert_eq!(out[5], None);
    }

    #[test]
    fn words_follow_the_turn_they_were_said_in() {
        use crate::speech::Piece;
        let turns = vec![Turn { start: 0.0, end: 2.0, embedding: None }, Turn { start: 2.0, end: 5.0, embedding: None }];
        let who = vec!["S1".to_string(), "S2".to_string()];
        let w = |s: f64, e: f64, t: &str| Piece { start: s, end: e, text: t.into() };
        let out = split_words(&turns, &who, &[w(0.1, 0.5, "Hi"), w(0.6, 1.5, "there."), w(2.1, 2.6, "Hello"), w(2.7, 3.0, "back.")]);
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].2.as_str(), out[0].3.as_str()), ("S1", "Hi there."));
        assert_eq!((out[1].2.as_str(), out[1].3.as_str()), ("S2", "Hello back."));
    }
}
