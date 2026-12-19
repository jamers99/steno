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
/// Only this much speech (or more) can introduce a new speaker. A shorter stretch gives a
/// noisy voiceprint (on a laptop mic across a table, a 2 s clip of someone can score lower
/// against their own voice than a 5 s clip of someone else), so it joins whoever it's
/// closest to instead.
const NEW_SPEAKER_SECS: f64 = 3.0;
/// A speaker heard for less than this is still a guess: longer speech may join it more easily.
const SETTLED_SECS: f32 = 6.0;
/// How alike a short clip must be to a speaker to be given to them.
const SHORT_MATCH: f32 = 0.25;

/// How alike two stretches of speech (3 s or more) must be to be the same speaker. Measured
/// on a laptop mic across a table: the same person 0.5–0.75, different people 0.2–0.35.
fn cluster_threshold() -> f32 {
    store::env_f64("SPEAKER_THRESHOLD", 0.45) as f32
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
const MIN_TURN_SECS: f64 = 2.5;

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
    // The turns these windows suggest are checked with their whole audio below.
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
    let embed = |a: f64, b: f64| embedder.embed(&audio[(a * rate) as usize..((b * rate) as usize).min(audio.len())]);
    let mut out: Vec<Turn> = merged.into_iter().map(|(a, b, _)| Turn { start: a, end: b, embedding: embed(a, b) }).collect();
    // Undo a split where both sides clearly sound like the same person. (A split that
    // survives but was wrong costs little: both halves still go to the same speaker.)
    let mut i = 1;
    while i < out.len() {
        let same = match (&out[i - 1].embedding, &out[i].embedding) {
            (Some(x), Some(y)) => cosine(x, y) >= cluster_threshold() + 0.05,
            _ => true,
        };
        if same {
            let next = out.remove(i);
            out[i - 1].end = next.end;
            out[i - 1].embedding = embed(out[i - 1].start, out[i - 1].end);
        } else {
            i += 1;
        }
    }
    if out.len() <= 1 {
        return whole();
    }
    out
}

/// Average-linkage agglomerative clustering: merges the two most similar groups while
/// their mean pairwise similarity is at least `threshold`. Returns a group per item
/// (numbered by first appearance), None for items without a voiceprint.
pub fn agglomerate(items: &[Option<Vec<f32>>], threshold: f32) -> Vec<Option<usize>> {
    let idx: Vec<usize> = (0..items.len()).filter(|&i| items[i].is_some()).collect();
    let n = idx.len();
    // sum[a][b]: total similarity between the members of groups a and b.
    let mut sum: Vec<Vec<f32>> = idx.iter().map(|&i| idx.iter()
        .map(|&j| cosine(items[i].as_ref().unwrap(), items[j].as_ref().unwrap())).collect()).collect();
    let mut size = vec![1usize; n];
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut alive = vec![true; n];
    loop {
        let mut best: Option<(usize, usize, f32)> = None;
        for a in (0..n).filter(|&a| alive[a]) {
            for b in ((a + 1)..n).filter(|&b| alive[b]) {
                let avg = sum[a][b] / (size[a] * size[b]) as f32;
                if best.is_none_or(|(_, _, s)| avg > s) {
                    best = Some((a, b, avg));
                }
            }
        }
        let Some((a, b, s)) = best else { break };
        if s < threshold {
            break;
        }
        for k in 0..n {
            let v = sum[a][k] + sum[b][k];
            sum[a][k] = v;
            sum[k][a] = v;
        }
        size[a] += size[b];
        alive[b] = false;
        let moved = std::mem::take(&mut members[b]);
        members[a].extend(moved);
    }
    let mut out = vec![None; items.len()];
    let mut order: Vec<&Vec<usize>> = members.iter().filter(|m| !m.is_empty()).collect();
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
    /// Unit-length mean of the voiceprints assigned to it, weighted by how long each was.
    pub centroid: Vec<f32>,
    pub count: usize,
    /// Seconds of speech behind the centroid.
    #[serde(default)]
    pub secs: f32,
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
        let key = self.best(e, prefix, end - offset, offset);
        self.last = Some((key.clone(), end));
        key
    }

    fn best(&mut self, e: &[f32], prefix: &str, secs: f64, offset: f64) -> String {
        let is_remote = prefix.starts_with("Remote");
        let long = secs >= NEW_SPEAKER_SECS;
        // Known voices first (only for the room / mic side; remote people could be anyone),
        // and only from enough speech to be sure.
        let voice = self.voices.iter()
            .filter(|_| !is_remote && secs >= 2.0)
            .map(|v| (cosine(&v.embedding, e), v.name.clone()))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .filter(|(s, _)| *s >= voice_threshold());
        let cluster = self.clusters.iter()
            .filter(|c| c.key.starts_with("Remote") == is_remote)
            .map(|c| (cosine(&c.centroid, e), c.key.clone(), c.secs))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let following = self.last.as_ref()
            .filter(|(who, last_end)| offset - last_end <= FOLLOW_GAP && who.starts_with("Remote") == is_remote)
            .map(|(who, _)| who.clone());
        let new_key = |clusters: &[Cluster]| {
            let n = clusters.iter().filter(|c| c.key.starts_with(prefix)
                && c.key[prefix.len()..].parse::<usize>().is_ok()).count() + 1;
            format!("{prefix}{n}")
        };
        let key = match (voice, cluster) {
            (Some((vs, name)), Some((cs, _, _))) if vs >= cs => name,
            (Some((_, name)), None) => name,
            (_, Some((cs, key, _))) if cs >= cluster_threshold() => key,
            // A speaker heard only briefly so far is easier to join.
            (_, Some((cs, key, csecs))) if csecs < SETTLED_SECS && cs >= SHORT_MATCH + 0.1 => key,
            (Some((_, name)), _) => name,
            (_, Some((_, _, _))) if long => new_key(&self.clusters),
            // Short and unlike anyone: whoever was just talking, else the closest voice.
            (_, Some((cs, key, _))) => match following {
                Some(who) if cs < SHORT_MATCH => who,
                _ => key,
            },
            (None, None) => new_key(&self.clusters),
        };
        // Only speech that sounds like a speaker shapes their voiceprint: a short clip given
        // to someone because they were just talking may be someone else.
        let fits = self.clusters.iter().find(|c| c.key == key)
            .is_none_or(|c| long || cosine(&c.centroid, e) >= SHORT_MATCH);
        if !fits {
            return key;
        }
        // Short clips move a speaker's voiceprint less than long ones.
        let w = secs.min(10.0) as f32;
        match self.clusters.iter_mut().find(|c| c.key == key) {
            Some(c) => {
                let cw = c.secs.max(c.count as f32);
                c.centroid = normalize(c.centroid.iter().zip(e).map(|(x, y)| x * cw + y * w).collect());
                c.count += 1;
                c.secs += w;
            }
            None => self.clusters.push(Cluster { key: key.clone(), centroid: e.to_vec(), count: 1, secs: w }),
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

/// How a finished meeting's live speaker labels should be tidied (label -> new label), from
/// the voiceprints the live tracker kept for each.
pub fn tidy_labels(id: &str) -> std::collections::HashMap<String, String> {
    let t = Tracker::load(id);
    let items: Vec<(Option<Vec<f32>>, String, f64)> = t.clusters.iter()
        .map(|c| (Some(c.centroid.clone()), c.key.clone(), c.secs.max(c.count as f32) as f64))
        .collect();
    recluster(&items).into_iter().zip(&items)
        .filter_map(|(new, it)| new.map(|n| (it.1.clone(), n)))
        .collect()
}

/// Tidies a whole meeting's speaker labels once it's over. Each item is a stretch of
/// speech: its voiceprint, its live label, and how long it is. Live labels are kept (they
/// came from cleaner, utterance-sized audio) except that a speaker heard for less than a few
/// seconds in total is folded into the voice nearest to it (or the speech before it), and
/// two speakers whose voices clearly match become one. Returns the label for each item
/// (None: keep the live label).
pub fn recluster(items: &[(Option<Vec<f32>>, String, f64)]) -> Vec<Option<String>> {
    let debug = std::env::var("STENO_DEBUG_SPEAKERS").is_ok();
    let mut labels: Vec<String> = items.iter().map(|i| i.1.clone()).collect();
    let generic = |l: &str| l.trim_start_matches("Remote ").strip_prefix('S').is_some_and(|n| n.parse::<u32>().is_ok());
    loop {
        // Each label's voiceprint (weighted by duration) and how much speech it has.
        let mut keys: Vec<String> = labels.iter().filter(|l| l.as_str() != "?").cloned().collect();
        keys.sort();
        keys.dedup();
        let mut groups: Vec<(String, Vec<f32>, f64)> = vec![];
        for k in &keys {
            let mut sum: Option<Vec<f32>> = None;
            let mut secs = 0.0;
            for (it, l) in items.iter().zip(&labels) {
                if l != k {
                    continue;
                }
                secs += it.2;
                if let Some(e) = &it.0 {
                    let w = it.2.min(30.0) as f32;
                    let s = sum.get_or_insert_with(|| vec![0.0; e.len()]);
                    s.iter_mut().zip(e).for_each(|(a, b)| *a += b * w);
                }
            }
            if let Some(sum) = sum {
                groups.push((k.clone(), normalize(sum), secs));
            }
        }
        if debug {
            for g in &groups {
                let sims: Vec<String> = groups.iter().map(|h| format!("{:4}", (cosine(&g.1, &h.1) * 100.0) as i32)).collect();
                eprintln!("DBG {:10} {:6.1}s {}", g.0, g.2, sims.join(""));
            }
        }
        let side = |k: &str| k.starts_with("Remote");
        // The closest other speaker on the same side.
        let nearest = |i: usize| groups.iter().enumerate()
            .filter(|(j, g)| *j != i && side(&g.0) == side(&groups[i].0))
            .map(|(j, g)| (j, cosine(&groups[i].1, &g.1)))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        // A barely heard speaker (one stray label) goes to the nearest voice; two speakers
        // that sound the same are merged into the one heard more (a name beats an "S2").
        let mut change: Option<(String, String)> = None;
        let mut small: Vec<usize> = (0..groups.len()).filter(|&i| groups[i].2 < NEW_SPEAKER_SECS * 2.0 && generic(&groups[i].0)).collect();
        small.sort_by(|&a, &b| groups[a].2.total_cmp(&groups[b].2));
        if let Some(&i) = small.first() {
            if let Some((j, _)) = nearest(i) {
                change = Some((groups[i].0.clone(), groups[j].0.clone()));
            }
        }
        if change.is_none() {
            let mut best: Option<(usize, usize, f32)> = None;
            for i in 0..groups.len() {
                if let Some((j, s)) = nearest(i) {
                    if s >= cluster_threshold() + 0.15 && best.is_none_or(|b| s > b.2) {
                        best = Some((i, j, s));
                    }
                }
            }
            if let Some((i, j, _)) = best {
                let keep_j = match (generic(&groups[i].0), generic(&groups[j].0)) {
                    (true, false) => true,
                    (false, true) => false,
                    _ => groups[j].2 >= groups[i].2,
                };
                let (from, to) = if keep_j { (i, j) } else { (j, i) };
                change = Some((groups[from].0.clone(), groups[to].0.clone()));
            }
        }
        let Some((from, to)) = change else { break };
        if debug {
            eprintln!("DBG {from} -> {to}");
        }
        labels.iter_mut().filter(|l| **l == from).for_each(|l| *l = to.clone());
    }
    items.iter().zip(labels).map(|(it, l)| (l != it.1).then_some(l)).collect()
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
        assert_eq!(t.assign("room", Some(&b), 4.0, 8.0), "S2");
        assert_eq!(t.assign("room", Some(&v(&[0.9, 0.1, 0.0])), 9.0, 11.0), "S1");
        assert_eq!(t.assign("room", None, 11.5, 12.0), "S1"); // short, right after S1
        assert_eq!(t.assign("room", None, 30.0, 30.5), "?");
        assert_eq!(t.assign("remote", Some(&a), 31.0, 34.0), "Remote S1");
    }

    #[test]
    fn a_short_clip_never_makes_a_new_speaker() {
        let mut t = Tracker::default();
        assert_eq!(t.assign("room", Some(&v(&[1.0, 0.0, 0.0])), 0.0, 8.0), "S1");
        assert_eq!(t.assign("room", Some(&v(&[0.0, 1.0, 0.0])), 9.0, 15.0), "S2");
        // 2 s right after S2 and unlike everyone: still S2.
        assert_eq!(t.assign("room", Some(&v(&[0.1, 0.0, 1.0])), 16.0, 18.0), "S2");
        // 2 s, unlike both and not right after anyone: one of the two, not someone new.
        let who = t.assign("room", Some(&v(&[0.3, 0.0, 1.0])), 30.0, 32.0);
        assert!(who == "S1" || who == "S2", "{who}");
        // 4 s unlike everyone: a new person.
        assert_eq!(t.assign("room", Some(&v(&[0.0, 0.0, 1.0])), 40.0, 44.0), "S3");
    }

    #[test]
    fn known_voice_wins() {
        let mut t = Tracker::default();
        t.voices.push(Voice { name: "Beth".into(), embedding: v(&[0.0, 0.0, 1.0]), count: 5, updated: String::new() });
        assert_eq!(t.assign("room", Some(&v(&[0.1, 0.0, 1.0])), 0.0, 2.0), "Beth");
        assert_eq!(t.assign("room", Some(&v(&[1.0, 0.0, 0.0])), 3.0, 7.0), "S1");
    }

    #[test]
    fn recluster_folds_strays_and_merges_same_voices() {
        let a = v(&[1.0, 0.05, 0.0]);
        let a2 = v(&[1.0, 0.0, 0.05]);
        let b = v(&[0.0, 1.0, 0.0]);
        let items = vec![
            (Some(a.clone()), "S1".to_string(), 8.0),
            (Some(a2.clone()), "S3".to_string(), 2.0),          // a stray label, briefly heard
            (Some(b.clone()), "S2".to_string(), 6.0),
            (Some(b.clone()), "S2".to_string(), 5.0),
            (Some(v(&[0.1, 0.9, 0.2])), "S7".to_string(), 1.5), // another stray, sounds like S2
            (Some(a2.clone()), "S4".to_string(), 9.0),           // the same voice as S1, heard a lot
            (Some(a.clone()), "Beth".to_string(), 7.0),          // ...and named
            (None, "S2".to_string(), 3.0),
        ];
        let out = recluster(&items);
        let label = |i: usize| out[i].clone().unwrap_or(items[i].1.clone());
        assert_eq!(label(1), "Beth");
        assert_eq!(label(0), "Beth");
        assert_eq!(label(5), "Beth");
        assert_eq!(label(4), "S2");
        assert_eq!(out[2], None);
        assert_eq!(out[7], None);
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

#[cfg(test)]
mod calibrate_meeting {
    /// CAL_DIR=<meeting dir> cargo test calibrate_meeting -- --ignored --nocapture
    /// Prints how alike the voices of a saved meeting's lines are.
    #[test]
    #[ignore]
    fn line_similarity() {
        let dir = std::path::PathBuf::from(std::env::var("CAL_DIR").unwrap());
        let mut r = claxon::FlacReader::open(dir.join("audio/mic.flac")).unwrap();
        let audio: Vec<f32> = r.samples().map(|s| s.unwrap() as f32 / 32768.0).collect();
        let file = std::env::var("CAL_FILE").unwrap_or("transcript.jsonl".into());
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(dir.join(file)).unwrap()
            .lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let e = super::Embedder::load().unwrap();
        let at = |t: f64| ((t * 16000.0) as usize).min(audio.len());
        let mut embs = vec![];
        for l in &lines {
            let (a, b) = (l["offset"].as_f64().unwrap(), l["end"].as_f64().unwrap());
            embs.push(e.embed(&audio[at(a)..at(b)]));
            println!("{:3} {a:6.1} {:4.1} {:5} {}", embs.len() - 1, b - a, l["speaker"].as_str().unwrap_or(""),
                     l["text"].as_str().unwrap().chars().take(50).collect::<String>());
        }
        print!("    ");
        for j in 0..embs.len() { print!("{j:3}"); }
        println!();
        for i in 0..embs.len() {
            print!("{i:3} ");
            for j in 0..embs.len() {
                match (&embs[i], &embs[j]) {
                    (Some(x), Some(y)) => print!("{:3}", (super::cosine(x, y) * 100.0).round() as i32),
                    _ => print!("  -"),
                }
            }
            println!();
        }
    }
}
