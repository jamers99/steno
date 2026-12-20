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

use std::collections::HashMap;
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
    store::env_on("SPEAKERS")
}

/// Whether to tell voices apart in audio with this label ("me" is always the user).
pub fn wanted(label: &str) -> bool {
    enabled() && label != "me"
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

/// How alike two voiceprints are (they're kept unit length, so this is their cosine).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The weighted mean of two voiceprints.
fn blend(a: &[f32], wa: f32, b: &[f32], wb: f32) -> Vec<f32> {
    normalize(a.iter().zip(b).map(|(x, y)| x * wa + y * wb).collect())
}

/// Speakers on the far side of a call are "Remote S1", ...
fn on_remote(key: &str) -> bool {
    key.starts_with("Remote")
}

/// An unnamed speaker: "S2", "Remote S1".
fn is_generic(key: &str) -> bool {
    key.trim_start_matches("Remote ").strip_prefix('S').is_some_and(|n| n.parse::<u32>().is_ok())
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
    // Too short for two turns of the minimum length.
    if len < 2.0 * MIN_TURN_SECS {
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
            (Some(x), Some(y)) => dot(x, y) >= cluster_threshold() + 0.05,
            _ => true,
        };
        if same {
            let next = out.remove(i);
            let prev = &mut out[i - 1];
            if let (Some(x), Some(y)) = (&prev.embedding, &next.embedding) {
                prev.embedding = Some(blend(x, (prev.end - prev.start) as f32, y, (next.end - next.start) as f32));
            }
            prev.end = next.end;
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
        .map(|&j| dot(items[i].as_ref().unwrap(), items[j].as_ref().unwrap())).collect()).collect();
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
            voice.embedding = blend(&old.embedding, old.count.max(1) as f32, embedding, count.max(1) as f32);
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
    /// Saved voices, shared by the copies made for each utterance.
    #[serde(skip)]
    voices: std::sync::Arc<Vec<Voice>>,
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
        t.voices = load_voices().into();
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
                if offset - last_end <= FOLLOW_GAP && on_remote(&who) == (src == "remote") {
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
        let is_remote = on_remote(prefix);
        let long = secs >= NEW_SPEAKER_SECS;
        // Known voices first (only for the room / mic side; remote people could be anyone),
        // and only from enough speech to be sure.
        let voice = self.voices.iter()
            .filter(|_| !is_remote && secs >= 2.0)
            .map(|v| (dot(&v.embedding, e), v.name.clone()))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .filter(|(s, _)| *s >= voice_threshold());
        let cluster = self.clusters.iter()
            .filter(|c| on_remote(&c.key) == is_remote)
            .map(|c| (dot(&c.centroid, e), c.key.clone(), c.secs))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let following = self.last.as_ref()
            .filter(|(who, last_end)| offset - last_end <= FOLLOW_GAP && on_remote(who) == is_remote)
            .map(|(who, _)| who.clone());
        let new_key = |clusters: &[Cluster]| {
            let n = clusters.iter().filter(|c| is_generic(&c.key) && on_remote(&c.key) == is_remote).count() + 1;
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
            .is_none_or(|c| long || dot(&c.centroid, e) >= SHORT_MATCH);
        if !fits {
            return key;
        }
        // Short clips move a speaker's voiceprint less than long ones.
        let w = secs.min(10.0) as f32;
        match self.clusters.iter_mut().find(|c| c.key == key) {
            Some(c) => {
                c.centroid = blend(&c.centroid, c.secs.max(c.count as f32), e, w);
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
/// the voiceprints the live tracker kept for each. Live labels are kept (they came from
/// cleaner, utterance-sized audio), except that a speaker heard for only a few seconds is
/// folded into the nearest voice, and two speakers whose voices clearly match become one.
pub fn tidy_labels(id: &str) -> HashMap<String, String> {
    merge_speakers(Tracker::load(id).clusters)
}

fn merge_speakers(mut groups: Vec<Cluster>) -> HashMap<String, String> {
    let mut renamed: HashMap<String, String> = HashMap::new();
    let weight = |c: &Cluster| c.secs.max(c.count as f32);
    loop {
        // The closest other speaker on the same side.
        let nearest = |i: usize| groups.iter().enumerate()
            .filter(|(j, g)| *j != i && on_remote(&g.key) == on_remote(&groups[i].key))
            .map(|(j, g)| (j, dot(&groups[i].centroid, &g.centroid)))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        // The least heard stray first; else the two most alike voices, kept under the name, or
        // else under the one heard more.
        let stray = (0..groups.len())
            .filter(|&i| weight(&groups[i]) < 2.0 * NEW_SPEAKER_SECS as f32 && is_generic(&groups[i].key))
            .min_by(|&a, &b| weight(&groups[a]).total_cmp(&weight(&groups[b])));
        let pair = match stray.and_then(|i| nearest(i).map(|(j, _)| (i, j))) {
            Some(p) => Some(p),
            None => (0..groups.len())
                .filter_map(|i| nearest(i).map(|(j, s)| (i, j, s)))
                .filter(|p| p.2 >= cluster_threshold() + 0.15)
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .map(|(i, j, _)| {
                    let keep_j = match (is_generic(&groups[i].key), is_generic(&groups[j].key)) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => weight(&groups[j]) >= weight(&groups[i]),
                    };
                    if keep_j { (i, j) } else { (j, i) }
                }),
        };
        let Some((from, to)) = pair else { break };
        let f = groups[from].clone();
        let t = &mut groups[to];
        t.centroid = blend(&t.centroid, weight(t).min(30.0), &f.centroid, weight(&f).min(30.0));
        t.secs += f.secs;
        t.count += f.count;
        let to_key = t.key.clone();
        groups.remove(from);
        renamed.values_mut().filter(|v| **v == f.key).for_each(|v| *v = to_key.clone());
        renamed.insert(f.key, to_key);
    }
    renamed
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
        std::sync::Arc::make_mut(&mut t.voices).push(Voice { name: "Beth".into(), embedding: v(&[0.0, 0.0, 1.0]), count: 5, updated: String::new() });
        assert_eq!(t.assign("room", Some(&v(&[0.1, 0.0, 1.0])), 0.0, 2.0), "Beth");
        assert_eq!(t.assign("room", Some(&v(&[1.0, 0.0, 0.0])), 3.0, 7.0), "S1");
    }

    #[test]
    fn tidying_folds_strays_and_merges_same_voices() {
        let c = |key: &str, e: &[f32], secs: f32| Cluster { key: key.into(), centroid: v(e), count: 1, secs };
        let out = merge_speakers(vec![
            c("S1", &[1.0, 0.05, 0.0], 8.0),
            c("S3", &[1.0, 0.0, 0.05], 2.0),  // a stray label, briefly heard
            c("S2", &[0.0, 1.0, 0.0], 14.0),
            c("S7", &[0.1, 0.9, 0.2], 1.5),   // another stray, sounds like S2
            c("S4", &[1.0, 0.0, 0.05], 9.0),  // the same voice as S1, heard a lot
            c("Beth", &[1.0, 0.05, 0.0], 7.0), // ...and named
        ]);
        assert_eq!(out["S1"], "Beth");
        assert_eq!(out["S3"], "Beth");
        assert_eq!(out["S4"], "Beth");
        assert_eq!(out["S7"], "S2");
        assert!(!out.contains_key("S2"));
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
