//! Telling speakers apart, on this computer.
//!
//! Each voice in an utterance (diarize.rs finds them) gets a voiceprint: a speaker embedding
//! from a small model run on the CPU with sherpa-onnx. It's compared with saved voices
//! (`voices/<name>.json`) first, then with the people heard so far in this meeting, so lines
//! are labelled as they're transcribed: "Beth" for a saved voice, else "S1", "S2"... (or
//! "Remote S1" for the far side of a call). When two labels turn out to be the same person,
//! they're shown as one (`shown_as`), and someone alone on the mic in a call is shown as "Me".
//! Cleaning up a transcript works it out again from the whole recording (cleanup/people.rs).
//!
//! Naming a speaker ("S2 is Beth") is stored per meeting in `speakers.json`, never by
//! rewriting the transcript. Saving their voice keeps the voiceprint so they're recognized
//! in later meetings. Voiceprints never leave this computer and `forget_voice` deletes them.

use std::collections::{HashMap, HashSet};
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

/// Someone heard for less than this is shown as whoever they sound most like.
const PERSON_SECS: f32 = 10.0;

/// How alike two stretches of speech (3 s or more) must be to be the same speaker. Measured
/// on a laptop mic across a table: the same person 0.5–0.75, different people 0.2–0.35.
pub fn cluster_threshold() -> f32 {
    store::env_f64("SPEAKER_THRESHOLD", 0.45) as f32
}

/// How alike two people heard for a while must be to be the same one. Higher, as voiceprints
/// from more speech are cleaner: in a two-hour meeting on a laptop mic, different people
/// reached 0.5.
pub fn person_threshold() -> f32 {
    cluster_threshold() + 0.1
}

fn voice_threshold() -> f32 {
    store::env_f64("VOICE_THRESHOLD", 0.55) as f32
}

pub fn enabled() -> bool {
    store::env_on("SPEAKERS")
}

/// CPU threads for a speaker model. With more, they mostly busy-wait for each other: 4 threads
/// took over 5 times the CPU time of one, to get through 5 minutes of audio in 7 s instead of 12.
pub const THREADS: i32 = 1;

// ---------------------------------------------------------------- embeddings

/// Settings for a voiceprint model, downloading it first if needed.
pub fn embedding_config(file: &str) -> Result<sherpa_onnx::SpeakerEmbeddingExtractorConfig> {
    Ok(sherpa_onnx::SpeakerEmbeddingExtractorConfig {
        model: Some(crate::speech::ensure_model(file, &|_, _| {})?.to_string_lossy().into_owned()),
        num_threads: THREADS,
        ..Default::default()
    })
}

pub struct Embedder {
    extractor: sherpa_onnx::SpeakerEmbeddingExtractor,
}

impl Embedder {
    pub fn load() -> Result<Self> {
        let extractor = sherpa_onnx::SpeakerEmbeddingExtractor::create(&embedding_config(EMBEDDING_MODEL)?)
            .ok_or_else(|| anyhow::anyhow!("couldn't load the speaker model {EMBEDDING_MODEL}"))?;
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
pub fn blend(a: &[f32], wa: f32, b: &[f32], wb: f32) -> Vec<f32> {
    normalize(a.iter().zip(b).map(|(x, y)| x * wa + y * wb).collect())
}

/// Speakers on the far side of a call are "Remote S1", ...
fn on_remote(key: &str) -> bool {
    key.starts_with("Remote")
}

/// The number in "S2" or "Remote S2"; None for a saved voice's name.
fn label_number(key: &str) -> Option<u32> {
    key.strip_prefix("Remote ").unwrap_or(key).strip_prefix('S')?.parse().ok()
}

/// A label for someone new in audio from `src`, given the labels already in use.
pub fn new_label<'a>(src: &str, used: impl Iterator<Item = &'a str>) -> String {
    let remote = src == "remote";
    let last = used.filter(|k| on_remote(k) == remote).filter_map(label_number).max().unwrap_or(0);
    format!("{}S{}", if remote { "Remote " } else { "" }, last + 1)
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

/// The saved voices this could be, and how alike they are. None for the far side of a call:
/// they could be anyone.
pub fn matches<'a>(voices: &'a [Voice], src: &str, print: &[f32]) -> impl Iterator<Item = (f32, &'a str)> {
    let voices = if src == "remote" { &[] } else { voices };
    voices.iter().map(move |v| (dot(&v.embedding, print), v.name.as_str())).filter(|(s, _)| *s >= voice_threshold())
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

impl Cluster {
    /// About how many seconds were heard. Meetings before 0.5 only counted utterances.
    fn heard(&self) -> f32 {
        self.secs.max(self.count as f32)
    }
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

    /// Who each voice in an utterance from `src` that started at `offset` is.
    pub fn assign_all(&mut self, src: &str, voices: &[crate::diarize::Voice], offset: f64) -> Vec<String> {
        // Someone brief may be whoever spoke before this utterance, but not another voice in it.
        let before = self.last.clone();
        let mut latest = before.clone();
        let who = voices.iter().map(|v| {
            self.last = before.clone();
            let (start, end) = v.turns.iter().fold((f64::MAX, 0.0f64), |(a, b), t| (a.min(t.0), b.max(t.1)));
            let who = self.assign(src, Some(&v.print), v.secs(), offset + start, offset + end);
            if latest.as_ref().is_none_or(|(_, e)| offset + end > *e) {
                latest = self.last.clone();
            }
            who
        }).collect();
        self.last = latest;
        who
    }

    /// Who a voice from `src` ("room", "remote", ...) is, from its voiceprint: it spoke for
    /// `secs` between `offset` and `end`.
    pub fn assign(&mut self, src: &str, embedding: Option<&[f32]>, secs: f64, offset: f64, end: f64) -> String {
        let Some(e) = embedding else {
            // Too short to tell: likely whoever just spoke.
            let Some(who) = self.just_spoke(src, offset) else { return "?".into() };
            self.last = Some((who.clone(), end));
            return who;
        };
        let key = self.best(e, src, secs, offset);
        self.last = Some((key.clone(), end));
        key
    }

    /// Who was talking just before `offset`, on the same side of the call.
    fn just_spoke(&self, src: &str, offset: f64) -> Option<String> {
        self.last.as_ref()
            .filter(|(who, end)| offset - end <= FOLLOW_GAP && on_remote(who) == (src == "remote"))
            .map(|(who, _)| who.clone())
    }

    fn best(&mut self, e: &[f32], src: &str, secs: f64, offset: f64) -> String {
        let is_remote = src == "remote";
        let long = secs >= NEW_SPEAKER_SECS;
        // Known voices first, and only from enough speech to be sure.
        let voice = matches(&self.voices, src, e)
            .filter(|_| secs >= 2.0)
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(s, name)| (s, name.to_string()));
        let cluster = self.clusters.iter()
            .filter(|c| on_remote(&c.key) == is_remote)
            .map(|c| (dot(&c.centroid, e), c.key.clone(), c.secs))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let following = self.just_spoke(src, offset);
        let new_key = |clusters: &[Cluster]| new_label(src, clusters.iter().map(|c| c.key.as_str()));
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
                c.centroid = blend(&c.centroid, c.heard(), e, w);
                c.count += 1;
                c.secs += w;
            }
            None => self.clusters.push(Cluster { key: key.clone(), centroid: e.to_vec(), count: 1, secs: w }),
        }
        key
    }

    /// Puts in the people found by cleaning up. Live labels they don't use are kept, as
    /// the live transcript still has them.
    pub fn replace(&mut self, people: Vec<Cluster>) {
        self.clusters.retain(|c| people.iter().all(|p| p.key != c.key));
        self.clusters.extend(people);
    }

    pub fn centroid(&self, key: &str) -> Option<&Cluster> {
        self.clusters.iter().find(|c| c.key == key)
    }
}

/// Labels that are likely someone who already has one, and the label to show instead. Worked
/// out afresh as more is heard, so nothing is final.
pub fn shown_as(people: Vec<Cluster>, names: &store::Names) -> HashMap<String, String> {
    same_people(people, names).1
}

/// Labels on the mic that sound like someone on the far side of the call: the mic hears them
/// from the speakers, or they're in the room and on the call.
pub fn also_remote(people: &[Cluster]) -> HashSet<String> {
    let (remote, mic): (Vec<_>, Vec<_>) = people.iter().partition(|c| on_remote(&c.key));
    mic.into_iter().filter(|m| remote.iter().any(|r| dot(&m.centroid, &r.centroid) >= person_threshold()))
        .map(|m| m.key.clone()).collect()
}

/// Puts labels that are likely the same person together. Returns the people, and the label
/// that each merged one is now shown as.
fn same_people(mut people: Vec<Cluster>, names: &store::Names) -> (Vec<Cluster>, HashMap<String, String>) {
    // The name the user gave them, or a saved voice's (which is its label).
    let name = |c: &Cluster| names.get(&c.key).or((label_number(&c.key).is_none()).then_some(&c.key)).cloned();
    // Whoever comes first keeps their label: people with a name, then the earlier labels.
    people.sort_by_key(|c| (name(c).is_none(), label_number(&c.key)));
    let threshold = person_threshold();
    let mut shown: HashMap<String, String> = HashMap::new();
    loop {
        // The likeliest two to be the same person: they have the same name, else sound alike,
        // else one is brief and unnamed, and the other is whoever they sound most like.
        let mut likeliest: Option<(f32, usize, usize)> = None;
        for (j, b) in people.iter().enumerate() {
            for (i, a) in people[..j].iter().enumerate() {
                let (name_a, name_b) = (name(a), name(b));
                if on_remote(&a.key) != on_remote(&b.key) || (name_a.is_some() && name_b.is_some() && name_a != name_b) {
                    continue;
                }
                let briefer = if a.heard() < b.heard() { a } else { b };
                let likely = match dot(&a.centroid, &b.centroid) {
                    _ if name_a.is_some() && name_a == name_b => 2.0,
                    s if s >= threshold => s,
                    s if briefer.heard() < PERSON_SECS && name(briefer).is_none() => s - 2.0,
                    _ => continue,
                };
                if likeliest.is_none_or(|(most, ..)| likely > most) {
                    likeliest = Some((likely, i, j));
                }
            }
        }
        let Some((likely, i, j)) = likeliest else { return (people, shown) };
        let b = people.remove(j);
        let a = &mut people[i];
        if likely > 0.0 {
            a.centroid = blend(&a.centroid, a.heard(), &b.centroid, b.heard());
            a.secs = a.heard() + b.heard();
            a.count += b.count;
        } else if a.heard() < b.heard() {
            // Only a guess, so the brief one doesn't change the other's voiceprint.
            *a = Cluster { key: a.key.clone(), ..b.clone() };
        }
        shown.values_mut().filter(|v| **v == b.key).for_each(|v| *v = a.key.clone());
        shown.insert(b.key, a.key.clone());
    }
}

/// Saves the voice of a meeting's speaker under `name`, from what was heard in that meeting.
pub fn remember_voice(id: &str, speaker: &str, name: &str) -> Result<()> {
    let (people, shown) = same_people(Tracker::load(id).clusters, &store::speaker_names(id));
    let shown_as = shown.get(speaker).map_or(speaker, |s| s.as_str());
    let c = people.iter().find(|c| c.key == shown_as)
        .ok_or_else(|| anyhow::anyhow!("no voiceprint was recorded for {speaker} in this meeting"))?;
    save_voice(name, &c.centroid, c.count)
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
        assert_eq!(t.assign("room", Some(&a), 3.0, 0.0, 3.0), "S1");
        assert_eq!(t.assign("room", Some(&b), 4.0, 4.0, 8.0), "S2");
        assert_eq!(t.assign("room", Some(&v(&[0.9, 0.1, 0.0])), 2.0, 9.0, 11.0), "S1");
        assert_eq!(t.assign("room", None, 0.5, 11.5, 12.0), "S1"); // short, right after S1
        assert_eq!(t.assign("room", None, 0.5, 30.0, 30.5), "?");
        assert_eq!(t.assign("remote", Some(&a), 3.0, 31.0, 34.0), "Remote S1");
    }

    #[test]
    fn a_short_clip_never_makes_a_new_speaker() {
        let mut t = Tracker::default();
        assert_eq!(t.assign("room", Some(&v(&[1.0, 0.0, 0.0])), 8.0, 0.0, 8.0), "S1");
        assert_eq!(t.assign("room", Some(&v(&[0.0, 1.0, 0.0])), 6.0, 9.0, 15.0), "S2");
        // 2 s right after S2 and unlike everyone: still S2.
        assert_eq!(t.assign("room", Some(&v(&[0.1, 0.0, 1.0])), 2.0, 16.0, 18.0), "S2");
        // 2 s, unlike both and not right after anyone: one of the two, not someone new.
        let who = t.assign("room", Some(&v(&[0.3, 0.0, 1.0])), 2.0, 30.0, 32.0);
        assert!(who == "S1" || who == "S2", "{who}");
        // 4 s unlike everyone: a new person.
        assert_eq!(t.assign("room", Some(&v(&[0.0, 0.0, 1.0])), 4.0, 40.0, 44.0), "S3");
    }

    #[test]
    fn labels_for_the_same_person_are_shown_as_one() {
        let c = |key: &str, print: &[f32], secs: f32| Cluster { key: key.into(), centroid: v(print), count: 1, secs };
        let heard = || vec![c("S1", &[1.0, 0.0, 0.0], 30.0), c("S2", &[0.0, 1.0, 0.0], 30.0),
                            c("S3", &[0.9, 0.2, 0.1], 40.0), // sounds like S1
                            c("S4", &[0.1, 0.3, 1.0], 4.0),
                            c("S5", &[0.0, 0.1, 1.0], 20.0), // like S4
                            c("S6", &[-1.0, 0.4, 0.0], 3.0), // brief, like nobody, closest to S2
                            c("Remote S1", &[1.0, 0.0, 0.0], 5.0)];
        let shown = |names: &[(&str, &str)]| {
            let names = names.iter().map(|(k, n)| (k.to_string(), n.to_string())).collect();
            let mut out: Vec<String> = same_people(heard(), &names).1.into_iter().map(|(a, b)| format!("{a}>{b}")).collect();
            out.sort();
            out
        };
        assert_eq!(shown(&[]), ["S3>S1", "S5>S4", "S6>S2"]);
        // Whoever has a name keeps their label, and two people with names stay apart.
        assert_eq!(shown(&[("S3", "Beth")]), ["S1>S3", "S5>S4", "S6>S2"]);
        assert_eq!(shown(&[("S1", "Al"), ("S3", "Beth")]), ["S5>S4", "S6>S2"]);
        // Two with the same name are one, however they sound.
        assert_eq!(shown(&[("S1", "Beth"), ("S2", "Beth")]), ["S2>S1", "S3>S1", "S5>S4", "S6>S4"]);
        // A voiceprint is made of all that sounds like them, but not of brief guesses (S6).
        let (people, _) = same_people(heard(), &store::Names::new());
        let secs: Vec<(&str, f32)> = people.iter().map(|p| (p.key.as_str(), p.secs)).collect();
        assert_eq!(secs, [("S1", 70.0), ("Remote S1", 5.0), ("S2", 30.0), ("S4", 24.0)]);
    }

    #[test]
    fn known_voice_wins() {
        let mut t = Tracker::default();
        std::sync::Arc::make_mut(&mut t.voices).push(Voice { name: "Beth".into(), embedding: v(&[0.0, 0.0, 1.0]), count: 5, updated: String::new() });
        assert_eq!(t.assign("room", Some(&v(&[0.1, 0.0, 1.0])), 2.0, 0.0, 2.0), "Beth");
        assert_eq!(t.assign("room", Some(&v(&[1.0, 0.0, 0.0])), 4.0, 3.0, 7.0), "S1");
    }
}
