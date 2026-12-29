//! Who spoke when, from the whole recording: surer than the live labels, which are decided
//! on the spot. The voices are found as they are live (diarize.rs), then put together across
//! the meeting.

use std::collections::HashMap;

use anyhow::Result;

use crate::archive;
use crate::audio::RATE;
use crate::diarize::{Diarizer, Span, Voice, combine};
use crate::speakers::{self, Cluster};
use crate::store::{self, Line};

/// The saved recording is heard this much at a time (it all has to fit in memory).
const BLOCK_SECS: f64 = 600.0;
/// A voice heard for less than this isn't a person of its own.
const MIN_PERSON_SECS: f64 = 20.0;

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
}
