//! What the mic hears of the far side of a call.
//!
//! On speakers, the mic hears the call too, so what's said there would be in the transcript
//! twice, the second time as if someone in the room said it. (A conference device or a
//! headset mostly prevents that.) Two things give an echo away, both at the moment the far
//! side is talking: it's the same words, or it's the same voice. The voice also works when
//! the words came out garbled.

use std::collections::HashSet;

use crate::store::Line;

/// An echo is heard within this long of the original (word times are off by a little too).
const ECHO_SECS: f64 = 1.0;
/// A pause this long ends a phrase.
const PHRASE_GAP: f64 = 0.6;
/// A phrase is an echo if this much of it was said on the far side at that moment...
const ECHO_MATCH: f64 = 0.6;
/// ...and it's at least this many words. Fewer could be both saying "sounds good".
const ECHO_WORDS: usize = 4;

/// The words of a text, to compare it with another.
fn words(s: &str) -> Vec<String> {
    s.split_whitespace().map(|w| w.trim_matches(|c: char| ".,!?".contains(c)).to_lowercase()).collect()
}

/// Live: whether an utterance from the mic is a copy of a recent one from the far side.
pub fn is_echo(recent_remote: &[(f64, String)], offset: f64, text: &str) -> bool {
    let w = words(text);
    if w.len() < ECHO_WORDS {
        return false;
    }
    recent_remote.iter().any(|(o, rt)| {
        if (o - offset).abs() > 6.0 {
            return false;
        }
        let r = words(rt);
        let common = w.iter().filter(|x| r.contains(x)).count();
        2.0 * common as f64 / (w.len() + r.len()) as f64 > 0.75
    })
}

/// When the far side was talking.
pub struct Remote(Vec<(f64, f64)>);

impl Remote {
    pub fn new(lines: &[Line]) -> Self {
        let mut times: Vec<(f64, f64)> = lines.iter().filter(|l| l.src == "remote")
            .map(|l| (l.offset, l.end.unwrap_or(l.offset) + ECHO_SECS)).collect();
        times.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut joined: Vec<(f64, f64)> = vec![];
        for (start, end) in times {
            match joined.last_mut().filter(|l| start <= l.1) {
                Some(last) => last.1 = last.1.max(end),
                None => joined.push((start, end)),
            }
        }
        Self(joined)
    }

    /// Whether a line from the mic is the voice of someone on the far side (`also_remote`:
    /// their labels on the mic), mostly while the far side was talking.
    pub fn is_heard_in(&self, l: &Line, also_remote: &HashSet<String>) -> bool {
        if l.src != "me" || !l.speaker.as_ref().is_some_and(|s| also_remote.contains(s)) {
            return false;
        }
        let end = l.end.unwrap_or(l.offset).max(l.offset + 0.01);
        let from = self.0.partition_point(|t| t.1 < l.offset);
        let over: f64 = self.0[from..].iter().take_while(|t| t.0 < end).map(|t| t.1.min(end) - t.0.max(l.offset)).sum();
        over >= (end - l.offset) / 2.0
    }
}

/// After the meeting: drops the echoes from what the mic heard, given the lines from the far
/// side. (Lines are words here, or whole Whisper segments when not telling speakers apart.)
pub fn drop(mut mic: Vec<Line>, remote: &[Line], also_remote: &HashSet<String>) -> Vec<Line> {
    let talking = Remote::new(remote);
    mic.retain(|l| !talking.is_heard_in(l, also_remote));
    mic.sort_by(|a, b| a.offset.total_cmp(&b.offset));
    let mut remote: Vec<(f64, String)> = remote.iter().filter(|l| l.src == "remote").flat_map(timed_words).collect();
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
    let words = words(&l.text);
    let each = (l.end.unwrap_or(l.offset) - l.offset) / words.len().max(1) as f64;
    words.into_iter().enumerate().map(|(i, w)| (l.offset + i as f64 * each, w)).collect()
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

    /// What's left of what the mic heard, a phrase each.
    fn left(mic: &[Vec<Line>], remote: &[Vec<Line>], also_remote: &[&str]) -> Vec<String> {
        let also_remote = also_remote.iter().map(|s| s.to_string()).collect();
        drop(mic.concat(), &remote.concat(), &also_remote)
            .chunk_by(|a, b| b.offset - a.offset < 1.0)
            .map(|p| p.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" ")).collect()
    }

    #[test]
    fn the_same_words_at_the_same_moment_are_an_echo() {
        let remote = [said("remote", "Remote S1", 10.0, "Can we ship the new sales report by Friday?"),
                      said("remote", "Remote S1", 20.0, "Sounds good."),
                      said("remote", "Remote S1", 30.0, "I think we should wait for the data.")];
        let mic = [said("me", "S1", 10.2, "can we ship a new sales report by Friday"), // the speakers
                   said("me", "S1", 14.5, "Yes, I can ship the report by Friday."), // an answer
                   said("me", "S1", 20.1, "Sounds good."), // both said it
                   said("me", "S1", 30.0, "No, the numbers are already in the folder.")]; // at once
        assert_eq!(left(&mic, &remote, &[]),
                   ["Yes, I can ship the report by Friday.", "Sounds good.", "No, the numbers are already in the folder."]);
    }

    #[test]
    fn the_same_voice_at_the_same_moment_is_an_echo() {
        let remote = [said("remote", "Remote S1", 10.0, "Can we ship the new sales report by Friday?")];
        let mic = [said("me", "S2", 10.2, "Candy ship"), // garbled
                   said("me", "S1", 11.5, "One moment."), // someone in the room, at once
                   said("me", "S2", 30.0, "I'm in the room now.")]; // they've walked in
        assert_eq!(left(&mic, &remote, &["S2"]), ["One moment.", "I'm in the room now."]);
    }
}
