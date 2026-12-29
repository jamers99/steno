//! Drops what the mic heard of the far side of a call, word by word (echo.rs has the idea).

use std::collections::HashSet;

use crate::echo::{ECHO_SECS, ECHO_WORDS, Remote, words};
use crate::store::Line;

/// A pause this long ends a phrase.
const PHRASE_GAP: f64 = 0.6;
/// A phrase is an echo if this much of it was said on the far side at that moment,
/// and it's at least `ECHO_WORDS` long.
const ECHO_MATCH: f64 = 0.6;

/// Drops the echoes from what the mic heard, given the lines from the far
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
