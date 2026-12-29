//! What the mic hears of the far side of a call.
//!
//! On speakers, the mic hears the call too, so what's said there would be in the transcript
//! twice, the second time as if someone in the room said it. (A conference device or a
//! headset mostly prevents that.) Two things give an echo away, both at the moment the far
//! side is talking: it's the same words, or it's the same voice. The voice also works when
//! the words came out garbled. (Cleaning up looks closer: cleanup/echo.rs.)

use std::collections::HashSet;

use crate::store::Line;

/// An echo is heard within this long of the original (word times are off by a little too).
pub const ECHO_SECS: f64 = 1.0;
/// An echo is at least this many words. Fewer could be both saying "sounds good".
pub const ECHO_WORDS: usize = 4;

/// The words of a text, to compare it with another.
pub fn words(s: &str) -> Vec<String> {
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
