//! The meeting's audio, kept so nothing is lost if the app crashes, and so the transcript
//! can be cleaned up after the meeting.
//!
//! While recording, each source (mic, speaker output) is written as raw 16 kHz mono 16-bit
//! PCM to `audio/<source>/<offset ms>.pcm`, a new file every minute. Raw PCM has no header
//! to finish, so a crash leaves every byte written usable. When the meeting ends, each
//! source's chunks become one `audio/<source>.flac`, with silence where recording was
//! muted, so a position in the file is the same as an offset in the transcript.

use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use parking_lot::Mutex;

use crate::audio::{self, RATE};
use crate::speech::{FRAME, SAVED_BATCH, Segmenter};
use crate::store;

const CHUNK_SECS: f64 = 60.0;
pub const DEFAULT_KEEP_DAYS: f64 = 30.0;

pub fn audio_dir(id: &str) -> PathBuf {
    store::meeting_dir(id).join("audio")
}

fn chunk_dir(id: &str, source: &str) -> PathBuf {
    audio_dir(id).join(source)
}

pub fn flac_path(id: &str, source: &str) -> PathBuf {
    audio_dir(id).join(format!("{source}.flac"))
}

// ---------------------------------------------------------------- writing

/// Writes one source's audio while recording.
pub struct AudioWriter {
    dir: PathBuf,
    file: Option<File>,
    offset: f64,
    in_chunk: usize,
}

impl AudioWriter {
    /// `offset`: seconds since the meeting started at which this audio begins.
    pub fn new(id: &str, source: &str, offset: f64) -> Self {
        let dir = chunk_dir(id, source);
        let _ = fs::create_dir_all(&dir);
        Self { dir, file: None, offset, in_chunk: 0 }
    }

    pub fn write(&mut self, samples: &[f32]) {
        if self.file.is_none() || self.in_chunk as f64 >= CHUNK_SECS * RATE as f64 {
            if let Some(f) = self.file.take() {
                let _ = f.sync_data();
            }
            let path = self.dir.join(format!("{:010}.pcm", (self.offset * 1000.0).round() as u64));
            self.file = File::create(&path).map_err(|e| log::warn!("can't write {}: {e}", path.display())).ok();
            self.in_chunk = 0;
        }
        let bytes: Vec<u8> = samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
        if let Some(f) = self.file.as_mut() {
            // Unbuffered: once written, the bytes are the kernel's and survive the app crashing.
            let _ = f.write_all(&bytes);
        }
        self.in_chunk += samples.len();
        self.offset += samples.len() as f64 / RATE as f64;
    }
}

impl Drop for AudioWriter {
    fn drop(&mut self) {
        if let Some(f) = self.file.take() {
            let _ = f.sync_data();
        }
    }
}

// ---------------------------------------------------------------- reading

/// Sources with audio for a meeting ("mic", "monitor", or a test label).
pub fn sources(id: &str) -> Vec<String> {
    let mut out: Vec<String> = fs::read_dir(audio_dir(id))
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    if e.path().is_dir() {
                        Some(name)
                    } else {
                        name.strip_suffix(".flac").map(String::from)
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out.dedup();
    out
}

/// (start offset in samples, path), in order.
fn chunks(id: &str, source: &str) -> Vec<(usize, PathBuf)> {
    let mut out: Vec<(usize, PathBuf)> = fs::read_dir(chunk_dir(id, source))
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| {
                    let p = e.path();
                    let ms: u64 = p.file_stem()?.to_str()?.parse().ok()?;
                    (p.extension()? == "pcm").then_some(((ms as f64 / 1000.0 * RATE as f64).round() as usize, p))
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

fn chunk_len(path: &Path) -> usize {
    fs::metadata(path).map(|m| m.len() as usize / 2).unwrap_or(0)
}

/// Seconds of audio recorded for a source (to the end of its last chunk).
pub fn duration(id: &str, source: &str) -> f64 {
    let flac = flac_path(id, source);
    if let Ok(r) = claxon::FlacReader::open(&flac) {
        let info = r.streaminfo();
        return info.samples.unwrap_or(0) as f64 / info.sample_rate as f64;
    }
    chunks(id, source).last().map(|(start, p)| (start + chunk_len(p)) as f64 / RATE as f64).unwrap_or(0.0)
}

/// Cuts a saved source into utterances from `from` seconds on, as live recording does.
pub fn utterances(id: &str, source: &str, from: f64, max_secs: f64,
                  mut f: impl FnMut(f64, Vec<f32>) -> Result<()>) -> Result<()> {
    let mut seg = Segmenter::new(max_secs, SAVED_BATCH);
    let mut result = Ok(());
    stream(id, source, from, FRAME, |offset, frame| {
        result = seg.push(offset, frame).into_iter().try_for_each(|(o, a)| f(o, a));
        result.is_ok()
    })?;
    result?;
    seg.finish().into_iter().try_for_each(|(o, a)| f(o, a))
}

/// Feeds a source's audio from `from` seconds on, in blocks of `block` samples, to
/// `f(offset_seconds, samples)`; `f` returns false to stop. Muted stretches are skipped
/// (chunks) or silent (FLAC).
pub fn stream(id: &str, source: &str, from: f64, block: usize, mut f: impl FnMut(f64, &[f32]) -> bool) -> Result<()> {
    let from_sample = (from.max(0.0) * RATE as f64) as usize;
    let flac = flac_path(id, source);
    let mut buf: Vec<f32> = Vec::with_capacity(block);
    if flac.exists() {
        let mut r = claxon::FlacReader::open(&flac).with_context(|| format!("reading {}", flac.display()))?;
        let mut pos = 0usize;
        let mut start = from_sample;
        for s in r.samples() {
            let s = s?;
            if pos >= from_sample {
                buf.push(audio::sample(s as i16));
                if buf.len() == block {
                    if !f(start as f64 / RATE as f64, &buf) {
                        return Ok(());
                    }
                    start += block;
                    buf.clear();
                }
            }
            pos += 1;
        }
        return Ok(());
    }
    for (start, path) in chunks(id, source) {
        let len = chunk_len(&path);
        if start + len <= from_sample {
            continue;
        }
        let mut bytes = vec![];
        File::open(&path)?.read_to_end(&mut bytes)?;
        let skip = from_sample.saturating_sub(start);
        let mut at = start + skip;
        for pair in bytes.chunks_exact(2).skip(skip) {
            buf.push(audio::sample(i16::from_le_bytes([pair[0], pair[1]])));
            if buf.len() == block {
                if !f((at + 1 - block) as f64 / RATE as f64, &buf) {
                    return Ok(());
                }
                buf.clear();
            }
            at += 1;
        }
        // Don't carry a partial block across a chunk boundary: there may be a gap.
        buf.clear();
    }
    Ok(())
}

// ---------------------------------------------------------------- compressing

/// Reads the chunks in order as one continuous stream, silence filling the gaps.
struct ChunkSource {
    chunks: Vec<(usize, PathBuf)>,
    next: usize,
    pos: usize,
    total: usize,
    current: Option<(usize, usize, BufReader<File>)>, // start, len, reader
}

impl ChunkSource {
    fn new(chunks: Vec<(usize, PathBuf)>) -> Self {
        let total = chunks.last().map(|(s, p)| s + chunk_len(p)).unwrap_or(0);
        Self { chunks, next: 0, pos: 0, total, current: None }
    }

    fn sample(&mut self) -> i32 {
        loop {
            if let Some((start, len, r)) = self.current.as_mut() {
                if self.pos < *start {
                    return 0;
                }
                if self.pos < *start + *len {
                    let mut b = [0u8; 2];
                    return if r.read_exact(&mut b).is_ok() { i16::from_le_bytes(b) as i32 } else { 0 };
                }
                self.current = None;
            }
            let Some((start, path)) = self.chunks.get(self.next).cloned() else { return 0 };
            self.next += 1;
            let len = chunk_len(&path);
            // Overlapping chunks (shouldn't happen): skip what's already been covered.
            let Ok(file) = File::open(&path) else { continue };
            let mut r = BufReader::new(file);
            let skip = self.pos.saturating_sub(start).min(len);
            let _ = std::io::copy(&mut (&mut r).take(skip as u64 * 2), &mut std::io::sink());
            self.current = Some((start + skip, len - skip, r));
        }
    }
}

impl flacenc::source::Source for ChunkSource {
    fn channels(&self) -> usize {
        1
    }
    fn bits_per_sample(&self) -> usize {
        16
    }
    fn sample_rate(&self) -> usize {
        RATE as usize
    }
    fn read_samples<F: flacenc::source::Fill>(&mut self, block_size: usize, dest: &mut F)
        -> Result<usize, flacenc::error::SourceError> {
        let n = block_size.min(self.total - self.pos);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.sample());
            self.pos += 1;
        }
        dest.fill_interleaved(&out)?;
        Ok(n)
    }
    fn len_hint(&self) -> Option<usize> {
        Some(self.total)
    }
}

/// Whether a meeting has audio that `compress` hasn't got to.
pub fn uncompressed(id: &str) -> bool {
    sources(id).iter().any(|s| !flac_path(id, s).exists() && !chunks(id, s).is_empty())
}

/// Turns each source's chunks into one FLAC file and removes the chunks. If that's already
/// being done, waits for it. If it fails, the chunks are still there to use.
pub fn compress(id: &str) {
    if let Err(err) = try_compress(id) {
        log::error!("{id}: compressing audio failed: {err:#}");
    }
}

fn try_compress(id: &str) -> Result<()> {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let _one = ONE_AT_A_TIME.lock();
    use flacenc::component::BitRepr;
    use flacenc::error::Verify;
    for source in sources(id) {
        let parts = chunks(id, &source);
        if parts.is_empty() {
            continue;
        }
        let out = flac_path(id, &source);
        if out.exists() {
            // Shouldn't happen (resuming turns the FLAC back into chunks): don't lose it.
            fs::rename(&out, out.with_extension(format!("flac.{}.bak", chrono::Local::now().timestamp())))?;
        }
        let config = flacenc::config::Encoder::default().into_verified()
            .map_err(|e| anyhow::anyhow!("flac config: {e:?}"))?;
        let stream = flacenc::encode_with_fixed_block_size(&config, ChunkSource::new(parts), config.block_size)
            .map_err(|e| anyhow::anyhow!("flac encode: {e:?}"))?;
        let mut sink = flacenc::bitsink::ByteSink::new();
        stream.write(&mut sink).map_err(|e| anyhow::anyhow!("flac write: {e:?}"))?;
        let tmp = out.with_extension("flac.tmp");
        fs::write(&tmp, sink.as_slice())?;
        fs::rename(&tmp, &out)?;
        fs::remove_dir_all(chunk_dir(id, &source))?;
        log::info!("{id}: saved {}", out.display());
    }
    Ok(())
}

/// Turns FLAC files back into chunks, so a meeting that's continued ends up in one file.
pub fn uncompress(id: &str) -> Result<()> {
    for source in sources(id) {
        let flac = flac_path(id, &source);
        if !flac.exists() {
            continue;
        }
        {
            let mut w = AudioWriter::new(id, &source, 0.0);
            stream(id, &source, 0.0, RATE as usize, |_, s| {
                w.write(s);
                true
            })?;
        }
        fs::remove_file(&flac)?;
    }
    Ok(())
}

/// Deletes the audio (never the transcript) of meetings older than `STENO_KEEP_AUDIO_DAYS`
/// (default 30; 0 keeps audio forever).
pub fn apply_retention(active: Option<&str>) {
    let days = store::env_f64("KEEP_AUDIO_DAYS", DEFAULT_KEEP_DAYS);
    if days <= 0.0 {
        return;
    }
    let cutoff = chrono::Local::now() - chrono::Duration::seconds((days * 86400.0) as i64);
    for id in store::list_meeting_ids() {
        if Some(id.as_str()) == active || !audio_dir(&id).exists() {
            continue;
        }
        let meta = store::get_meta(&id);
        let when = ["stopped_at", "started_at"].iter()
            .find_map(|k| chrono::DateTime::parse_from_rfc3339(&store::meta_str(&meta, k)).ok());
        if when.is_some_and(|w| w < cutoff) && matches!(store::meta_str(&meta, "status").as_str(), "stopped" | "") {
            if fs::remove_dir_all(audio_dir(&id)).is_ok() {
                log::info!("{id}: deleted audio older than {days} days");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_streams_and_compresses() {
        let id = "t1";
        fs::create_dir_all(store::meeting_dir(id)).unwrap();
        let tone: Vec<f32> = (0..RATE as usize * 3).map(|i| ((i as f32) * 0.05).sin() * 0.5).collect();
        {
            let mut w = AudioWriter::new(id, "mic", 0.0);
            w.write(&tone);
        }
        {
            // A second stretch after a 2 s gap (as after muting).
            let mut w = AudioWriter::new(id, "mic", 5.0);
            w.write(&tone[..RATE as usize]);
        }
        assert!((duration(id, "mic") - 6.0).abs() < 0.01);
        let mut seen = vec![];
        stream(id, "mic", 2.5, 1600, |o, s| { seen.push((o, s.len())); true }).unwrap();
        assert!((seen[0].0 - 2.5).abs() < 0.001, "{:?}", seen[0]);
        assert!(seen.iter().any(|(o, _)| (*o - 5.0).abs() < 0.001));
        assert!(uncompressed(id));
        try_compress(id).unwrap();
        assert!(!uncompressed(id));
        assert!(flac_path(id, "mic").exists());
        assert!(!chunk_dir(id, "mic").exists());
        assert!((duration(id, "mic") - 6.0).abs() < 0.01);
        let mut total = 0;
        stream(id, "mic", 0.0, 1600, |_, s| { total += s.len(); true }).unwrap();
        assert_eq!(total, RATE as usize * 6);
        let _ = fs::remove_dir_all(store::meeting_dir(id));
    }
}
