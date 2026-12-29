//! Speech models: downloading them, voice activity detection, and Whisper transcription.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use whisper_rs::{DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
                 WhisperContextParameters, WhisperState, WhisperVadContext, WhisperVadContextParams};

use crate::audio::RATE;
use crate::store;

const HF: &str = "https://huggingface.co";
pub const VAD_MODEL: &str = "ggml-silero-v5.1.2.bin";

/// Whether this build can run Whisper on a GPU.
pub const GPU_BUILD: bool = cfg!(any(feature = "vulkan", feature = "cuda"));

/// Default model: large-v3-turbo on a GPU build, small.en on CPU. `STENO_MODEL`
/// overrides it with a whisper.cpp model name (e.g. `base.en`, `medium.en-q5_0`).
pub fn whisper_model_name() -> String {
    store::env("MODEL")
        .unwrap_or_else(|| if GPU_BUILD { "large-v3-turbo-q5_0".into() } else { "small.en-q5_1".into() })
}

fn model_url(file: &str) -> String {
    if file == crate::diarize::SEGMENTATION_MODEL {
        format!("{HF}/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx")
    } else if [crate::speakers::EMBEDDING_MODEL, crate::diarize::SPLIT_MODEL].contains(&file) {
        format!("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{file}")
    } else if file == VAD_MODEL {
        format!("{HF}/ggml-org/whisper-vad/resolve/main/{file}")
    } else {
        format!("{HF}/ggerganov/whisper.cpp/resolve/main/{file}")
    }
}

/// Path to a model file, downloading it first if needed. `progress(done, total)` is
/// called as it downloads.
pub fn ensure_model(file: &str, progress: &dyn Fn(u64, Option<u64>)) -> Result<PathBuf> {
    // Live transcription and cleaning up may want the same one.
    static ONE_AT_A_TIME: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _one = ONE_AT_A_TIME.lock();
    let path = store::models_dir().join(file);
    if path.exists() {
        return Ok(path);
    }
    let url = model_url(file);
    log::info!("downloading {url}");
    let mut resp = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()?
        .get(&url)
        .send()?
        .error_for_status()
        .with_context(|| format!("downloading {file}"))?;
    let total = resp.content_length();
    let part = path.with_extension("part");
    let mut out = fs::File::create(&part)?;
    let mut buf = vec![0u8; 1 << 16];
    let mut done = 0u64;
    loop {
        let n = resp.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        progress(done, total);
    }
    out.flush()?;
    fs::rename(&part, &path)?;
    Ok(path)
}

// ---------------------------------------------------------------- voice activity

pub trait Vad: Send {
    /// Probability that each of these frames (of `FRAME` samples) contains speech.
    fn speech_probs(&mut self, frames: &[f32]) -> Vec<f32>;
}

/// Silero (via whisper.cpp), which starts afresh each time it's run. So it hears the last
/// `CONTEXT` of audio again before the new frames, and costs less per frame the more it's
/// given at once.
pub struct SileroVad {
    ctx: WhisperVadContext,
    before: Vec<f32>,
}

const CONTEXT: usize = VAD_CHUNK * 22; // 0.7 s
/// Quieter than this is no sound at all: nothing playing, or a mic that's switched off.
const NO_SOUND: f32 = 1.5 / 32768.0;

impl SileroVad {
    pub fn new(model: &Path) -> Result<Self> {
        gpu();
        let mut params = WhisperVadContextParams::new();
        params.set_n_threads(1);
        params.set_use_gpu(false);
        let ctx = WhisperVadContext::new(&model.to_string_lossy(), params)
            .map_err(|e| anyhow::anyhow!("loading VAD model: {e:?}"))?;
        Ok(Self { ctx, before: vec![] })
    }
}

impl Vad for SileroVad {
    fn speech_probs(&mut self, frames: &[f32]) -> Vec<f32> {
        let n = frames.len() / FRAME;
        let start = self.before.len();
        self.before.extend_from_slice(frames);
        let silent = frames.iter().all(|s| s.abs() < NO_SOUND);
        let probs = if silent || self.ctx.detect_speech(&self.before).is_err() {
            vec![0.0; n]
        } else {
            self.ctx.probabilities()[start / VAD_CHUNK..].chunks(FRAME / VAD_CHUNK)
                .map(|p| p.iter().copied().fold(0.0, f32::max)).collect()
        };
        self.before.drain(..self.before.len().saturating_sub(CONTEXT));
        probs
    }
}

/// Fallback when Silero can't load: loud-enough-above-background means speech.
pub struct EnergyVad {
    floor: Option<f32>,
}

impl EnergyVad {
    pub fn new() -> Self {
        Self { floor: None }
    }
}

impl Vad for EnergyVad {
    fn speech_probs(&mut self, frames: &[f32]) -> Vec<f32> {
        frames.chunks(FRAME).map(|frame| {
            let rms = (frame.iter().map(|x| x * x).sum::<f32>() / frame.len() as f32).sqrt() + 1e-9;
            let floor = *self.floor.get_or_insert(rms);
            let speech = rms > (floor * 3.0).max(0.006);
            if !speech && rms < floor * 4.0 {
                self.floor = Some(0.95 * floor + 0.05 * rms);
            }
            if speech { 1.0 } else { 0.0 }
        }).collect()
    }
}

pub fn make_vad() -> Box<dyn Vad> {
    let path = store::models_dir().join(VAD_MODEL);
    match path.exists().then(|| SileroVad::new(&path)) {
        Some(Ok(v)) => Box::new(v),
        Some(Err(e)) => {
            log::warn!("Silero VAD unavailable, using energy detection: {e}");
            Box::new(EnergyVad::new())
        }
        None => Box::new(EnergyVad::new()),
    }
}

// ---------------------------------------------------------------- segmenting

pub const VAD_CHUNK: usize = 512;
pub const FRAME: usize = VAD_CHUNK * 3; // 96 ms
pub const FRAME_SEC: f64 = FRAME as f64 / RATE as f64;
const PRE_ROLL_FRAMES: usize = 3; // keep ~300 ms before speech starts
const END_SILENCE_FRAMES: usize = 6; // ~600 ms of non-speech ends an utterance
const MIN_SPEECH_FRAMES: usize = 3; // ignore blips shorter than ~300 ms
// Frames judged at a time. More is cheaper, but it's noticed later that an utterance ended.
pub const LIVE_BATCH: usize = 3; // up to ~200 ms later
pub const SAVED_BATCH: usize = 50; // a recording can wait
const SPEECH_START: f32 = 0.5;
const SPEECH_KEEP: f32 = 0.35;

/// When something was said (in seconds), and its audio.
pub type Utterance = (f64, Vec<f32>);

/// Cuts a stream of audio frames into utterances using voice activity detection.
pub struct Segmenter {
    vad: Box<dyn Vad>,
    batch: usize,
    /// Frames not judged yet.
    waiting: Vec<f32>,
    /// Where the audio so far ends.
    end: f64,
    max_frames: usize,
    seg: Vec<f32>,
    pre: Vec<(f64, Vec<f32>)>,
    seg_start: f64,
    speech_frames: usize,
    silence: usize,
}

impl Segmenter {
    /// `max_secs`: force a cut after this long even if nobody pauses. `batch`: how many frames
    /// to judge at a time.
    pub fn new(max_secs: f64, batch: usize) -> Self {
        Self::with_vad(make_vad(), max_secs, batch)
    }

    fn with_vad(vad: Box<dyn Vad>, max_secs: f64, batch: usize) -> Self {
        Self { vad, batch, waiting: vec![], end: 0.0, max_frames: (max_secs / FRAME_SEC) as usize, seg: vec![],
               pre: vec![], seg_start: 0.0, speech_frames: 0, silence: 0 }
    }

    /// Feed one frame of `FRAME` samples starting at `offset` seconds. Returns the utterances
    /// that turn out to have ended.
    pub fn push(&mut self, offset: f64, frame: &[f32]) -> Vec<Utterance> {
        // A jump in time (muted, or a gap between recordings) ends whatever was being said.
        let mut done = vec![];
        if (offset - self.end).abs() > FRAME_SEC / 2.0 {
            done = self.finish();
            self.pre.clear();
        }
        self.end = offset + FRAME_SEC;
        self.waiting.extend_from_slice(frame);
        if self.waiting.len() >= self.batch * FRAME {
            done.extend(self.judge());
        }
        done
    }

    /// Goes through the waiting frames.
    fn judge(&mut self) -> Vec<Utterance> {
        let frames = std::mem::take(&mut self.waiting);
        let start = self.end - frames.len() as f64 / RATE as f64;
        let probs = self.vad.speech_probs(&frames);
        frames.chunks(FRAME).zip(probs).enumerate()
            .filter_map(|(i, (frame, p))| self.add(start + i as f64 * FRAME_SEC, frame, p))
            .collect()
    }

    fn add(&mut self, offset: f64, frame: &[f32], p: f32) -> Option<Utterance> {
        if !self.seg.is_empty() {
            self.seg.extend_from_slice(frame);
            if p > SPEECH_KEEP {
                self.speech_frames += 1;
                self.silence = 0;
            } else {
                self.silence += 1;
            }
            if self.silence >= END_SILENCE_FRAMES || self.seg.len() >= self.max_frames * FRAME {
                return self.cut();
            }
        } else if p > SPEECH_START {
            self.seg_start = self.pre.first().map(|(o, _)| *o).unwrap_or(offset);
            self.seg = self.pre.drain(..).flat_map(|(_, f)| f).collect();
            self.seg.extend_from_slice(frame);
            self.speech_frames = 1;
            self.silence = 0;
        } else {
            self.pre.push((offset, frame.to_vec()));
            if self.pre.len() > PRE_ROLL_FRAMES {
                self.pre.remove(0);
            }
        }
        None
    }

    /// End of the stream: what's left, up to whatever is being said now.
    pub fn finish(&mut self) -> Vec<Utterance> {
        self.judge().into_iter().chain(self.cut()).collect()
    }

    /// Ends the utterance, if it's long enough to be one.
    fn cut(&mut self) -> Option<Utterance> {
        let seg = std::mem::take(&mut self.seg);
        let ok = !seg.is_empty() && self.speech_frames >= MIN_SPEECH_FRAMES;
        self.speech_frames = 0;
        self.silence = 0;
        ok.then_some((self.seg_start, seg))
    }
}

// ---------------------------------------------------------------- transcription

const HALLUCINATIONS: &[&str] = &[
    "thank you.", "thanks for watching!", "thank you for watching.", "you", "bye.",
    "thanks for watching.", "subtitles by the amara.org community", "[blank_audio]",
];

/// About how long a word takes to say.
const WORD_SECS: f64 = 0.4;

/// Which of a model's attention heads follow the audio (whisper.cpp knows this per model).
fn dtw_preset(model: &str) -> Option<DtwModelPreset> {
    use DtwModelPreset::*;
    let size = model.split("-q").next().unwrap_or(model);
    Some(match size {
        "tiny" => Tiny, "tiny.en" => TinyEn, "base" => Base, "base.en" => BaseEn,
        "small" => Small, "small.en" => SmallEn, "medium" => Medium, "medium.en" => MediumEn,
        "large-v1" => LargeV1, "large-v2" => LargeV2, "large-v3" => LargeV3, "large-v3-turbo" => LargeV3Turbo,
        _ => return None,
    })
}

pub struct Transcriber {
    _ctx: WhisperContext,
    state: WhisperState,
    pub device: String,
    pub name: String,
    language: String,
    threads: i32,
}

impl Transcriber {
    pub fn new(model: &Path, name: &str) -> Result<Self> {
        let threads = std::thread::available_parallelism().map(|n| n.get() as i32 - 1).unwrap_or(4).max(1);
        let gpu = gpu();
        let mut params = WhisperContextParameters::default();
        params.use_gpu(gpu.is_some());
        // Word times read off the model's attention (DTW) are much closer than the ones it
        // guesses, which decides who a word at a change of speaker goes to. Flash attention
        // doesn't keep what that needs, so it's one or the other.
        let dtw = dtw_preset(name).filter(|_| crate::speakers::enabled());
        params.flash_attn(gpu.is_some() && dtw.is_none());
        if let Some(model_preset) = dtw {
            params.dtw_parameters(DtwParameters { mode: DtwMode::ModelPreset { model_preset }, ..Default::default() });
        }
        if let Some((id, _)) = &gpu {
            params.gpu_device(*id);
        }
        let ctx = WhisperContext::new_with_params(model, params)
            .map_err(|e| anyhow::anyhow!("loading {name}: {e:?}"))?;
        let state = ctx.create_state().map_err(|e| anyhow::anyhow!("creating whisper state: {e:?}"))?;
        Ok(Self {
            _ctx: ctx,
            state,
            device: gpu.map(|(_, name)| name).unwrap_or_else(|| "CPU".into()),
            name: name.into(),
            language: crate::store::env("LANGUAGE").unwrap_or_else(|| "en".into()),
            threads,
        })
    }

    /// The text of `audio` in pieces with their times within it: words if we're telling
    /// speakers apart (to split the text where they change), else roughly sentences.
    pub fn transcribe_pieces(&mut self, audio: &[f32], prompt: &str) -> Result<Vec<Piece>> {
        let words = crate::speakers::enabled();
        // whisper.cpp ignores clips under a second, so pad short ones with silence.
        let min = RATE as usize * 11 / 10;
        let padded;
        let len = audio.len() as f64 / RATE as f64;
        let audio = if audio.len() < min {
            padded = [audio, &vec![0.0; min - audio.len()]].concat();
            &padded[..]
        } else {
            audio
        };
        let mut p = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        p.set_n_threads(self.threads);
        p.set_language(if self.language.is_empty() { None } else { Some(&self.language) });
        p.set_no_context(true);
        p.set_suppress_blank(true);
        p.set_print_special(false);
        p.set_print_progress(false);
        p.set_print_realtime(false);
        p.set_print_timestamps(false);
        if !prompt.is_empty() {
            p.set_initial_prompt(prompt);
        }
        if words {
            p.set_token_timestamps(true);
            p.set_max_len(1);
            p.set_split_on_word(true);
            // Otherwise it may go back for the last instant of the audio, and timing words in
            // under 0.16 s of it aborts the whole process.
            p.set_single_segment(true);
        }
        self.state.full(p, audio).map_err(|e| anyhow::anyhow!("whisper: {e:?}"))?;
        let mut pieces = vec![];
        for seg in self.state.as_iter() {
            if seg.no_speech_probability() > 0.8 {
                continue;
            }
            if let Ok(t) = seg.to_str_lossy() {
                let text = t.trim().to_string();
                if !text.is_empty() {
                    let mut start = (seg.start_timestamp() as f64 / 100.0).clamp(0.0, len);
                    let mut end = (seg.end_timestamp() as f64 / 100.0).clamp(start, len);
                    if words {
                        // When each token was said (-1: not known); the first starts the word.
                        let said = (0..seg.n_tokens()).filter_map(|i| seg.get_token(i))
                            .map(|t| t.token_data().t_dtw).find(|t| *t >= 0);
                        if let Some(t) = said {
                            start = (t as f64 / 100.0).clamp(0.0, len);
                            end = (start + WORD_SECS).min(len);
                        }
                    }
                    pieces.push(Piece { start, end, text });
                }
            }
        }
        if words {
            // A word lasts until the next one starts, if that's soon.
            for i in 1..pieces.len() {
                pieces[i - 1].end = pieces[i - 1].end.min(pieces[i].start).max(pieces[i - 1].start);
            }
        }
        if HALLUCINATIONS.contains(&join(&pieces).to_lowercase().as_str()) {
            return Ok(vec![]);
        }
        Ok(pieces)
    }
}

/// Part of a transcribed utterance: its text and when it was said, in seconds from the
/// start of the utterance.
#[derive(Debug, Clone)]
pub struct Piece {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

pub fn join(pieces: &[Piece]) -> String {
    pieces.iter().map(|p| p.text.as_str()).collect::<Vec<_>>().join(" ").trim().to_string()
}

/// The GPU Whisper will run on (device index and a display name), if this build supports
/// one and it's present. Prefers a discrete GPU over an integrated one (whose "memory" is
/// shared system RAM, so it can't be compared), then the most memory.
/// `STENO_GPU=<index>` overrides it.
///
/// Looked up once, and before anything else touches ggml: its Vulkan start-up isn't safe to
/// run on two threads, and a meeting starts voice detection and Whisper at the same time.
fn gpu() -> Option<(i32, String)> {
    static GPU: std::sync::OnceLock<Option<(i32, String)>> = std::sync::OnceLock::new();
    GPU.get_or_init(pick_gpu).clone()
}

fn pick_gpu() -> Option<(i32, String)> {
    if crate::store::env("CPU").is_some() {
        return None;
    }
    #[cfg(feature = "vulkan")]
    {
        let devices = whisper_rs::vulkan::list_devices();
        for d in &devices {
            log::info!("Vulkan device {}: {} ({} MB)", d.id, d.name, d.vram.total / (1 << 20));
        }
        let wanted: Option<i32> = crate::store::env("GPU").and_then(|s| s.parse().ok());
        let d = match wanted {
            Some(id) => devices.iter().find(|d| d.id == id),
            None => devices.iter().filter(|d| !d.name.contains("llvmpipe"))
                .max_by_key(|d| (!is_integrated(&d.name), d.vram.total)),
        }?;
        return Some((d.id, format!("GPU ({}, Vulkan)", d.name)));
    }
    #[cfg(all(feature = "cuda", not(feature = "vulkan")))]
    {
        let id = crate::store::env("GPU").and_then(|s| s.parse().ok()).unwrap_or(0);
        return Some((id, "GPU (CUDA)".into()));
    }
    #[allow(unreachable_code)]
    None
}

#[cfg(feature = "vulkan")]
fn is_integrated(name: &str) -> bool {
    let n = name.to_lowercase();
    let discrete = ["nvidia", "geforce", "quadro", "radeon rx", "radeon pro", "arc a", "arc b"];
    let integrated = ["intel", "iris", "uhd", "radeon graphics", "radeon(tm) graphics", "vega", "adreno", "apple"];
    !discrete.iter().any(|d| n.contains(d)) && integrated.iter().any(|i| n.contains(i))
}

/// Whisper prompt biasing recognition towards names and terms likely to come up.
pub fn vocabulary_prompt(per_meeting: &str) -> String {
    let mut terms: Vec<String> = vec![];
    let env = crate::store::env("VOCAB").unwrap_or_default();
    for src in [per_meeting.to_string(), env, store::vocabulary_file_terms()] {
        for t in src.split([',', '\n']).map(str::trim).filter(|t| !t.is_empty()) {
            if !terms.iter().any(|x| x == t) {
                terms.push(t.to_string());
            }
        }
    }
    let vocab: String = terms.join(", ").chars().take(600).collect();
    if vocab.is_empty() { String::new() } else { format!("Names and terms: {vocab}.") }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Loud is speech.
    struct Loud;

    impl Vad for Loud {
        fn speech_probs(&mut self, frames: &[f32]) -> Vec<f32> {
            frames.chunks(FRAME).map(|f| f[0]).collect()
        }
    }

    #[test]
    fn judging_several_frames_at_a_time_cuts_the_same_utterances() {
        // (frames, loudness, seconds missing before them)
        let parts = [(5, 0.0, 0.0), (20, 1.0, 0.0), (9, 0.0, 0.0), (2, 1.0, 0.0), (11, 0.0, 0.0),
                     (70, 1.0, 0.0), (4, 1.0, 30.0), (7, 0.0, 0.0), (8, 1.0, 0.0)];
        let cut = |batch: usize| {
            let mut seg = Segmenter::with_vad(Box::new(Loud), 5.0, batch);
            let (mut at, mut out) = (0.0, vec![]);
            for (frames, loud, gap) in parts {
                at += gap;
                for _ in 0..frames {
                    out.extend(seg.push(at, &[loud; FRAME]));
                    at += FRAME_SEC;
                }
            }
            out.extend(seg.finish());
            out.iter().map(|(o, a)| ((o * 1000.0).round() as usize, a.len() / FRAME)).collect::<Vec<_>>()
        };
        let one = cut(1);
        assert_eq!(one.len(), 5, "{one:?}");
        assert_eq!(cut(LIVE_BATCH), one);
        assert_eq!(cut(SAVED_BATCH), one);
    }
}
