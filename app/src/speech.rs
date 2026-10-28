//! Speech models: downloading them, voice activity detection, and Whisper transcription.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
                 WhisperVadContext, WhisperVadContextParams};

use crate::audio::RATE;
use crate::store;

const HF: &str = "https://huggingface.co";
pub const VAD_MODEL: &str = "ggml-silero-v5.1.2.bin";

/// Whether this build can run Whisper on a GPU.
pub const GPU_BUILD: bool = cfg!(any(feature = "vulkan", feature = "cuda"));

/// Default model: large-v3-turbo on a GPU build, small.en on CPU. `LIVE_MEETING_MODEL`
/// overrides it with a whisper.cpp model name (e.g. `base.en`, `medium.en-q5_0`).
pub fn whisper_model_name() -> String {
    std::env::var("LIVE_MEETING_MODEL")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| if GPU_BUILD { "large-v3-turbo-q5_0".into() } else { "small.en-q5_1".into() })
}

fn model_url(file: &str) -> String {
    if file == VAD_MODEL {
        format!("{HF}/ggml-org/whisper-vad/resolve/main/{file}")
    } else {
        format!("{HF}/ggerganov/whisper.cpp/resolve/main/{file}")
    }
}

/// Path to a model file, downloading it first if needed. `progress(done, total)` is
/// called as it downloads.
pub fn ensure_model(file: &str, progress: &dyn Fn(u64, Option<u64>)) -> Result<PathBuf> {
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
    /// Probability that this frame contains speech.
    fn speech_prob(&mut self, frame: &[f32]) -> f32;
}

/// Silero (via whisper.cpp) over a sliding one-second window, so each frame is
/// judged with some context.
pub struct SileroVad {
    ctx: WhisperVadContext,
    window: Vec<f32>,
}

impl SileroVad {
    pub fn new(model: &Path) -> Result<Self> {
        let mut params = WhisperVadContextParams::new();
        params.set_n_threads(1);
        params.set_use_gpu(false);
        let ctx = WhisperVadContext::new(&model.to_string_lossy(), params)
            .map_err(|e| anyhow::anyhow!("loading VAD model: {e:?}"))?;
        Ok(Self { ctx, window: vec![] })
    }
}

impl Vad for SileroVad {
    fn speech_prob(&mut self, frame: &[f32]) -> f32 {
        self.window.extend_from_slice(frame);
        let keep = RATE as usize;
        if self.window.len() > keep {
            self.window.drain(..self.window.len() - keep);
        }
        if self.ctx.detect_speech(&self.window).is_err() {
            return 0.0;
        }
        let probs = self.ctx.probabilities();
        let n = (frame.len() / 512).max(1).min(probs.len());
        probs[probs.len() - n..].iter().copied().fold(0.0, f32::max)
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
    fn speech_prob(&mut self, frame: &[f32]) -> f32 {
        let rms = (frame.iter().map(|x| x * x).sum::<f32>() / frame.len() as f32).sqrt() + 1e-9;
        let floor = *self.floor.get_or_insert(rms);
        let speech = rms > (floor * 3.0).max(0.006);
        if !speech && rms < floor * 4.0 {
            self.floor = Some(0.95 * floor + 0.05 * rms);
        }
        if speech { 1.0 } else { 0.0 }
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

// ---------------------------------------------------------------- transcription

const HALLUCINATIONS: &[&str] = &[
    "thank you.", "thanks for watching!", "thank you for watching.", "you", "bye.",
    "thanks for watching.", "subtitles by the amara.org community", "[blank_audio]",
];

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
        let gpu = pick_gpu();
        let mut params = WhisperContextParameters::default();
        params.use_gpu(gpu.is_some());
        params.flash_attn(gpu.is_some());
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
            language: std::env::var("LIVE_MEETING_LANGUAGE").unwrap_or_else(|_| "en".into()),
            threads,
        })
    }

    pub fn transcribe(&mut self, audio: &[f32], prompt: &str) -> Result<String> {
        // whisper.cpp ignores clips under a second, so pad short ones with silence.
        let min = RATE as usize * 11 / 10;
        let padded;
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
        self.state.full(p, audio).map_err(|e| anyhow::anyhow!("whisper: {e:?}"))?;
        let mut parts = vec![];
        for seg in self.state.as_iter() {
            if seg.no_speech_probability() > 0.8 {
                continue;
            }
            if let Ok(t) = seg.to_str_lossy() {
                let t = t.trim().to_string();
                if !t.is_empty() {
                    parts.push(t);
                }
            }
        }
        let text = parts.join(" ").trim().to_string();
        if HALLUCINATIONS.contains(&text.to_lowercase().as_str()) {
            return Ok(String::new());
        }
        Ok(text)
    }
}

/// The GPU Whisper will run on (device index and a display name), if this build supports
/// one and it's present. Prefers a discrete GPU over an integrated one (whose "memory" is
/// shared system RAM, so it can't be compared), then the most memory.
/// `LIVE_MEETING_GPU=<index>` overrides it.
fn pick_gpu() -> Option<(i32, String)> {
    if std::env::var("LIVE_MEETING_CPU").is_ok() {
        return None;
    }
    #[cfg(feature = "vulkan")]
    {
        let devices = whisper_rs::vulkan::list_devices();
        for d in &devices {
            log::info!("Vulkan device {}: {} ({} MB)", d.id, d.name, d.vram.total / (1 << 20));
        }
        let wanted: Option<i32> = std::env::var("LIVE_MEETING_GPU").ok().and_then(|s| s.parse().ok());
        let d = match wanted {
            Some(id) => devices.iter().find(|d| d.id == id),
            None => devices.iter().filter(|d| !d.name.contains("llvmpipe"))
                .max_by_key(|d| (!is_integrated(&d.name), d.vram.total)),
        }?;
        return Some((d.id, format!("GPU ({}, Vulkan)", d.name)));
    }
    #[cfg(all(feature = "cuda", not(feature = "vulkan")))]
    {
        let id = std::env::var("LIVE_MEETING_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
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
    let env = std::env::var("LIVE_MEETING_VOCAB").unwrap_or_default();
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
