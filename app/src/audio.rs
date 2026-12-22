//! Platform audio: capturing the mic and speaker output as 16 kHz mono, and
//! spotting other apps using the mic (which means we're on a call).
//!
//! Linux uses PipeWire/PulseAudio through `parec` (or `pw-record`); Windows uses
//! WASAPI through cpal, with loopback capture for the speaker output.

use anyhow::Result;

pub const RATE: u32 = 16_000;

/// A 16-bit sample as a float in -1..1.
pub fn sample(s: i16) -> f32 {
    s as f32 / 32768.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Mic,
    Monitor,
}

pub trait Capture: Send {
    /// Fill `out` with the next samples. Returns false when the stream has ended.
    fn read(&mut self, out: &mut [f32]) -> Result<bool>;
}

pub fn open_capture(kind: Kind) -> Result<Box<dyn Capture>> {
    #[cfg(windows)]
    {
        Ok(Box::new(windows_audio::WasapiCapture::open(kind)?))
    }
    #[cfg(not(windows))]
    {
        Ok(Box::new(linux::PipeWireCapture::open(kind)?))
    }
}

/// Other apps currently recording from the mic, or None if we can't tell.
pub fn mic_users() -> Option<Vec<String>> {
    #[cfg(windows)]
    {
        windows_audio::mic_users()
    }
    #[cfg(not(windows))]
    {
        linux::mic_users()
    }
}

/// The mic being recorded, as the system names it, or None if we can't tell.
pub fn mic_name() -> Option<String> {
    #[cfg(windows)]
    {
        windows_audio::mic_name()
    }
    #[cfg(not(windows))]
    {
        linux::mic_name()
    }
}

// ---------------------------------------------------------------- Linux

#[cfg(not(windows))]
mod linux {
    use super::*;
    use std::io::Read;
    use std::process::{Child, ChildStdout, Command, Stdio};

    /// Our own capture processes, which hold the mic but aren't a call.
    const OWN_CAPTURE: &[&str] = &["parec", "pacat", "pw-record", "pw-cat", "pw-loopback", "steno"];

    fn which(cmd: &str) -> bool {
        std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).any(|d| d.join(cmd).is_file()))
            .unwrap_or(false)
    }

    fn command(kind: Kind) -> Result<Command> {
        let mic = crate::store::env("MIC");
        let monitor = crate::store::env("MONITOR");
        if which("parec") {
            let device = match kind {
                Kind::Mic => mic.unwrap_or_else(|| "@DEFAULT_SOURCE@".into()),
                Kind::Monitor => monitor.unwrap_or_else(|| "@DEFAULT_MONITOR@".into()),
            };
            let mut c = Command::new("parec");
            c.args([format!("--device={device}"), "--format=s16le".into(), format!("--rate={RATE}"),
                    "--channels=1".into(), "--raw".into(), "--latency-msec=100".into()]);
            return Ok(c);
        }
        if which("pw-record") {
            let mut c = Command::new("pw-record");
            c.args(["--rate", &RATE.to_string(), "--channels", "1", "--format", "s16"]);
            match kind {
                Kind::Mic => {
                    if let Some(m) = mic {
                        c.args(["--target", &m]);
                    }
                }
                Kind::Monitor => {
                    if let Some(m) = monitor {
                        c.args(["--target", &m]);
                    }
                    c.args(["-P", "{ stream.capture.sink=true }"]);
                }
            }
            c.arg("-");
            return Ok(c);
        }
        anyhow::bail!("Neither parec nor pw-record was found. Install pipewire-pulse (provides parec) or pipewire.")
    }

    pub struct PipeWireCapture {
        child: Child,
        stdout: ChildStdout,
        buf: Vec<u8>,
    }

    impl PipeWireCapture {
        pub fn open(kind: Kind) -> Result<Self> {
            let mut child = command(kind)?.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
            let stdout = child.stdout.take().expect("piped stdout");
            Ok(Self { child, stdout, buf: vec![] })
        }
    }

    impl Capture for PipeWireCapture {
        fn read(&mut self, out: &mut [f32]) -> Result<bool> {
            self.buf.resize(out.len() * 2, 0);
            if self.stdout.read_exact(&mut self.buf).is_err() {
                if let Ok(Some(status)) = self.child.try_wait() {
                    if !status.success() {
                        let mut err = String::new();
                        if let Some(mut e) = self.child.stderr.take() {
                            let _ = e.read_to_string(&mut err);
                        }
                        anyhow::bail!("capture exited: {}", if err.trim().is_empty() { status.to_string() } else { err.trim().to_string() });
                    }
                }
                return Ok(false);
            }
            for (o, b) in out.iter_mut().zip(self.buf.chunks_exact(2)) {
                *o = sample(i16::from_le_bytes([b[0], b[1]]));
            }
            Ok(true)
        }
    }

    impl Drop for PipeWireCapture {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    fn pactl(args: &[&str]) -> Option<String> {
        let out = Command::new("pactl").args(args).output().ok()?;
        Some(String::from_utf8_lossy(&out.stdout).trim_end().to_string())
    }

    pub fn mic_name() -> Option<String> {
        let source = crate::store::env("MIC").or_else(|| pactl(&["get-default-source"]))?;
        let list: serde_json::Value = serde_json::from_str(&pactl(&["-f", "json", "list", "sources"])?).ok()?;
        let found = list.as_array()?.iter().find(|s| s["name"] == source.as_str())?;
        Some(found["description"].as_str().unwrap_or(&source).to_string())
    }

    pub fn mic_users() -> Option<Vec<String>> {
        let text = pactl(&["list", "source-outputs"])?;
        let prop = regex::Regex::new(r#"(?m)^\s*([\w.]+) = "(.*)"$"#).unwrap();
        let monitor = regex::Regex::new(r"(?m)^\s*Source: .*\.monitor$").unwrap();
        let mut apps = vec![];
        for block in text.split("Source Output #").skip(1) {
            let mut binary = String::new();
            let mut name = String::new();
            for c in prop.captures_iter(block) {
                match &c[1] {
                    "application.process.binary" => binary = c[2].to_string(),
                    "application.name" => name = c[2].to_string(),
                    _ => {}
                }
            }
            if OWN_CAPTURE.contains(&binary.as_str()) || OWN_CAPTURE.contains(&name.as_str()) {
                continue;
            }
            // The monitor of a sink isn't a mic; e.g. screen recorders.
            if monitor.is_match(block) {
                continue;
            }
            apps.push(if !name.is_empty() { name } else if !binary.is_empty() { binary } else { "unknown app".into() });
        }
        Some(apps)
    }
}

// ---------------------------------------------------------------- Windows

#[cfg(windows)]
mod windows_audio {
    use super::*;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use crossbeam_channel::{Receiver, RecvTimeoutError, bounded};
    use std::time::Duration;

    /// Mixes to mono and resamples to 16 kHz (box filter + linear interpolation;
    /// plenty for speech recognition).
    struct Resampler {
        step: f64,
        pos: f64,
        prev: f32,
        avg: usize,
        hist: Vec<f32>,
    }

    impl Resampler {
        fn new(rate: u32) -> Self {
            let step = rate as f64 / RATE as f64;
            Self { step, pos: 0.0, prev: 0.0, avg: step.round().max(1.0) as usize, hist: vec![] }
        }

        fn push(&mut self, mono: &[f32], out: &mut Vec<f32>) {
            for &s in mono {
                self.hist.push(s);
                if self.hist.len() > self.avg {
                    self.hist.remove(0);
                }
                let cur = self.hist.iter().sum::<f32>() / self.hist.len() as f32;
                while self.pos < 1.0 {
                    out.push(self.prev + (cur - self.prev) * self.pos as f32);
                    self.pos += self.step;
                }
                self.pos -= 1.0;
                self.prev = cur;
            }
        }
    }

    pub struct WasapiCapture {
        _stream: cpal::Stream,
        rx: Receiver<Vec<f32>>,
        pending: Vec<f32>,
    }

    // cpal::Stream isn't Send on every platform; on WASAPI it is safe to move
    // between threads once built, and we only touch it to keep it alive.
    unsafe impl Send for WasapiCapture {}

    fn find(devices: impl Iterator<Item = cpal::Device>, name: &str) -> Option<cpal::Device> {
        devices.into_iter().find(|d| d.description().map(|n| n.name() == name).unwrap_or(false))
    }

    impl WasapiCapture {
        pub fn open(kind: Kind) -> Result<Self> {
            let host = cpal::default_host();
            let device = match kind {
                Kind::Mic => match crate::store::env("MIC") {
                    Some(n) => find(host.input_devices()?, &n),
                    None => host.default_input_device(),
                },
                // Building an input stream on an output device gives WASAPI loopback.
                Kind::Monitor => match crate::store::env("MONITOR") {
                    Some(n) => find(host.output_devices()?, &n),
                    None => host.default_output_device(),
                },
            }
            .ok_or_else(|| anyhow::anyhow!("no {kind:?} device found"))?;
            let supported = match kind {
                Kind::Mic => device.default_input_config()?,
                Kind::Monitor => device.default_output_config()?,
            };
            let channels = supported.channels() as usize;
            let mut resampler = Resampler::new(supported.sample_rate());
            let format = supported.sample_format();
            let config: cpal::StreamConfig = supported.into();
            let (tx, rx) = bounded::<Vec<f32>>(256);
            let err = |e| log::warn!("audio stream error: {e}");
            let mut deliver = move |mono: Vec<f32>| {
                let mut out = Vec::with_capacity(mono.len() / 2);
                resampler.push(&mono, &mut out);
                let _ = tx.try_send(out);
            };
            let stream = match format {
                cpal::SampleFormat::F32 => device.build_input_stream(
                    config,
                    move |data: &[f32], _: &_| deliver(data.chunks(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect()),
                    err,
                    None,
                )?,
                cpal::SampleFormat::I16 => device.build_input_stream(
                    config,
                    move |data: &[i16], _: &_| {
                        deliver(data.chunks(channels).map(|f| f.iter().map(|&s| s as f32 / 32768.0).sum::<f32>() / channels as f32).collect())
                    },
                    err,
                    None,
                )?,
                other => anyhow::bail!("unsupported sample format {other:?}"),
            };
            stream.play()?;
            Ok(Self { _stream: stream, rx, pending: vec![] })
        }
    }

    impl Capture for WasapiCapture {
        fn read(&mut self, out: &mut [f32]) -> Result<bool> {
            while self.pending.len() < out.len() {
                match self.rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(chunk) => self.pending.extend(chunk),
                    // Loopback delivers nothing while nothing is playing: that's silence.
                    Err(RecvTimeoutError::Timeout) => self.pending.resize(self.pending.len() + RATE as usize / 5, 0.0),
                    Err(RecvTimeoutError::Disconnected) => return Ok(false),
                }
            }
            out.copy_from_slice(&self.pending[..out.len()]);
            self.pending.drain(..out.len());
            Ok(true)
        }
    }

    pub fn mic_name() -> Option<String> {
        crate::store::env("MIC").or_else(|| {
            let device = cpal::default_host().default_input_device()?;
            device.description().ok().map(|d| d.name().to_string())
        })
    }

    /// Apps Windows reports as using the mic right now (what drives its mic tray icon).
    pub fn mic_users() -> Option<Vec<String>> {
        use winreg::RegKey;
        use winreg::enums::HKEY_CURRENT_USER;
        let base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone";
        let own = std::env::current_exe().ok()?.file_name()?.to_string_lossy().to_lowercase();
        let hkcu = RegKey::predef(HKEY_CURRENT_USER);
        let mut apps = vec![];
        for (path, nonpackaged) in [(base.to_string(), false), (format!(r"{base}\NonPackaged"), true)] {
            let Ok(key) = hkcu.open_subkey(&path) else { continue };
            for sub in key.enum_keys().filter_map(|k| k.ok()) {
                if sub == "NonPackaged" {
                    continue;
                }
                let Ok(k) = key.open_subkey(&sub) else { continue };
                let start: u64 = k.get_value("LastUsedTimeStart").unwrap_or(0);
                let stop: u64 = k.get_value("LastUsedTimeStop").unwrap_or(1);
                if start == 0 || stop != 0 {
                    continue;
                }
                let name = if nonpackaged {
                    sub.rsplit('#').next().unwrap_or(&sub).to_string()
                } else {
                    sub.split('_').next().unwrap_or(&sub).to_string()
                };
                if name.to_lowercase() != own {
                    apps.push(name);
                }
            }
        }
        Some(apps)
    }
}
