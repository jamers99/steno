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

/// Starts recording a device (its id), or with None the default one, which `STENO_MIC` and
/// `STENO_MONITOR` can set.
pub fn open_capture(kind: Kind, device: Option<&str>) -> Result<Box<dyn Capture>> {
    #[cfg(windows)]
    {
        Ok(Box::new(windows_audio::WasapiCapture::open(kind, device)?))
    }
    #[cfg(not(windows))]
    {
        Ok(Box::new(linux::PipeWireCapture::open(kind, device)?))
    }
}

/// A mic or a speaker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    pub id: String,
    /// What people call it.
    pub name: String,
}

/// An app that's using the mic, so likely a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct App {
    pub name: String,
    /// The mic and the speaker it uses, if we can tell and may follow it there.
    pub mic: Option<Device>,
    pub speaker: Option<Device>,
}

/// The computer's audio at this moment.
#[derive(Debug, Clone, Default)]
pub struct Devices {
    /// Other apps using a mic, or None if we can't tell.
    pub apps: Option<Vec<App>>,
    pub mics: Vec<Device>,
    pub speakers: Vec<Device>,
    pub default_mic: Option<Device>,
    pub default_speaker: Option<Device>,
}

impl Devices {
    pub fn all(&self, kind: Kind) -> &[Device] {
        if kind == Kind::Mic { &self.mics } else { &self.speakers }
    }

    pub fn default(&self, kind: Kind) -> Option<&Device> {
        if kind == Kind::Mic { self.default_mic.as_ref() } else { self.default_speaker.as_ref() }
    }
}

pub fn devices() -> Devices {
    #[cfg(windows)]
    {
        windows_audio::devices()
    }
    #[cfg(not(windows))]
    {
        linux::devices()
    }
}

// ---------------------------------------------------------------- Linux

#[cfg(not(windows))]
mod linux {
    use super::*;
    use std::io::Read;
    use std::process::{Child, ChildStdout, Command, Stdio};

    use serde_json::Value;

    /// Our own capture processes, which hold the mic but aren't a call.
    const OWN_CAPTURE: &[&str] = &["parec", "pacat", "pw-record", "pw-cat", "pw-loopback", "steno"];

    fn which(cmd: &str) -> bool {
        std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).any(|d| d.join(cmd).is_file()))
            .unwrap_or(false)
    }

    fn command(kind: Kind, device: Option<&str>) -> Result<Command> {
        let chosen = |var: &str| device.map(String::from).or_else(|| crate::store::env(var));
        let mic = chosen("MIC");
        if which("parec") {
            let device = match kind {
                Kind::Mic => mic.unwrap_or_else(|| "@DEFAULT_SOURCE@".into()),
                Kind::Monitor => device.map(|d| format!("{d}.monitor")).or_else(|| crate::store::env("MONITOR"))
                    .unwrap_or_else(|| "@DEFAULT_MONITOR@".into()),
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
                    if let Some(m) = chosen("MONITOR") {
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
        pub fn open(kind: Kind, device: Option<&str>) -> Result<Self> {
            let mut child = command(kind, device)?.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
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
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim_end().to_string())
    }

    fn list(what: &str) -> Option<Vec<Value>> {
        serde_json::from_str(&pactl(&["-f", "json", "list", what])?).ok()
    }

    pub fn devices() -> Devices {
        let (sources, sinks) = (list("sources").unwrap_or_default(), list("sinks").unwrap_or_default());
        let (mic, monitor) = (crate::store::env("MIC"), crate::store::env("MONITOR"));
        let mut d = Devices {
            apps: list("source-outputs").map(|o| apps(&o, &list("sink-inputs").unwrap_or_default(), &sources, &sinks)),
            mics: sources.iter().filter(|s| !is_monitor(s)).map(device).collect(),
            speakers: sinks.iter().map(device).collect(),
            default_mic: None,
            default_speaker: None,
        };
        // A device set by hand is the one to use, whatever the call uses.
        for app in d.apps.iter_mut().flatten() {
            app.mic = app.mic.take().filter(|_| mic.is_none());
            app.speaker = app.speaker.take().filter(|_| monitor.is_none());
        }
        let find = |id: String, all: &[Value]| all.iter().find(|x| x["name"] == id.as_str()).map(device);
        d.default_mic = mic.or_else(|| pactl(&["get-default-source"])).and_then(|id| find(id, &sources));
        d.default_speaker = monitor.map(|m| m.trim_end_matches(".monitor").to_string())
            .or_else(|| pactl(&["get-default-sink"])).and_then(|id| find(id, &sinks));
        d
    }

    fn device(d: &Value) -> Device {
        let id = d["name"].as_str().unwrap_or_default();
        Device { id: id.into(), name: d["description"].as_str().unwrap_or(id).into() }
    }

    /// Whether a source is what a speaker plays rather than a mic.
    fn is_monitor(source: &Value) -> bool {
        source["name"].as_str().is_some_and(|n| n.ends_with(".monitor"))
    }

    /// The apps recording from a mic, given what `pactl` lists.
    fn apps(outputs: &[Value], inputs: &[Value], sources: &[Value], sinks: &[Value]) -> Vec<App> {
        let prop = |stream: &Value, key: &str| stream["properties"][key].as_str().unwrap_or_default().to_string();
        let find = |all: &[Value], index: &Value| all.iter().find(|d| !index.is_null() && d["index"] == *index).cloned();
        let mut apps: Vec<App> = vec![];
        for o in outputs {
            let (name, binary) = (prop(o, "application.name"), prop(o, "application.process.binary"));
            if OWN_CAPTURE.contains(&binary.as_str()) || OWN_CAPTURE.contains(&name.as_str()) {
                continue;
            }
            let source = find(sources, &o["source"]);
            // What a speaker plays isn't a mic; e.g. screen recorders.
            if source.as_ref().is_some_and(is_monitor) {
                continue;
            }
            // Where the same app is playing. If that's several places, one that isn't paused.
            let playing = |key: &str| {
                let id = prop(o, key);
                inputs.iter().filter(|i| !id.is_empty() && prop(i, key) == id).min_by_key(|i| i["corked"] == true)
            };
            let sink = playing("application.process.id").or_else(|| playing("application.process.binary"))
                .and_then(|i| find(sinks, &i["sink"]));
            let app = App {
                name: [name, binary].into_iter().find(|n| !n.is_empty()).unwrap_or_else(|| "unknown app".into()),
                mic: source.as_ref().map(device),
                speaker: sink.as_ref().map(device),
            };
            if !apps.contains(&app) {
                apps.push(app);
            }
        }
        apps
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use serde_json::json;

        #[test]
        fn finds_the_devices_a_call_uses() {
            let device = |index: u32, name: &str| json!({ "index": index, "name": name, "description": name.to_uppercase() });
            let sources = [device(1, "laptop-mic"), device(2, "owl-mic"), device(3, "laptop.monitor")];
            let sinks = [device(3, "laptop"), device(4, "owl")];
            let stream = |on: &str, index: u32, app: &str, pid: &str, corked: bool| json!({
                on: index, "corked": corked,
                "properties": { "application.name": app, "application.process.binary": app, "application.process.id": pid },
            });
            let outputs = [stream("source", 1, "parec", "9", false), stream("source", 3, "recorder", "8", false),
                           stream("source", 2, "teams", "7", false), stream("source", 1, "dictation", "6", false)];
            let inputs = [stream("sink", 3, "music", "5", false), stream("sink", 3, "teams", "7", true),
                          stream("sink", 4, "teams", "7", false)];
            let got = apps(&outputs, &inputs, &sources, &sinks);
            let d = |id: &str| Some(Device { id: id.into(), name: id.to_uppercase() });
            assert_eq!(got, [App { name: "teams".into(), mic: d("owl-mic"), speaker: d("owl") },
                             App { name: "dictation".into(), mic: d("laptop-mic"), speaker: None }]);
        }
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
        pub fn open(kind: Kind, device: Option<&str>) -> Result<Self> {
            let chosen = |var: &str| device.map(String::from).or_else(|| crate::store::env(var));
            let host = cpal::default_host();
            let device = match kind {
                Kind::Mic => match chosen("MIC") {
                    Some(n) => find(host.input_devices()?, &n),
                    None => host.default_input_device(),
                },
                // Building an input stream on an output device gives WASAPI loopback.
                Kind::Monitor => match chosen("MONITOR") {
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

    /// Windows doesn't say which devices an app uses, so there it's always the default ones.
    pub fn devices() -> Devices {
        let apps = mic_users()
            .map(|names| names.into_iter().map(|name| App { name, mic: None, speaker: None }).collect());
        Devices { apps, default_mic: mic_name().map(|n| Device { id: n.clone(), name: n }), ..Default::default() }
    }

    fn mic_name() -> Option<String> {
        crate::store::env("MIC").or_else(|| {
            let device = cpal::default_host().default_input_device()?;
            device.description().ok().map(|d| d.name().to_string())
        })
    }

    /// Apps Windows reports as using the mic right now (what drives its mic tray icon).
    fn mic_users() -> Option<Vec<String>> {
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
