# Steno Live

Live meeting transcription for Claude, on your own computer. It listens to a meeting in a room or on a call, transcribes it locally, and tells the voices apart. You can ask Claude about what was just said while the meeting is still going.

- **Local.** Whisper does the transcription and sherpa-onnx tells the voices apart, both on your computer. Claude only sees the transcript text.
- **Saved as you go.** Audio and transcript go to disk the moment they're heard. If the battery dies or the computer restarts mid-meeting, Steno picks up from the saved audio when it starts again.
- **Who said what.** Speakers are labelled S1, S2… Name one once ("S2 is Beth") and it can recognize them in later meetings.
- **Better transcript afterwards.** When a meeting stops, the saved audio is transcribed again with the whole meeting as context.

## Parts

- [`app/`](app): the service and CLI (Rust). Claude connects to it over MCP at `http://127.0.0.1:47821/mcp`.
- [`ui/omarchy/`](ui/omarchy): the Omarchy bar widget. The dot is red while recording and amber while muted. Click it for the live transcript and the controls.
- [`plugin/`](plugin): an optional Claude Code plugin that attaches new transcript lines to each message you send during a meeting.

## Install (Linux)

You need Rust, cmake (`mise install` sets up both) and PipeWire.

```bash
mise run build-gpu        # or: cd app && cargo build --release   (CPU only)
app/target/release/steno install
```

`steno install` does four things:

- links `~/.local/bin/steno` to the build;
- starts the `steno.service` systemd user service;
- puts the widget on the Omarchy bar;
- registers the MCP server with Claude Code.

`steno uninstall` undoes all of that and keeps your meetings.

The GPU build (Vulkan: NVIDIA, AMD or Intel) is much faster and more accurate. Building it needs `glslc` (on Arch, the `shaderc` package). The speech model downloads the first time a meeting starts: about 570 MB for the GPU build, 190 MB for the CPU build.

To get the plugin:

```bash
claude plugin marketplace add jamers99/steno
claude plugin install steno@jamers99
```

## Using it

- **Claude Code:** run `/steno:start` (or `/steno:start room STP board`), then just ask questions. `/steno:stop` ends the meeting and offers a recap.
- **Bar:** click the dot for the transcript, start/stop, mute, markers and speaker names. Middle-click mutes.
- **CLI:** `steno help` lists every command. For example:

```bash
steno start [title] [mode=room|call|auto]
steno stop
steno toggle-mute
steno mark action                   # or decision, important
steno name speaker=S2 name=Beth [--remember]
```

**Modes.** By default, Steno listens to the mic and the computer's audio:

- While a call app is using the mic, your voice is labelled **Me** and the other side **Remote**.
- Otherwise, voices on the mic are labelled **S1**, **S2**…

**Markers.** `steno mark` (or the bar buttons) adds a timestamped ★ line to the transcript. Claude covers each one in the recap.

**Tell people you're transcribing.** Some places, including Pennsylvania, require everyone's consent.

## Files

Everything is under `~/.local/share/steno/` (or `STENO_HOME`):

```
meetings/<id>/transcript.jsonl         live transcript, saved line by line
meetings/<id>/transcript.final.jsonl   improved transcript, made after the meeting
meetings/<id>/audio/                   audio, deleted after 30 days
voices/  series/  models/
```

## Settings

To change a setting, run `systemctl --user edit steno` and add `Environment=NAME=value` lines under a `[Service]` section.

| Variable | Default | What it does |
|---|---|---|
| `STENO_MODEL` | `large-v3-turbo-q5_0` (GPU), `small.en-q5_1` (CPU) | Any whisper.cpp model name |
| `STENO_LANGUAGE` | `en` | Spoken language. Leave it empty to auto-detect |
| `STENO_VOCAB` | | Comma-separated names and terms, to help with spelling |
| `STENO_MIC`, `STENO_MONITOR` | system defaults | Which mic and output to record |
| `STENO_SPEAKER_THRESHOLD` | `0.45` | Raise it if different people share a label. Lower it if one person gets several |
| `STENO_KEEP_AUDIO_DAYS` | `30` | `0` keeps audio forever |
| `STENO_PORT` | `47821` | Port for MCP and the API |

Less common: `STENO_CPU=1` forces the CPU, `STENO_GPU` picks a GPU, `STENO_MODEL_IDLE_MINUTES` (default 15) unloads the model when idle, and `STENO_SPEAKERS=off` or `STENO_FINAL_PASS=off` turn those features off.

## Windows

Build with `cargo build --release --features gui` (add `vulkan` for the GPU). This needs MSVC, cmake and WebView2. Then run `steno.exe gui --background` at startup, and register it with Claude Code:

```bash
claude mcp add --scope user --transport http steno http://127.0.0.1:47821/mcp
```

## Tests

```bash
cd app && cargo test
node ui/omarchy/jamers99.steno/tests/model.test.mjs
mise run test-audio        # scores speaker labels on the recordings in app/tests/audio (fetch.sh first)
```

To run without a microphone: `steno serve --test-input room=file.wav` (16 kHz mono WAV) with `STENO_HOME` and `STENO_PORT` pointing somewhere else.
