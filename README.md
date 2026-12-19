# Steno Live

Real-time meeting transcription for Claude, on your own computer. Steno Live listens to a meeting (in a room or on a call), transcribes it locally, tells the voices apart, and lets Claude follow along: type a question mid-conversation and Claude answers with what's just been said as context.

- **Nothing leaves your computer.** Speech is transcribed with Whisper (whisper.cpp) and voices are told apart with a local voiceprint model (sherpa-onnx). Only transcript text reaches Claude, when you ask.
- **It doesn't lose a meeting.** Audio and transcript lines are saved to disk as they're heard. If the computer or the service crashes, the meeting is picked up from the saved audio when it starts again, and you can continue it.
- **Who said what.** In a room, voices are labelled S1, S2… as people talk. Name them once ("S2 is Beth") and, if you choose, they're recognized in later meetings.
- **A better transcript afterwards.** When a meeting stops, the saved audio is transcribed once more with the whole meeting as context, for better names and numbers, and stray speaker labels are tidied up. The live transcript stays as it was.
- **You always know when it's recording.** On Omarchy, a dot in the bar is red while recording, amber while muted, with the elapsed time.

## How it fits together

```
           ┌───────────────────────── steno serve (the service) ─────────────────────────┐
mic ──────▶│ audio saved to disk ─▶ speech detection ─▶ Whisper ─▶ voiceprints ─▶ lines │
computer ─▶│                                                                             │
audio      │            one set of operations (start, stop, mark, read, name…)           │
           └───────────┬───────────────────────┬───────────────────────┬─────────────────┘
                       │ MCP /mcp              │ HTTP /api/op/<name>   │ state file
                 Claude (tools + skills)    steno CLI, scripts     Omarchy bar widget
```

| Part | What it is |
|---|---|
| [`app/`](app) | The service and CLI (Rust). Captures audio, transcribes it, and serves Claude over MCP at `http://127.0.0.1:47821/mcp`. The same binary is the CLI. With `--features gui`, it's also the Windows tray app. |
| [`ui/omarchy/`](ui/omarchy) | The Omarchy bar widget: status in the bar, and a card with the live transcript, controls, quick markers and speaker names. |
| [`plugin/`](plugin) | The optional Claude Code plugin. It adds one thing: the hook that attaches what was just said to each message you send while following a meeting. |
| [`app/skills/`](app/skills) | The Claude skills (`start`, `stop`). They're compiled into the service and served over MCP, so they update with it. |

Everything you can do is one operation in [`app/src/ops.rs`](app/src/ops.rs), reachable three ways: as an MCP tool for Claude, as `POST /api/op/<name>` for UIs, and as `steno <name>` on the command line.

## Install (Linux)

You need Rust and cmake ([mise](https://mise.jdx.dev) installs both from `mise.toml`), and PipeWire (`pipewire-pulse` for `parec`).

```bash
mise run build-gpu        # or: cd app && cargo build --release   (CPU only)
app/target/release/steno install
```

`steno install`:

- links `~/.local/bin/steno` to the build;
- installs and starts a systemd user service (`steno.service`, restarted if it ever crashes);
- puts the bar widget on the Omarchy bar;
- registers the MCP server with Claude Code for your user, so `/steno:start` and `/steno:stop` work in any chat.

`steno uninstall` undoes all of that and keeps your meetings.

The GPU build is much faster and uses the more accurate `large-v3-turbo` model. It works on NVIDIA, AMD and Intel through Vulkan, needs no sudo, and only needs your graphics driver to run. To build it, [`app/scripts/build-gpu.sh`](app/scripts/build-gpu.sh) fetches the Vulkan headers into `app/.vulkan-sdk/` if they aren't installed; it needs `glslc` (Arch: `shaderc`). On laptops with two GPUs it uses the discrete one.

The speech model is downloaded the first time a meeting starts (about 570 MB on GPU, 190 MB on CPU), and the voiceprint model the first time voices are compared (27 MB). The service loads the speech model when a meeting starts and unloads it after 15 idle minutes, so it uses no GPU memory between meetings.

### The Claude Code plugin

```bash
claude plugin marketplace add jamers99/live-meeting
claude plugin install steno@jamers99
```

It's optional. Without it, Claude calls `catch_up` before answering during a meeting. With it, each message you send in a chat that's following the meeting arrives with the new transcript lines already attached, which is faster.

**What runs in your chats:** the hook runs on every message in every chat, as one `curl` to the service that times out after a second. The service answers with nothing unless a meeting is running *and* that chat follows it, which it does once Claude in it has used the meeting tools (`/steno:start` does). Other chats get nothing, and nothing happens when the service isn't running. Several chats can follow one meeting, and each gets every line. A chat stops following when the service restarts, until Claude in it uses the meeting tools again.

## Using it

In Claude Code: `/steno:start` (or "start listening", "I'm in a call"), then just type questions. `/steno:stop` ends it and offers a recap. `/steno:start room STP board` names the mode and the meeting.

From the bar: click the dot for the live transcript, start/stop, mute, the markers, and naming speakers. Middle-click mutes or resumes.

From the command line or a keybinding:

```bash
steno status
steno start [title] [mode=room|call|auto] [series=stp-board] [--resume]
steno stop
steno toggle-mute                   # also: mute, resume
steno mark action                   # or decision, important
steno read from_minute=10 to_minute=20
steno speakers
steno name speaker=S2 name=Beth [--remember]
steno help                          # every command and its options
```

For example, in Hyprland: `bind = SUPER SHIFT, M, exec, steno toggle-mute` and `bind = SUPER SHIFT, A, exec, steno mark action`.

### Who's talking

In the default **auto** mode it listens to your mic and your computer's audio output:

- While another app (Teams, Zoom, Meet in a browser…) is using the mic, it's a call: your mic is **Me**, and the other side is **Remote** (split into Remote S1, Remote S2… when several people talk).
- Otherwise it's an in-person conversation: voices on the mic are **S1**, **S2**…, and computer audio (music, videos) is ignored. **?** means a stretch too short to tell.

You can also pick **room** (mic only) or **call**.

A new speaker needs about 3 seconds of speech; shorter bits go to whoever they sound closest to. Labels can be wrong when people talk over each other, and one person doing different voices is still one voice to it. Naming a speaker only relabels that meeting. Saving their voice (`--remember`, or tell Claude to) stores a voiceprint in `voices/` so they're recognized next time. `steno forget <name>` deletes it.

### Markers

`steno mark action|decision|important`, or the buttons in the bar card, add a timestamped ★ line to the transcript: "★ Action item" at the moment you tapped. Claude sees them inline and covers each one in a recap. Your own notes stay wherever you keep them.

### Meeting series

A series (`series/<name>.json`) holds the names and terms that come up in a recurring meeting, to help the speech model spell them. Start with `series=<name>`, or ask Claude to save one from a meeting.

## Where things are saved

Everything is under `~/.local/share/steno/` (`%LOCALAPPDATA%\steno` on Windows; `STENO_HOME` to move it). Data from the old Live Meeting app (`~/.local/share/live-meeting`) is moved here the first time it runs.

```
meetings/<id>/
  meta.json                 title, times, status
  transcript.jsonl          the live transcript, one line per utterance, saved as it's heard
  transcript.final.jsonl    the improved transcript, made after the meeting
  audio/<source>.flac       the audio (raw chunks while recording, FLAC after)
  speakers.json             names given to S1, S2… in this meeting
voices/<name>.json          saved voiceprints
series/<name>.json          meeting series
models/                     speech and voiceprint models
```

Audio is about 115 MB an hour per source while recording and about half that as FLAC afterwards. It's deleted after 30 days by default (`STENO_KEEP_AUDIO_DAYS`); transcripts are never deleted.

**Tell people you're transcribing.** Some places, including Pennsylvania, require everyone's consent to record a conversation.

## Settings (environment variables for the service)

Set them in the service with `systemctl --user edit steno` (an `[Service]` section with `Environment=NAME=value` lines). The old `LIVE_MEETING_*` names still work.

| Variable | Default | What it does |
|---|---|---|
| `STENO_MODEL` | `large-v3-turbo-q5_0` (GPU), `small.en-q5_1` (CPU) | Any [whisper.cpp model](https://huggingface.co/ggerganov/whisper.cpp) name, e.g. `base.en`, `medium.en-q5_0`. |
| `STENO_LANGUAGE` | `en` | Spoken language code. Empty to auto-detect (needs a multilingual model). |
| `STENO_VOCAB` | none | Comma-separated names and terms to help spelling. Also read from `vocabulary.txt` in the data folder, a meeting's series and `start`'s `vocabulary`. |
| `STENO_PORT` | `47821` | Port for MCP and the API. Set the same variable for Claude Code so the hook follows it. |
| `STENO_MIC`, `STENO_MONITOR` | system defaults | Capture devices (PipeWire source names on Linux, device names on Windows). |
| `STENO_CPU` | unset | Set to force the CPU even in a GPU build. |
| `STENO_GPU` | discrete GPU | Vulkan device index (the service logs the list at startup). |
| `STENO_MODEL_IDLE_MINUTES` | `15` | Unload the speech model after this long without a meeting. |
| `STENO_SPEAKERS` | on | `off` to skip telling voices apart. |
| `STENO_SPEAKER_THRESHOLD` | `0.45` | How alike two stretches of speech must sound to be the same speaker (0–1). Raise it if different people get the same label; lower it if one person gets several. |
| `STENO_FINAL_PASS` | on | `off` to skip the improved transcript after a meeting. |
| `STENO_KEEP_AUDIO_DAYS` | `30` | Delete meeting audio after this many days. `0` keeps it forever. |
| `STENO_HOME` | platform data folder | Where meetings, voices and models live. |

## Local API

The service listens on `127.0.0.1` only. Requests must be addressed to `127.0.0.1`/`localhost`, and control requests need an `X-Steno` header and no `Origin`, so web pages can't drive it.

| Request | Purpose |
|---|---|
| `/mcp` | MCP (protocol versions up to 2026-07-28): the tools, and the skills through the skills extension |
| `POST /api/op/<name>` | Any operation, with its arguments as a JSON body. Returns `{ok, text, data}`. `steno help` lists them. |
| `POST /api/hook` | Claude Code's hooks: `?join=1` after a chat uses the meeting tools, then each prompt gets what was said since |

The service also keeps its current state in `$XDG_RUNTIME_DIR/steno/state.json` while it runs, so a widget can watch the file instead of polling.

## Windows

Build with the tray app: `cargo build --release --features gui` (add `vulkan` for the GPU). It needs the Rust toolchain (MSVC), cmake, and the WebView2 runtime (already on Windows 11). For an installer: `cargo install tauri-cli`, then `cargo tauri build --features gui` in `app/`. Start `steno.exe gui --background` from a shortcut in `shell:startup`, and register it with Claude Code with `claude mcp add --scope user --transport http steno http://127.0.0.1:47821/mcp`.

## Tests

- `cargo test` in `app/`: unit tests (transcript paging, speaker tracking, word splitting).
- `node ui/omarchy/jamers99.steno/tests/model.test.mjs`: the bar widget's data handling.
- `mise run test-audio`: runs the recordings in [`app/tests/audio`](app/tests/audio) through the release build and scores the speaker labels against who really spoke when. `app/tests/audio/fetch.sh` downloads them first (`--ami` adds a 5-minute, 4-person meeting).

## Testing without a microphone

```bash
cd app
STENO_HOME=/tmp/steno-test STENO_PORT=47900 STENO_TEST_SPEED=4 \
  cargo run -- serve --test-input room=speech.wav
```

Inputs must be 16 kHz mono 16-bit WAV, labelled `me`, `remote` or `room`. Lines print to stdout as they're transcribed, MCP and the API are served as usual, and it exits once the meeting is finished (including the improved transcript). `STENO_TEST_KEEP_RUNNING=1` keeps it running so you can kill it and check recovery; `STENO_TEST_RESUME=1` continues the last meeting.
