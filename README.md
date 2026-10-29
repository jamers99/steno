# Live Meeting

A small desktop app that transcribes your meetings locally and lets Claude listen along. Type questions mid-conversation and Claude answers with what's been said as context.

- **You always know when it's recording.** The tray icon is grey when idle, red while recording and amber while muted. Whenever recording starts (including when Claude starts it), the window opens and a notification says so.
- **Mute anytime** from the window, the tray menu, or a keyboard shortcut. Muting releases the microphone entirely.
- **Everything stays on your machine.** Speech is transcribed with Whisper (whisper.cpp). Only transcript text reaches Claude, when you ask.
- **Works on Linux and Windows.** On Hyprland the window floats at its normal size instead of tiling.

The repo has two parts:

| Part | What it is |
|---|---|
| [`app/`](app) | The desktop app (Rust + Tauri). Captures audio, transcribes it, shows the tray and window, and serves MCP at `http://127.0.0.1:47821/mcp`. |
| [`plugin/`](plugin) | The Claude Code plugin. `/meeting` and `/meeting-stop` skills, and the MCP connection to the app. |

## How it decides who's talking

In the default **auto** mode it listens to your mic and your computer's audio output:

- While another app (Teams, Zoom, Meet in a browser…) is using the mic, it treats it as a call: your mic is **Me** and the computer's audio is **Remote**.
- Otherwise it's an in-person conversation: the mic is **Room**, and computer audio (music, videos) is ignored.

You can also pick **room** (mic only) or **call** in the app, or ask Claude for them.

## Build and run

You need Rust ([mise](https://mise.jdx.dev) installs it from `mise.toml`) and cmake (also in `mise.toml`).

**Linux** (Arch package names): `webkit2gtk-4.1`, `libayatana-appindicator`, and `pipewire-pulse` (for `parec`) or `pipewire`.

```bash
cd app
cargo build --release
./target/release/live-meeting
```

**GPU build** (much faster, and uses the more accurate `large-v3-turbo` model; works on NVIDIA, AMD and Intel through Vulkan):

```bash
mise run build-gpu
```

No sudo needed. Running a GPU build only needs a Vulkan driver, which comes with your graphics driver. Building it also needs the Vulkan C headers, so if they aren't installed, [`app/scripts/build-gpu.sh`](app/scripts/build-gpu.sh) fetches them into `app/.vulkan-sdk/`. It needs `glslc` (Arch: `shaderc`). On laptops with both an integrated and a discrete GPU, the discrete one is used. On Windows, install the Vulkan SDK and run `cargo build --release --features vulkan`. `--features cuda` works too if you have the CUDA toolkit.

**Windows**: install the Rust toolchain (MSVC), cmake, and the WebView2 runtime (already on Windows 11). For an installer, use the Tauri CLI: `cargo install tauri-cli` and then `cargo tauri build` in `app/`.

The first time it runs, it downloads the speech model into its data folder (`~/.local/share/live-meeting/models`, or `%LOCALAPPDATA%\live-meeting\models` on Windows): about 190 MB for `small.en` on CPU, or 570 MB for `large-v3-turbo` on GPU.

### Start it with your session

- **Hyprland/Omarchy**: add `exec-once = /path/to/live-meeting --background` to `~/.config/hypr/autostart.conf`.
- **Other Linux desktops**: a `.desktop` file in `~/.config/autostart` with `Exec=/path/to/live-meeting --background`.
- **Windows**: a shortcut to `live-meeting.exe --background` in `shell:startup`.

### Keyboard shortcuts

Running the binary again with an action controls the running app:

```bash
live-meeting toggle-mute    # also: start, stop, mute, resume, show, quit
```

For example, in Hyprland: `bind = SUPER SHIFT, M, exec, live-meeting toggle-mute`.

## Install the Claude Code plugin

```bash
claude plugin marketplace add ~/repos/jamers99/live-meeting
claude plugin install live-meeting@jamers99
```

With the app running, say "start listening" or run `/meeting`. The plugin connects to the app over local HTTP, so the app has to be running first. If it isn't, `/meeting` starts it for you (it looks for `live-meeting` on your PATH, then `$LIVE_MEETING_BIN`, then the release build in this repo). Claude Code only connects when a chat starts, so after the app comes up, reconnect the server with `/mcp` and run `/meeting` again.

### What runs in your Claude chats

Nothing, until you use `/meeting`. The plugin has no global hooks. Running `/meeting` registers a hook for that chat only: from then on, each message you send there asks the app for transcript lines that chat hasn't seen and attaches them (or nothing, once the meeting is over). Other chats, and chats where you never use `/meeting`, are untouched. Several chats can follow the same meeting, and each gets every line.

A skill's hook lasts as long as that Claude Code process. If you restart Claude Code and resume the chat, Claude falls back to calling `catch_up` before answering.

The hook uses `curl`, which ships with Windows 10 and later.

## Settings (environment variables for the app)

| Variable | Default | What it does |
|---|---|---|
| `LIVE_MEETING_MODEL` | `large-v3-turbo-q5_0` (GPU), `small.en-q5_1` (CPU) | Any [whisper.cpp model](https://huggingface.co/ggerganov/whisper.cpp) name, e.g. `base.en`, `medium.en-q5_0`. |
| `LIVE_MEETING_LANGUAGE` | `en` | Spoken language code. Empty to auto-detect (needs a multilingual model). |
| `LIVE_MEETING_VOCAB` | none | Comma-separated names and terms to help spelling. Also read from `vocabulary.txt` in the data folder (one per line) and from `start_meeting`'s `vocabulary`. |
| `LIVE_MEETING_PORT` | `47821` | Port for MCP and the control API. Set the same variable for Claude Code so the hook follows it. |
| `LIVE_MEETING_MIC`, `LIVE_MEETING_MONITOR` | system defaults | Capture devices (PipeWire source names on Linux, device names on Windows). |
| `LIVE_MEETING_CPU` | unset | Set to force the CPU even in a GPU build. |
| `LIVE_MEETING_GPU` | discrete GPU | Vulkan device index to use (the app logs the list at startup). |
| `LIVE_MEETING_HOME` | platform data folder | Where meetings and models live. |

Claude Code side: `LIVE_MEETING_HOOK_MINUTES` (default `5`) sets how many minutes of new transcript the hook attaches. Anything older is left to `read_transcript`.

## Local API

Besides MCP, the app serves a small control API on the same port. Requests must be addressed to `127.0.0.1`/`localhost`, and control requests need an `X-Live-Meeting` header and no `Origin`, so web pages can't drive it.

| Request | Purpose |
|---|---|
| `GET /api/status` | Current state as JSON |
| `POST /api/hook?minutes=5` | Output for Claude Code's `UserPromptSubmit` hook, given the hook's input (empty when idle) |
| `POST /api/start`, `stop`, `mute`, `resume`, `toggle-mute` | Control recording |

## Testing without a microphone

```bash
cd app
LIVE_MEETING_TEST_SPEED=4 cargo run -- --headless --test-input me=speech.wav --test-input remote=other.wav
```

Inputs must be 16 kHz mono 16-bit WAV. Transcript lines print to stdout, and MCP is served as usual.

## Transcripts

Each meeting is saved under `meetings/<id>/` in the data folder (`transcript.jsonl` and `meta.json`). Ask Claude about past meetings with "list my meetings" or "what did we decide in yesterday's sync".

**Tell people you're transcribing.** Some places, including Pennsylvania, require everyone's consent to record a conversation.
