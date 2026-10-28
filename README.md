# live-meeting

Start a meeting and Claude listens along. Type questions mid-conversation and Claude answers with full context of what's been said, plus any of your other connectors.

- **`/meeting`** starts listening to your **mic + your computer's audio output**. That covers Teams/Zoom/Meet calls, and also works when a colleague is at your desk.
- **`/meeting room`** listens to the **mic only**, for in-person conversations where nothing should come from your speakers.
- **`/meeting-stop`** stops listening and offers a recap with decisions and action items.

You can also just say "start listening" or "meeting's over".

Transcription runs **locally** with Whisper (faster-whisper), so audio never leaves your machine. Only transcript text reaches Claude, as part of your conversation.

## How context reaches Claude

- A prompt hook attaches everything said since your last message to each message you send. Nothing is attached when no meeting is active. This applies wherever plugin hooks run.
- Claude also calls `catch_up` before answering during a meeting, so it works where hooks don't run.
- Lines are labeled **Me** (your mic), **Remote** (call audio), or **Room** (mic in room mode).

## Requirements (Linux)

- PipeWire with `parec` (Arch: `libpulse`; Debian/Ubuntu: `pulseaudio-utils`), or `pw-record`.
- [`uv`](https://docs.astral.sh/uv/) (Arch: `sudo pacman -S uv`). The plugin's Python dependencies install automatically on first use.
- On the first `/meeting`, the speech model downloads (~500 MB for `small.en`), which takes a minute or two. Audio is buffered while it loads.

## Settings (optional environment variables)

| Variable | Default | What it does |
|---|---|---|
| `LIVE_MEETING_MODEL` | `small.en` | Whisper model. `base.en` is faster, `medium.en` is more accurate. Use `small`, `medium` etc. for non-English. |
| `LIVE_MEETING_LANGUAGE` | `en` | Spoken language code. Leave empty to auto-detect. |
| `LIVE_MEETING_MIC` | default source | PipeWire/Pulse source name for the mic (`pactl list short sources`). |
| `LIVE_MEETING_MONITOR` | default sink monitor | Source to capture call audio from. |
| `LIVE_MEETING_HOME` | `~/.local/share/live-meeting` | Where transcripts are stored. |

An NVIDIA GPU with CUDA libraries is used automatically when available. Otherwise it runs on CPU.

## Tips

- **Headphones give the cleanest transcript on calls.** On speakers, the mic re-hears the call. The recorder drops most of those echoed lines, but not all.
- Expect a few seconds of lag: a line is transcribed once the speaker pauses.
- Transcripts are kept per meeting under `~/.local/share/live-meeting/meetings/`. Ask Claude about past meetings with "list my meetings" or "what did we decide in yesterday's sync".
- **Tell people you're transcribing.** Some places, including Pennsylvania, require everyone's consent to record a conversation.

## Components

| Component | Purpose |
|---|---|
| Skills `meeting`, `meeting-stop` | Start/stop, and how Claude behaves during a meeting |
| MCP server `live-meeting` | `start_meeting`, `stop_meeting`, `meeting_status`, `catch_up`, `read_transcript`, `search_transcript`, `list_meetings` |
| Hook `UserPromptSubmit` | Attaches new transcript lines to each message |
| `server/recorder.py` | Background capture → pause-based segmentation → local Whisper → `transcript.jsonl` |
