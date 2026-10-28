# live-meeting

Start a meeting and Claude listens along. Type questions mid-conversation and Claude answers with full context of what's been said, plus any of your other connectors.

- **`/meeting`** starts listening to your **mic + your computer's audio output**. While a call app (Teams, Zoom, Meet in a browser…) is using the mic, lines are labeled Me/Remote. Otherwise it's an in-person conversation: mic lines are labeled Room and speaker audio (music, videos) is ignored. It switches by itself if a call starts or ends.
- **`/meeting room`** listens to the **mic only**. **`/meeting call`** always treats it as a call.
- **`/meeting-stop`** stops listening and offers a recap with decisions and action items.

You can also just say "start listening" or "meeting's over".

Transcription runs **locally** with Whisper (faster-whisper), so audio never leaves your machine. Only transcript text reaches Claude, as part of your conversation.

## How context reaches Claude

- A prompt hook attaches what was said since your last message to each message you send: the last 5 minutes of it, with a note telling Claude to call `read_transcript` for anything earlier. Nothing is attached when no meeting is active. This applies wherever plugin hooks run.
- If transcription is failing, the error is attached too, so Claude can tell you instead of claiming it's listening.
- Claude also calls `catch_up` before answering during a meeting, so it works where hooks don't run.
- Lines are labeled **Me** (your mic), **Remote** (call audio), or **Room** (mic when there's no call). Short pauses split speech into pieces; consecutive pieces from the same speaker are joined when shown to Claude.

## Requirements (Linux)

- PipeWire with `parec` (Arch: `libpulse`; Debian/Ubuntu: `pulseaudio-utils`), or `pw-record`.
- [`uv`](https://docs.astral.sh/uv/) (Arch: `sudo pacman -S uv`). The plugin's Python dependencies install automatically on first use.
- On the first `/meeting`, the speech model downloads (~1.6 GB for `large-v3-turbo` on a GPU, ~500 MB for `small.en` on CPU), which takes a minute or two. Audio is buffered while it loads.
- **NVIDIA GPU (optional, much faster):** the cuBLAS/cuDNN libraries (~1 GB) are installed automatically when `nvidia-smi` finds a GPU. No system CUDA install is needed. If the GPU can't be used, it falls back to CPU.

## Settings (optional environment variables)

| Variable | Default | What it does |
|---|---|---|
| `LIVE_MEETING_MODEL` | `large-v3-turbo` (GPU), `small.en` (CPU) | Whisper model. `base.en` is faster, `distil-large-v3` is an English-only alternative. |
| `LIVE_MEETING_LANGUAGE` | `en` | Spoken language code. Leave empty to auto-detect. |
| `LIVE_MEETING_VOCAB` | none | Comma-separated names and terms to help spelling (people, products). Also read from `vocabulary.txt` in the data folder, one per line, and from `start_meeting`'s `vocabulary`. |
| `LIVE_MEETING_HOOK_MINUTES` | `5` | Minutes of new transcript attached to each message. |
| `LIVE_MEETING_MIC` | default source | PipeWire/Pulse source name for the mic (`pactl list short sources`). |
| `LIVE_MEETING_MONITOR` | default sink monitor | Source to capture call audio from. |
| `LIVE_MEETING_HOME` | `~/.local/share/live-meeting` | Where transcripts are stored. |

## Tips

- **Headphones give the cleanest transcript on calls.** On speakers, the mic re-hears the call. The recorder drops most of those echoed lines, but not all.
- Expect a little lag: a line is transcribed once the speaker pauses (~0.6 s). On CPU, transcription adds a second or two.
- Transcripts are kept per meeting under `~/.local/share/live-meeting/meetings/`. Ask Claude about past meetings with "list my meetings" or "what did we decide in yesterday's sync".
- **Tell people you're transcribing.** Some places, including Pennsylvania, require everyone's consent to record a conversation.

## Components

| Component | Purpose |
|---|---|
| Skills `meeting`, `meeting-stop` | Start/stop, and how Claude behaves during a meeting |
| MCP server `live-meeting` | `start_meeting`, `stop_meeting`, `meeting_status`, `catch_up`, `read_transcript`, `search_transcript`, `list_meetings` |
| Hook `UserPromptSubmit` | Attaches new transcript lines to each message |
| `server/recorder.py` | Background capture → Silero voice detection → local Whisper → `transcript.jsonl`; call detection in auto mode |

## Installing from this repo

```bash
claude plugin marketplace add ~/repos/jamers99/live-meeting
claude plugin install live-meeting@jamers99
```

## Testing without a microphone

```bash
mkdir -p /tmp/lm/meetings/t1
LIVE_MEETING_HOME=/tmp/lm LIVE_MEETING_TEST_SPEED=4 uv run --script server/recorder.py \
  --meeting-id t1 --test-input me=speech.wav --test-input remote=other.wav
```

Inputs must be 16 kHz mono 16-bit WAV.
