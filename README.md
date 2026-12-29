# Steno Live

Live meeting transcription for Claude, on your own computer. It transcribes a meeting in a room or on a call as it happens and tells the voices apart, so you can ask Claude about what was just said. Everything runs locally; Claude only sees the transcript text.

## Install

On Linux, with PipeWire, a GPU driver with Vulkan (the normal one) and [mise](https://mise.jdx.dev):

```bash
mise use -g github:jamers99/steno
mise exec -- steno install
claude plugin marketplace add jamers99/steno && claude plugin install steno@jamers99
```

`steno install` starts the background service and connects Claude Code. On Omarchy, it also puts a widget on the bar. The plugin attaches what was just said to each message you send during a meeting.

**Updates:** run `mise up` (or `omarchy update` if you're on Omarchy). The service switches to the new version on its own once no meeting is running.

**Windows:** download and run [the installer](https://github.com/jamers99/steno/releases/latest/download/steno-windows-x86_64-setup.exe), which needs a GPU driver with Vulkan (the normal one). It isn't signed, so Windows may warn about it: choose "More info", then "Run anyway". Steno Live runs in the tray; to connect Claude Code to it:

```bash
claude mcp add --scope user --transport http steno http://127.0.0.1:47821/mcp
```

To update, run the newest installer.

On Linux, you can also paste this into Claude Code:

```text
Install Steno Live by following the Install section of https://github.com/jamers99/steno,
then check it works with `steno status`.
```

## Use

- **Claude Code:** `/steno:start` (or `/steno:start room STP board`), then ask questions as the meeting goes. `/steno:stop` ends it and offers a recap.
- **Omarchy bar:** click the pen for the live transcript, controls, markers (action item, decision, important) and names. Middle-click mutes. Right-click to clean up the last transcript, or to quit.
- **Quit and start:** quitting stops the service and takes the pen off the bar. Open **Steno Live** from the app launcher to start it again; it also starts when you log in.
- **CLI:** `steno help`.

**Who's talking.** In a room, each voice gets a label: S1, S2… On a call (Teams, Zoom or Meet using the mic), the far side is Remote S1, Remote S2… and you are **Me**. If several people share your mic, as in a conference room, they get S1, S2… instead. Name a speaker ("S2 is Beth"), and save their voice to have them recognized next time. Labels are guesses, good but not perfect, so check before quoting someone.

**Which mic.** On a call, Steno records the mic and speaker the call uses, and follows along when you change them there. Otherwise it records the system's default input. (On Windows, it's always the default ones.) The panel in the bar and `steno status` say which mic that is. For a meeting in a room, a conference mic isn't necessarily picked when you plug it in: choose it as the input once, and the system remembers. Voices are easier to tell apart the closer the mic is to them.

**Nothing is lost.** Audio and transcript are saved as they're heard, in `~/.local/share/steno/`. If the battery dies or the computer restarts, the meeting is picked up from the saved audio. Audio is deleted after 30 days; transcripts are kept.

**Cleaning up a transcript.** The live transcript is ready the moment a meeting stops, and is usually good enough. When you want a better one, choose **Clean up transcript** in the bar's right-click menu (on Windows, the tray menu), ask Claude to, or run `steno clean-up`. The audio is transcribed again, more carefully, and who spoke when is worked out from the whole recording. That can take several minutes, and works as long as the audio is kept.

**Tell people you're transcribing.** Some places, including Pennsylvania, require everyone's consent.

## Settings

Run `systemctl --user edit steno` and add `Environment=NAME=value` lines under `[Service]`.

| Variable | What it does |
|---|---|
| `STENO_VOCAB` | Comma-separated names and terms, to help with spelling |
| `STENO_MIC` | Always record this input, whatever the default is or a call uses (a name from `pactl list short sources`) |
| `STENO_LANGUAGE` | Spoken language (default `en`; empty to auto-detect) |
| `STENO_CPU=1` | Use the CPU when there's no GPU |
| `STENO_SPEAKER_THRESHOLD` | Default `0.45`. Raise it if different people share a label; lower it if one person gets several |
| `STENO_KEEP_AUDIO_DAYS` | Default `30`; `0` keeps audio forever |

## Development

- **Build:** `mise run build-gpu`. This needs Rust, cmake and `glslc` (on Arch, the `shaderc` package).
- **Try your build:** with Steno installed through mise, put it in place of the installed version, when no meeting is running:

  ```bash
  install app/target/release/steno "$(readlink -f ~/.local/bin/steno)"
  systemctl --user restart steno
  omarchy restart shell   # only if you changed the bar widget
  ```

  The next release replaces it with `mise up`. To go back sooner, run `mise install -f github:jamers99/steno@<version>` with the version you had. (Don't use `app/target/release/steno install` for this: Steno would stay on your build until `mise exec -- steno install`.)
- **Tests:** `cd app && cargo test`. `mise run test-audio` scores speaker labels on test recordings.
- **Windows:** `cargo build --release --features gui` builds the tray app for the CPU. For the GPU build and the installer, see `.github/workflows/build.yml`.
- **Releases:** publishing a release on GitHub builds the tagged commit and attaches the Linux and Windows packages. The version comes from the tag.
