# Working on Steno Live

The README covers what it is and how to use it. This file covers what isn't obvious from the code.

## Build and test

- Build with `app/scripts/build-gpu.sh` (or `mise run build-gpu`), and run the unit tests with `app/scripts/build-gpu.sh test`. The script sets up the Vulkan headers; plain `cargo test --features vulkan` fails on machines without them. `cargo build`/`cargo test` without features gives a CPU build.
- Bar widget tests: `node ui/omarchy/jamers99.steno/tests/model.test.mjs`.
- After changing speaker labelling, run `mise run test-audio` before and after and compare the scores (`app/tests/audio/fetch.sh` downloads the recordings first).
- To see a change for real, check `steno status` so you don't stop a meeting, rebuild, and swap the build in (README, "Try your build"). Copy `lib*.so` too if you bumped sherpa-onnx. `STENO_VERSION=0.6.2-dev` when building sets the version it shows.

## Layout

- `app/src/ops.rs` is the one table of operations. Each becomes an MCP tool, a `steno <name>` command and `POST /api/op/<name>`. Add features there, not in the server or CLI.
- The bar widget (`ui/omarchy/jamers99.steno/`), the skills (`app/skills/`) and the systemd unit (`app/dist/`) are compiled into the binary. Edit them in the repo and reinstall; copies in `~/.config` get overwritten.
- `plugin/` is the Claude Code plugin: only the hooks. Claude Code installs it from this repo, separately from releases.
- `app/src/cleanup/` is everything about cleaning up a transcript, which only happens when the user asks. The rest of the app only starts it and asks how it's going; keep it that way.

## Don't touch real meetings

Meetings, voices and models live in `~/.local/share/steno/`. For experiments, run a separate instance with a scratch data folder and port, and link the real `models/` into it so the speech model isn't downloaded again:

```bash
mkdir -p /tmp/steno-test && ln -s ~/.local/share/steno/models /tmp/steno-test/models
STENO_HOME=/tmp/steno-test STENO_PORT=47900 STENO_TEST_SPEED=4 \
  app/target/release/steno serve --test-input room=file.wav    # 16 kHz mono WAV
```

Point the CLI at it with the same `STENO_HOME` and `STENO_PORT`. `STENO_TEST_KEEP_RUNNING=1` keeps it running after the file ends (to test crash recovery), `STENO_TEST_RESUME=1` continues the last meeting, and `STENO_TEST_CLEAN_UP=1` cleans up the transcript before it exits.

## Releases

Push to `main`, wait for CI, then publish a GitHub release tagged `vX.Y.Z`. There's no version to bump: `app/build.rs` takes it from the tag (`git describe` in a local build, so `0.6.1-7-g4a680a7` is seven commits after 0.6.1), and the bar widget's manifest gets the same one. The release workflow builds the tagged commit and attaches the Linux tarball and the Windows installer, which takes about 15 minutes. CI on `main` only builds and tests on Linux, so if you changed Windows code, first run `gh workflow run build.yml --ref <branch>`, which also builds the packages. The Claude Code plugin has no version on purpose: without one, Claude Code goes by the commit. Installs through mise pick it up with `mise up`, and the service restarts into it on its own. mise holds back releases for their first 24 hours, so to install one right away (for example to check a release you just made) run `MISE_MINIMUM_RELEASE_AGE=0 mise up`. `omarchy update` already does this.
