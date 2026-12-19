#!/usr/bin/env bash
# Downloads the public test recordings. --ami also fetches the AMI meeting (~70 MB, trimmed to 5 min).
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -f phone-call/audio.wav ]]; then
  curl -fsSL -o phone-call/audio.wav https://github.com/pyannote/pyannote-audio/raw/develop/tutorials/assets/sample.wav
  echo "✓ phone-call"
fi

if [[ "${1:-}" == "--ami" && ! -f ami-meeting/audio.wav ]]; then
  mkdir -p ami-meeting
  tmp=$(mktemp -d)
  curl -fSL -o "$tmp/full.wav" https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2004a/audio/ES2004a.Array1-01.wav
  ffmpeg -loglevel error -y -i "$tmp/full.wav" -t 300 -ar 16000 -ac 1 -sample_fmt s16 ami-meeting/audio.wav
  curl -fsSL https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/only_words/rttms/test/ES2004a.rttm \
    | awk '$4 < 300' > ami-meeting/reference.rttm
  echo '{"speakers": 4, "min_accuracy": 0.6}' > ami-meeting/expect.json
  rm -rf "$tmp"
  echo "✓ ami-meeting"
fi
