# Test audio

Recordings with a reference of who spoke when, to check transcription and speaker labels
end to end. Run them all with `mise run test-audio` (or `app/scripts/eval-audio.py`).

Each folder holds:

- `audio.wav`: 16 kHz mono 16-bit WAV. Not in git: `fetch.sh` downloads the public ones.
- `reference.rttm`: who spoke when (standard RTTM: start and duration per speaker turn).
- `expect.json`: what passing means, e.g. `{"speakers": 2, "min_accuracy": 0.85}`.

| Folder | What it is | Source |
|---|---|---|
| `phone-call` | 30 s, two women on a phone call answering each other quickly | pyannote-audio's tutorial sample (MIT) |
| `ami-meeting` | 5 min of a real 4-person meeting, one far-field mic on the table | AMI Meeting Corpus ES2004a (CC BY 4.0), `fetch.sh --ami` (downloads ~70 MB, keeps 5 min) |

To add one: record or convert to 16 kHz mono WAV
(`ffmpeg -i in.m4a -ar 16000 -ac 1 -sample_fmt s16 audio.wav`), write `reference.rttm`
(one `SPEAKER <file> 1 <start> <duration> <NA> <NA> <name> <NA> <NA>` line per turn), and an
`expect.json`.
