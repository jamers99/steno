#!/usr/bin/env python3
"""Runs each recording in app/tests/audio through Steno Live and scores the speaker labels.

For every folder with an audio.wav, it runs `steno serve --test-input room=audio.wav` in a
scratch data folder (sharing your downloaded models), then compares the live and the
cleaned-up transcripts with reference.rttm:

  speakers  how many labels it used (vs. how many people the reference has)
  accuracy  share of speech time labelled with the right person, after matching each label
            to the reference speaker it overlaps most (one label per person)

Usage: eval-audio.py [--bin path/to/steno] [--keep] [folder ...]
Exits non-zero if any recording misses its expect.json.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
AUDIO = APP / "tests" / "audio"
MODELS = Path(os.environ.get("STENO_HOME", Path.home() / ".local/share/steno")) / "models"


def rttm(path):
    turns = []
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            start, dur = float(f[3]), float(f[4])
            turns.append((start, start + dur, f[7]))
    return turns


def lines(text):
    out = []
    for l in text.splitlines():
        d = json.loads(l)
        if d.get("src") != "mark":
            out.append((d["offset"], d.get("end") or d["offset"], d.get("speaker") or "?", d["text"]))
    return out


def score(hyp, ref):
    """Speaker accuracy over the time both cover, with a one-to-one label↔speaker mapping."""
    overlap = defaultdict(float)
    total = 0.0
    for a, b, who, _ in hyp:
        for c, d, spk in ref:
            o = min(b, d) - max(a, c)
            if o > 0:
                overlap[(who, spk)] += o
                total += o
    mapped, used_h, used_r = 0.0, set(), set()
    for (h, r), o in sorted(overlap.items(), key=lambda kv: -kv[1]):
        if h not in used_h and r not in used_r:
            used_h.add(h)
            used_r.add(r)
            mapped += o
    return (mapped / total if total else 0.0), len({w for _, _, w, _ in hyp if w != "?"})


def run(folder, binary, keep):
    home = Path(tempfile.mkdtemp(prefix="steno-eval-"))
    (home / "models").symlink_to(MODELS)
    env = dict(os.environ, STENO_HOME=str(home), STENO_PORT="47950", STENO_TEST_SPEED="4",
               STENO_TEST_CLEAN_UP="1",
               RUST_LOG="warn")
    try:
        # It prints the live transcript as it was shown when the meeting stopped.
        live = subprocess.run([binary, "serve", "--test-input", f"room={folder / 'audio.wav'}"], env=env,
                              stdout=subprocess.PIPE, text=True, timeout=1800, check=True).stdout
        final = next((home / "meetings").iterdir()) / "transcript.final.jsonl"
        return lines(live), lines(final.read_text() if final.exists() else "")
    finally:
        if keep:
            print(f"  kept {home}")
        else:
            shutil.rmtree(home, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bin", default=str(APP / "target/release/steno"))
    p.add_argument("--keep", action="store_true", help="keep the scratch data folders")
    p.add_argument("-v", "--verbose", action="store_true", help="print the transcripts")
    p.add_argument("folders", nargs="*")
    a = p.parse_args()

    folders = [Path(f).resolve() for f in a.folders] or sorted(d for d in AUDIO.iterdir() if d.is_dir())
    failed = False
    print(f"{'recording':20} {'people':>6}  {'live: labels  accuracy':>24}  {'clean: labels  accuracy':>24}")
    for folder in folders:
        if not (folder / "audio.wav").exists():
            print(f"{folder.name:20} skipped (no audio.wav; see app/tests/audio/README.md)")
            continue
        ref = rttm(folder / "reference.rttm")
        expect = json.loads((folder / "expect.json").read_text())
        live, final = run(folder, a.bin, a.keep)
        people = len({s for _, _, s in ref})
        results = [score(live, ref), score(final, ref)]
        ok = all(n == expect["speakers"] and acc >= expect["min_accuracy"] for acc, n in results)
        failed |= not ok
        cols = "  ".join(f"{n:>13}  {acc:>8.0%}" for acc, n in results)
        print(f"{folder.name:20} {people:>6}  {cols}  {'ok' if ok else 'MISSED'}")
        if a.verbose or not ok:
            for name, hyp in (("live", live), ("cleaned up", final)):
                print(f"  -- {name}")
                for s, e, who, text in hyp:
                    print(f"  {s:6.1f} {e - s:5.1f} {who:6} {text[:90]}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
