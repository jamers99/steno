# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "faster-whisper>=1.0",
#   "numpy>=1.24",
#   "nvidia-cublas-cu12; sys_platform == 'linux'",
#   "nvidia-cudnn-cu12>=9,<10; sys_platform == 'linux'",
# ]
# ///
"""Live meeting recorder.

Captures the microphone (and, in call mode, whatever is playing through the
speakers/headphones) via PipeWire, cuts the audio into utterances at natural
pauses, transcribes each one locally with faster-whisper and appends it to
the meeting's transcript.jsonl.

Runs as a detached background process started by the MCP server, so it keeps
going if Claude restarts its tools. SIGTERM stops it cleanly: in-flight speech
is flushed and transcribed before exit.

Environment overrides:
    LIVE_MEETING_MODEL     whisper model (default: small.en)
    LIVE_MEETING_LANGUAGE  language code (default: en)
    LIVE_MEETING_MIC       PulseAudio/PipeWire source name for the mic
    LIVE_MEETING_MONITOR   source name for speaker output (default: default sink's monitor)
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import wave
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
import meeting_state as ms  # noqa: E402

RATE = 16000
FRAME = RATE // 10            # 100 ms frames
PRE_ROLL_FRAMES = 3           # keep 300 ms before speech starts
END_SILENCE_FRAMES = 8        # 800 ms of quiet ends an utterance
MAX_SEGMENT_FRAMES = 200      # force a cut every 20 s of continuous talk
MIN_SPEECH_FRAMES = 4         # ignore blips shorter than 400 ms
MIN_RMS = 0.006               # absolute floor for "this is speech"

STOP = threading.Event()


# ---------------------------------------------------------------- capture

def capture_command(kind: str) -> list[str]:
    """Command that writes raw s16le mono 16 kHz audio to stdout."""
    mic = os.environ.get("LIVE_MEETING_MIC")
    monitor = os.environ.get("LIVE_MEETING_MONITOR")
    if shutil.which("parec"):
        device = (mic or "@DEFAULT_SOURCE@") if kind == "mic" else (monitor or "@DEFAULT_MONITOR@")
        return ["parec", f"--device={device}", "--format=s16le", f"--rate={RATE}",
                "--channels=1", "--raw", "--latency-msec=100"]
    if shutil.which("pw-record"):
        cmd = ["pw-record", "--rate", str(RATE), "--channels", "1", "--format", "s16"]
        if kind == "mic" and mic:
            cmd += ["--target", mic]
        if kind == "monitor":
            if monitor:
                cmd += ["--target", monitor]
            cmd += ["-P", "{ stream.capture.sink=true }"]
        return cmd + ["-"]
    raise RuntimeError("Neither parec nor pw-record was found. Install pipewire-pulse "
                       "(provides parec) or pipewire (provides pw-record).")


class Source:
    """One audio stream (mic or speaker monitor) feeding the utterance queue."""

    def __init__(self, label: str, kind: str, out: queue.Queue, t0: float, test_file: str | None = None):
        self.label, self.kind, self.out, self.t0 = label, kind, out, t0
        self.test_file = test_file
        self.proc: subprocess.Popen | None = None
        self.thread = threading.Thread(target=self._run, name=f"src-{label}", daemon=True)
        self.error: str | None = None

    def start(self):
        if self.test_file is None:
            self.proc = subprocess.Popen(capture_command(self.kind), stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE)
        self.thread.start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    # --- frame reading

    def _frames(self):
        if self.test_file:
            with wave.open(self.test_file, "rb") as w:
                assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2
                while not STOP.is_set():
                    data = w.readframes(FRAME)
                    if len(data) < FRAME * 2:
                        break
                    yield data
                    time.sleep(0.1 / float(os.environ.get("LIVE_MEETING_TEST_SPEED", "1")))
            return
        stream = self.proc.stdout
        need = FRAME * 2
        while not STOP.is_set():
            data = stream.read(need)
            if not data or len(data) < need:
                break
            yield data

    def _run(self):
        try:
            self._segment()
        except Exception as e:  # pragma: no cover - surfaced through meta
            self.error = f"{self.label}: {e}"
            traceback.print_exc()
        if self.proc and self.proc.poll() not in (None, 0) and not STOP.is_set():
            err = (self.proc.stderr.read() or b"").decode(errors="replace").strip()
            self.error = f"{self.label} capture exited: {err or self.proc.returncode}"
            print(self.error, file=sys.stderr, flush=True)

    # --- energy-based utterance segmentation

    def _segment(self):
        floor = None
        pre: list[np.ndarray] = []
        seg: list[np.ndarray] = []
        speech_frames = 0
        silence = 0
        frame_idx = 0
        seg_start_frame = 0

        def flush():
            nonlocal seg, speech_frames, silence
            if seg and speech_frames >= MIN_SPEECH_FRAMES:
                audio = np.concatenate(seg)
                self.out.put((self.label, seg_start_frame * 0.1, audio))
            seg, speech_frames, silence = [], 0, 0

        for data in self._frames():
            x = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
            if floor is None:
                floor = rms
            threshold = max(MIN_RMS, floor * 3.0)
            is_speech = rms > threshold

            if seg:
                seg.append(x)
                if is_speech:
                    speech_frames += 1
                    silence = 0
                else:
                    silence += 1
                if silence >= END_SILENCE_FRAMES or len(seg) >= MAX_SEGMENT_FRAMES:
                    flush()
            elif is_speech:
                seg = pre + [x]
                seg_start_frame = frame_idx - len(pre)
                speech_frames, silence = 1, 0
                pre = []
            else:
                pre.append(x)
                if len(pre) > PRE_ROLL_FRAMES:
                    pre.pop(0)

            if not is_speech:
                # slow-moving estimate of background noise
                floor = 0.95 * floor + 0.05 * rms if rms < floor * 4 else floor
            frame_idx += 1
        flush()


# ---------------------------------------------------------------- transcription

def preload_cuda_libs():
    """Load the pip-installed cuBLAS/cuDNN so CTranslate2 finds them by soname.

    They live in site-packages/nvidia/*/lib, which isn't on the loader path.
    """
    import ctypes
    import glob
    try:
        import nvidia
    except ImportError:
        return
    for root in nvidia.__path__:
        for pattern in ("cublas/lib/libcublasLt.so.*", "cublas/lib/libcublas.so.*",
                        "cudnn/lib/libcudnn*.so.*"):
            for lib in sorted(glob.glob(os.path.join(root, pattern))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def load_model():
    preload_cuda_libs()
    from faster_whisper import WhisperModel
    name = os.environ.get("LIVE_MEETING_MODEL", "small.en")
    try:
        model = WhisperModel(name, device="cuda", compute_type="float16")
        # CUDA libs like cuBLAS are only loaded on the first decode, so the
        # constructor can succeed on a machine that can't actually run on the GPU.
        list(model.transcribe(np.zeros(RATE, dtype=np.float32), language="en")[0])
        return model, "cuda"
    except Exception as e:
        print(f"CUDA unavailable, using CPU: {e}", file=sys.stderr, flush=True)
        threads = max(1, (os.cpu_count() or 4) - 1)
        return WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=threads), "cpu"


HALLUCINATIONS = {
    "thank you.", "thanks for watching!", "thank you for watching.", "you", "bye.",
    "thanks for watching.", "subtitles by the amara.org community",
}


def transcribe(model, audio: np.ndarray, prompt: str | None) -> str:
    lang = os.environ.get("LIVE_MEETING_LANGUAGE", "en") or None
    segments, _ = model.transcribe(
        audio, language=lang, beam_size=1, vad_filter=False,
        condition_on_previous_text=False, initial_prompt=prompt or None,
    )
    parts = []
    for s in segments:
        if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
            continue
        parts.append(s.text.strip())
    text = " ".join(p for p in parts if p).strip()
    if text.lower() in HALLUCINATIONS:
        return ""
    return text


class TranscriptWriter:
    def __init__(self, meeting_id: str, started: datetime):
        self.path = ms.meeting_dir(meeting_id) / "transcript.jsonl"
        self.started = started
        self.recent_remote: list[tuple[float, str]] = []

    def is_echo(self, src: str, offset: float, text: str) -> bool:
        """In call mode on speakers, the mic re-hears the remote side. Drop those copies."""
        if src != "me":
            return False
        words = [w.strip(".,!?").lower() for w in text.split()]
        if len(words) < 4:          # too short to tell an echo from agreement ("sounds good")
            return False
        for off, rt in self.recent_remote:
            if abs(off - offset) > 6:
                continue
            rwords = [w.strip(".,!?").lower() for w in rt.split()]
            if difflib.SequenceMatcher(None, rwords, words).ratio() > 0.75:
                return True
        return False

    def write(self, src: str, offset: float, text: str):
        if src == "remote":
            self.recent_remote = [(o, t) for o, t in self.recent_remote if offset - o < 30]
            self.recent_remote.append((offset, text))
        elif self.is_echo(src, offset, text):
            return
        clock = (self.started + timedelta(seconds=offset)).strftime("%H:%M:%S")
        line = {"offset": round(offset, 1), "clock": clock, "src": src, "text": text}
        with self.path.open("a") as f:
            f.write(json.dumps(line) + "\n")
            f.flush()


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meeting-id", required=True)
    ap.add_argument("--mode", choices=["call", "room"], default="call")
    ap.add_argument("--test-input", action="append", default=[],
                    help="label=path.wav (16 kHz mono s16) instead of live capture; for testing")
    args = ap.parse_args()

    mid = args.meeting_id
    started = datetime.now()
    ms.update_meta(mid, pid=os.getpid(), status="starting", mode=args.mode,
                   started_at=started.isoformat(timespec="seconds"))

    def on_term(*_):
        STOP.set()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    utterances: queue.Queue = queue.Queue()
    t0 = time.time()
    if args.test_input:
        sources = []
        for spec in args.test_input:
            label, path = spec.split("=", 1)
            sources.append(Source(label, "file", utterances, t0, test_file=path))
    elif args.mode == "call":
        sources = [Source("me", "mic", utterances, t0), Source("remote", "monitor", utterances, t0)]
    else:
        sources = [Source("room", "mic", utterances, t0)]

    try:
        for s in sources:
            s.start()      # start capturing right away; audio queues while the model loads
    except Exception as e:
        ms.update_meta(mid, status="failed", error=str(e))
        raise

    ms.update_meta(mid, status="loading_model")
    try:
        model, device = load_model()
    except Exception as e:
        ms.update_meta(mid, status="failed", error=f"Could not load speech model: {e}")
        for s in sources:
            s.stop()
        raise
    ms.update_meta(mid, status="recording", device=device,
                   model=os.environ.get("LIVE_MEETING_MODEL", "small.en"))

    writer = TranscriptWriter(mid, started)
    last_text: dict[str, str] = {}

    def sources_done():
        return all(not s.thread.is_alive() for s in sources)

    while True:
        if STOP.is_set():
            for s in sources:
                s.stop()
        try:
            src, offset, audio = utterances.get(timeout=0.5)
        except queue.Empty:
            if sources_done():
                break
            errs = [s.error for s in sources if s.error]
            if errs:
                ms.update_meta(mid, error="; ".join(errs))
            continue
        try:
            text = transcribe(model, audio, last_text.get(src))
        except Exception as e:
            print(f"transcribe failed: {e}", file=sys.stderr, flush=True)
            ms.update_meta(mid, error=f"transcribe failed: {e}")
            continue
        if text:
            last_text[src] = text[-200:]
            writer.write(src, offset, text)

    errs = [s.error for s in sources if s.error]
    final = "stopped" if STOP.is_set() or not errs else "failed"
    ms.update_meta(mid, status=final, stopped_at=datetime.now().isoformat(timespec="seconds"),
                   **({"error": "; ".join(errs)} if errs else {}))
    cur = ms.read_json(ms.data_dir() / "current.json")
    if cur and cur.get("id") == mid:
        ms.set_active(None)


if __name__ == "__main__":
    main()
