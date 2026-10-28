# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "faster-whisper>=1.1",
#   "numpy>=1.24",
# ]
# ///
"""Live meeting recorder.

Captures the microphone (and, outside room mode, whatever is playing through
the speakers/headphones) via PipeWire, cuts the audio into utterances with the
Silero voice activity detector, transcribes each one locally with
faster-whisper and appends it to the meeting's transcript.jsonl.

Runs as a detached background process started by the MCP server, so it keeps
going if Claude restarts its tools. SIGTERM stops it cleanly: in-flight speech
is flushed and transcribed before exit.

Modes:
    auto  mic + speaker audio; lines are "me"/"remote" while a call app holds the
          mic, "room" otherwise (speaker audio is ignored outside a call)
    call  always mic ("me") + speaker audio ("remote")
    room  mic only ("room")

Environment overrides:
    LIVE_MEETING_MODEL     whisper model (default: large-v3-turbo on GPU, small.en on CPU)
    LIVE_MEETING_LANGUAGE  language code (default: en)
    LIVE_MEETING_VOCAB     comma-separated names/terms to bias recognition towards
    LIVE_MEETING_MIC       PulseAudio/PipeWire source name for the mic
    LIVE_MEETING_MONITOR   source name for speaker output (default: default sink's monitor)
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import warnings
import wave
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
import meeting_state as ms  # noqa: E402

RATE = 16000
VAD_CHUNK = 512               # Silero works on 32 ms chunks
FRAME = VAD_CHUNK * 3         # 96 ms frames
FRAME_SEC = FRAME / RATE
PRE_ROLL_FRAMES = 3           # keep ~300 ms before speech starts
END_SILENCE_FRAMES = 6        # ~600 ms of non-speech ends an utterance
MAX_SEGMENT_FRAMES = int(20 / FRAME_SEC)   # force a cut every 20 s of continuous talk
MIN_SPEECH_FRAMES = 3         # ignore blips shorter than ~300 ms
SPEECH_START = 0.5            # VAD probability that starts an utterance
SPEECH_KEEP = 0.35            # ...and that keeps one going
MIN_RMS = 0.006               # energy fallback: absolute floor for "this is speech"
CALL_POLL_SEC = 3

# Our own capture processes, which hold the mic but aren't a call.
OWN_CAPTURE = {"parec", "pacat", "pw-record", "pw-cat", "pw-loopback"}

STOP = threading.Event()


def quiet_hf():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", module="huggingface_hub")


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


# ---------------------------------------------------------------- speech detection

class SileroVad:
    """Streaming wrapper around the Silero model bundled with faster-whisper."""

    CONTEXT = 64

    def __init__(self, session):
        self.session = session
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros(self.CONTEXT, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> float:
        best = 0.0
        for i in range(0, len(x), VAD_CHUNK):
            chunk = x[i:i + VAD_CHUNK]
            inp = np.concatenate([self.context, chunk])[None, :]
            out, self.h, self.c = self.session.run(None, {"input": inp, "h": self.h, "c": self.c})
            self.context = chunk[-self.CONTEXT:]
            best = max(best, float(np.max(out)))
        return best


class EnergyVad:
    """Fallback when Silero can't load: loud-enough-above-background means speech."""

    def __init__(self):
        self.floor = None

    def __call__(self, x: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
        if self.floor is None:
            self.floor = rms
        speech = rms > max(MIN_RMS, self.floor * 3.0)
        if not speech and rms < self.floor * 4:
            self.floor = 0.95 * self.floor + 0.05 * rms
        return 1.0 if speech else 0.0


def load_vad_session():
    try:
        from faster_whisper.vad import get_vad_model
        return get_vad_model().session
    except Exception as e:
        print(f"Silero VAD unavailable, using energy detection: {e}", file=sys.stderr, flush=True)
        return None


class Source:
    """One audio stream (mic or speaker monitor) feeding the utterance queue."""

    def __init__(self, kind: str, out: queue.Queue, vad_session, label: str | None = None,
                 test_file: str | None = None):
        self.kind, self.out, self.label = kind, out, label
        self.vad = SileroVad(vad_session) if vad_session is not None else EnergyVad()
        self.test_file = test_file
        self.proc: subprocess.Popen | None = None
        self.thread = threading.Thread(target=self._run, name=f"src-{label or kind}", daemon=True)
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
                    time.sleep(FRAME_SEC / float(os.environ.get("LIVE_MEETING_TEST_SPEED", "1")))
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
            self.error = f"{self.label or self.kind}: {e}"
            traceback.print_exc()
        if self.proc and self.proc.poll() not in (None, 0) and not STOP.is_set():
            err = (self.proc.stderr.read() or b"").decode(errors="replace").strip()
            self.error = f"{self.label or self.kind} capture exited: {err or self.proc.returncode}"
            print(self.error, file=sys.stderr, flush=True)

    # --- utterance segmentation

    def _segment(self):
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
                self.out.put((self, seg_start_frame * FRAME_SEC, audio))
            seg, speech_frames, silence = [], 0, 0

        for data in self._frames():
            x = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            p = self.vad(x)

            if seg:
                seg.append(x)
                if p > SPEECH_KEEP:
                    speech_frames += 1
                    silence = 0
                else:
                    silence += 1
                if silence >= END_SILENCE_FRAMES or len(seg) >= MAX_SEGMENT_FRAMES:
                    flush()
            elif p > SPEECH_START:
                seg = pre + [x]
                seg_start_frame = frame_idx - len(pre)
                speech_frames, silence = 1, 0
                pre = []
            else:
                pre.append(x)
                if len(pre) > PRE_ROLL_FRAMES:
                    pre.pop(0)
            frame_idx += 1
        flush()


# ---------------------------------------------------------------- call detection

def mic_users() -> list[str] | None:
    """Apps (other than our own capture) currently recording from an input, or None if unknown."""
    if not shutil.which("pactl"):
        return None
    try:
        out = subprocess.run(["pactl", "list", "source-outputs"], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    apps = []
    for block in out.split("Source Output #")[1:]:
        props = dict(re.findall(r'^\s*([\w.]+) = "(.*)"$', block, re.M))
        binary = props.get("application.process.binary", "")
        name = props.get("application.name", binary)
        if binary in OWN_CAPTURE or name in OWN_CAPTURE:
            continue
        # The monitor of a sink isn't a mic; e.g. screen recorders.
        if re.search(r"^\s*Source: .*\.monitor$", block, re.M):
            continue
        apps.append(name or "unknown app")
    return apps


class CallDetector:
    """In auto mode: are we on a call? Yes while some other app is using the mic."""

    def __init__(self, meeting_id: str):
        self.mid = meeting_id
        self.in_call = False
        self.app: str | None = None
        self.thread = threading.Thread(target=self._run, name="call-detector", daemon=True)

    def start(self):
        self._poll()
        self.thread.start()

    def _poll(self):
        apps = mic_users()
        in_call = True if apps is None else bool(apps)   # can't tell: behave like call mode
        app = apps[0] if apps else None
        if (in_call, app) != (self.in_call, self.app) or not self.thread.is_alive():
            self.in_call, self.app = in_call, app
            ms.update_meta(self.mid, in_call=in_call, call_app=app)

    def _run(self):
        while not STOP.wait(CALL_POLL_SEC):
            self._poll()


# ---------------------------------------------------------------- transcription

def preload_cuda_libs():
    """Load the pip-installed cuBLAS/cuDNN so CTranslate2 finds them by soname.

    They live in site-packages/nvidia/*/lib, which isn't on the loader path.
    The MCP server only installs them when an NVIDIA GPU is present.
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


def model_name(device: str) -> str:
    return os.environ.get("LIVE_MEETING_MODEL") or ("large-v3-turbo" if device == "cuda" else "small.en")


def load_cpu_model():
    from faster_whisper import WhisperModel
    threads = max(1, (os.cpu_count() or 4) - 1)
    name = model_name("cpu")
    return WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=threads), "cpu", name


def load_model():
    from faster_whisper import WhisperModel
    name = model_name("cuda")
    try:
        model = WhisperModel(name, device="cuda", compute_type="float16")
        # CUDA libs like cuBLAS are only loaded on the first decode, so the
        # constructor can succeed on a machine that can't actually run on the GPU.
        list(model.transcribe(np.zeros(RATE, dtype=np.float32), language="en")[0])
        return model, "cuda", name
    except Exception as e:
        print(f"CUDA unavailable, using CPU: {e}", file=sys.stderr, flush=True)
        return load_cpu_model()


HALLUCINATIONS = {
    "thank you.", "thanks for watching!", "thank you for watching.", "you", "bye.",
    "thanks for watching.", "subtitles by the amara.org community",
}


def vocabulary(meeting_id: str) -> str:
    """Names and terms to bias recognition: per meeting, env, and ~/.local/share/live-meeting/vocabulary.txt."""
    terms: list[str] = []
    sources = [ms.get_meta(meeting_id).get("vocabulary") or "", os.environ.get("LIVE_MEETING_VOCAB", "")]
    try:
        sources.append((ms.data_dir() / "vocabulary.txt").read_text())
    except FileNotFoundError:
        pass
    for src in sources:
        for t in re.split(r"[,\n]", src):
            t = t.strip()
            if t and t not in terms:
                terms.append(t)
    return ", ".join(terms)[:600]


class Transcriber:
    def __init__(self, meeting_id: str):
        self.mid = meeting_id
        self.model, self.device, self.name = load_model()
        vocab = vocabulary(meeting_id)
        self.vocab_prompt = f"Names and terms: {vocab}." if vocab else ""

    def __call__(self, audio: np.ndarray, previous: str | None) -> str:
        try:
            return self._transcribe(audio, previous)
        except Exception as e:
            if self.device != "cuda":
                raise
            # A GPU that passed the warm-up can still fail later (driver reset, out of memory).
            print(f"GPU transcription failed, switching to CPU: {e}", file=sys.stderr, flush=True)
            self.model, self.device, self.name = load_cpu_model()
            ms.update_meta(self.mid, device=self.device, model=self.name)
            return self._transcribe(audio, previous)

    def _transcribe(self, audio: np.ndarray, previous: str | None) -> str:
        lang = os.environ.get("LIVE_MEETING_LANGUAGE", "en") or None
        prompt = " ".join(p for p in (self.vocab_prompt, previous or "") if p)
        segments, _ = self.model.transcribe(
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

    def write(self, src: str, offset: float, end: float, text: str):
        if src == "remote":
            self.recent_remote = [(o, t) for o, t in self.recent_remote if offset - o < 30]
            self.recent_remote.append((offset, text))
        elif self.is_echo(src, offset, text):
            return
        clock = (self.started + timedelta(seconds=offset)).strftime("%H:%M:%S")
        line = {"offset": round(offset, 1), "end": round(end, 1), "clock": clock, "src": src, "text": text}
        with self.path.open("a") as f:
            f.write(json.dumps(line) + "\n")
            f.flush()


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meeting-id", required=True)
    ap.add_argument("--mode", choices=["auto", "call", "room"], default="auto")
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

    quiet_hf()
    preload_cuda_libs()          # before faster_whisper pulls in CTranslate2
    vad_session = load_vad_session()

    utterances: queue.Queue = queue.Queue()
    if args.test_input:
        sources = []
        for spec in args.test_input:
            label, path = spec.split("=", 1)
            sources.append(Source("file", utterances, vad_session, label=label, test_file=path))
    elif args.mode == "room":
        sources = [Source("mic", utterances, vad_session)]
    else:
        sources = [Source("mic", utterances, vad_session), Source("monitor", utterances, vad_session)]

    detector = CallDetector(mid) if args.mode == "auto" and not args.test_input else None

    try:
        if detector:
            detector.start()
        for s in sources:
            s.start()      # start capturing right away; audio queues while the model loads
    except Exception as e:
        ms.update_meta(mid, status="failed", error=str(e))
        raise

    ms.update_meta(mid, status="loading_model")
    try:
        transcriber = Transcriber(mid)
    except Exception as e:
        ms.update_meta(mid, status="failed", error=f"Could not load speech model: {e}")
        for s in sources:
            s.stop()
        raise
    ms.update_meta(mid, status="recording", device=transcriber.device, model=transcriber.name)

    def label_for(src: Source) -> str | None:
        """Transcript label for an utterance, or None to skip it."""
        if src.label:
            return src.label
        if args.mode == "room":
            return "room"
        in_call = args.mode == "call" or detector.in_call
        if src.kind == "mic":
            return "me" if in_call else "room"
        return "remote" if in_call else None   # speaker audio outside a call is music, videos...

    writer = TranscriptWriter(mid, started)
    last_text: dict[str, str] = {}
    stats = {"heard": 0, "transcribed": 0, "failed": 0}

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
        label = label_for(src)
        if label is None:
            continue
        stats["heard"] += 1
        try:
            text = transcriber(audio, last_text.get(label))
            stats["transcribed"] += 1
        except Exception as e:
            print(f"transcribe failed: {e}", file=sys.stderr, flush=True)
            stats["failed"] += 1
            ms.update_meta(mid, error=f"transcribe failed: {e}", **stats)
            continue
        ms.update_meta(mid, **stats)
        if text:
            last_text[label] = text[-200:]
            writer.write(label, offset, offset + len(audio) / RATE, text)

    errs = [s.error for s in sources if s.error]
    final = "stopped" if STOP.is_set() or not errs else "failed"
    ms.update_meta(mid, status=final, stopped_at=datetime.now().isoformat(timespec="seconds"),
                   **({"error": "; ".join(errs)} if errs else {}))
    cur = ms.read_json(ms.data_dir() / "current.json")
    if cur and cur.get("id") == mid:
        ms.set_active(None)


if __name__ == "__main__":
    main()
