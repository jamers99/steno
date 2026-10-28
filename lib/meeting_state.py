"""Shared, stdlib-only helpers for the live-meeting plugin.

Used by the MCP server, the recorder and the prompt hook, so it must not
import anything outside the standard library.

Layout on disk ($XDG_DATA_HOME/live-meeting, default ~/.local/share/live-meeting):

    current.json                 -> {"id": "<meeting id>"} while a meeting is active
    meetings/<id>/meta.json      -> title, mode, started/stopped, recorder pid, status
    meetings/<id>/transcript.jsonl  one utterance per line
    meetings/<id>/cursor.json    -> {"line": N}  lines already handed to Claude
    meetings/<id>/recorder.log
"""

from __future__ import annotations

import json
import os
import re
import signal
import time
from datetime import datetime
from pathlib import Path

SOURCE_LABELS = {"me": "Me", "remote": "Remote", "room": "Room"}


def data_dir() -> Path:
    base = os.environ.get("LIVE_MEETING_HOME")
    if base:
        root = Path(base)
    else:
        xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        root = Path(xdg) / "live-meeting"
    (root / "meetings").mkdir(parents=True, exist_ok=True)
    return root


def meetings_dir() -> Path:
    return data_dir() / "meetings"


def meeting_dir(meeting_id: str) -> Path:
    return meetings_dir() / meeting_id


def new_meeting_id(title: str | None) -> str:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", (title or "").lower()).strip("-")[:40]
    return f"{stamp}_{slug}" if slug else stamp


# ---------- json helpers ----------

def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def update_meta(meeting_id: str, **fields) -> dict:
    path = meeting_dir(meeting_id) / "meta.json"
    meta = read_json(path, {}) or {}
    meta.update(fields)
    write_json(path, meta)
    return meta


def get_meta(meeting_id: str) -> dict:
    return read_json(meeting_dir(meeting_id) / "meta.json", {}) or {}


# ---------- active meeting ----------

def pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True
    return True


def active_meeting_id() -> str | None:
    """Id of the meeting currently recording, or None.

    Clears a stale pointer if the recorder died without cleaning up.
    """
    cur = read_json(data_dir() / "current.json")
    if not cur or not cur.get("id"):
        return None
    mid = cur["id"]
    meta = get_meta(mid)
    if meta.get("status") in ("stopped", "failed"):
        return None
    pid = meta.get("pid")
    # A meeting that was just launched may not have written its pid yet.
    if pid is None and time.time() - meta.get("launched_at", 0) < 30:
        return mid
    if not pid_alive(pid):
        update_meta(mid, status="failed" if meta.get("status") != "stopped" else "stopped")
        return None
    return mid


def set_active(meeting_id: str | None) -> None:
    path = data_dir() / "current.json"
    if meeting_id is None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    else:
        write_json(path, {"id": meeting_id})


def latest_meeting_id() -> str | None:
    ids = sorted(p.name for p in meetings_dir().iterdir() if p.is_dir())
    return ids[-1] if ids else None


def stop_recorder(meeting_id: str, timeout: float = 60.0) -> bool:
    """Ask the recorder to stop and wait for it to flush its last segments."""
    meta = get_meta(meeting_id)
    pid = meta.get("pid")
    if pid_alive(pid):
        try:
            os.kill(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.time() + timeout
        while time.time() < deadline and pid_alive(pid):
            time.sleep(0.25)
        if pid_alive(pid):
            try:
                os.kill(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
    meta = get_meta(meeting_id)
    if meta.get("status") != "stopped":
        update_meta(meeting_id, status="stopped", stopped_at=datetime.now().isoformat(timespec="seconds"))
    cur = read_json(data_dir() / "current.json")
    if cur and cur.get("id") == meeting_id:
        set_active(None)
    return True


# ---------- transcript ----------

def read_lines(meeting_id: str) -> list[dict]:
    path = meeting_dir(meeting_id) / "transcript.jsonl"
    out = []
    try:
        with path.open() as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    out.append(json.loads(raw))
                except json.JSONDecodeError:
                    # a line still being written; stop here and pick it up next time
                    break
    except FileNotFoundError:
        pass
    return out


MERGE_GAP_SEC = 1.5


def merge_lines(lines: list[dict]) -> list[dict]:
    """Join consecutive lines from the same speaker split by a short pause."""
    out: list[dict] = []
    for ln in lines:
        prev = out[-1] if out else None
        if (prev and prev.get("src") == ln.get("src") and "end" in prev
                and ln.get("offset", 0.0) - prev["end"] <= MERGE_GAP_SEC):
            prev["text"] = f"{prev['text'].rstrip()} {ln.get('text', '').strip()}"
            prev["end"] = ln.get("end", ln.get("offset", prev["end"]))
        else:
            out.append(dict(ln))
    return out


def format_lines(lines: list[dict]) -> str:
    rows = []
    for ln in merge_lines(lines):
        stamp = ln.get("clock") or ""
        who = SOURCE_LABELS.get(ln.get("src", ""), ln.get("src", "?"))
        rows.append(f"[{stamp}] {who}: {ln.get('text', '').strip()}")
    return "\n".join(rows)


def take_new_lines(meeting_id: str) -> list[dict]:
    """Return transcript lines Claude hasn't seen yet and advance the shared cursor."""
    cursor_path = meeting_dir(meeting_id) / "cursor.json"
    seen = (read_json(cursor_path, {}) or {}).get("line", 0)
    lines = read_lines(meeting_id)
    new = lines[seen:]
    if new:
        write_json(cursor_path, {"line": len(lines)})
    return new


def lines_since_minutes(meeting_id: str, minutes: float | None) -> list[dict]:
    lines = read_lines(meeting_id)
    if not minutes or not lines:
        return lines
    last = lines[-1].get("offset", 0.0)
    return [ln for ln in lines if ln.get("offset", 0.0) >= last - minutes * 60]
