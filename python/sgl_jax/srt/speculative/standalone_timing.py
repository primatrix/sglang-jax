"""Opt-in, bounded host timeline for a single-host SSD profile window.

monotonic_ns is shared by processes on the same host. These are HOST events:
submit-to-collect includes queueing and observation delay, not device compute.
Use XPlane for actual device execution. No synchronization or I/O is added to
model steps; JSON is written only after capture stops.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

_enabled = False
_events: list[dict] = []
_limit = 100000
_dropped = 0
_role = ""
_path: Path | None = None
_lock = threading.Lock()


def enabled() -> bool:
    return _enabled


def identity(key, round_id: int) -> dict:
    return {
        "rid": getattr(key, "rid", str(key)),
        "client_id": getattr(key, "client_id", ""),
        "generation": getattr(key, "generation", 0),
        "round_id": round_id,
    }


def start(output_dir: str, role: str) -> None:
    global _enabled, _events, _dropped, _path, _role
    if os.getenv("SGLANG_SSD_TIMING", "0") != "1":
        return
    with _lock:
        _events = []
        _dropped = 0
        _role = role
        _path = Path(output_dir) / f"timing-{role}.json"
        _enabled = True
    event("clock_anchor", wall_ns=time.time_ns())


def _append(name: str, start_ns: int, fields: dict, end_ns: int | None = None) -> None:
    global _dropped
    record = {
        "name": name,
        "t_ns": start_ns,
        "pid": os.getpid(),
        "tid": threading.get_ident(),
        "thread": threading.current_thread().name,
        "args": fields,
    }
    if end_ns is not None:
        record["end_ns"] = end_ns
    with _lock:
        if not _enabled:
            return
        if len(_events) < _limit:
            _events.append(record)
        else:
            _dropped += 1


def event(name: str, **fields) -> None:
    if _enabled:
        _append(name, time.monotonic_ns(), fields)


@contextmanager
def _span(name: str, fields: dict):
    started = time.monotonic_ns()
    try:
        yield
    finally:
        _append(name, started, fields, time.monotonic_ns())


def span(name: str, **fields):
    return _span(name, fields) if _enabled else nullcontext()


def stop() -> None:
    global _enabled
    with _lock:
        if not _enabled:
            return
        _enabled = False
        payload = {
            "schema_version": 1,
            "role": _role,
            "clock": "time.monotonic_ns; same host only",
            "host": os.uname().nodename,
            "dropped_events": _dropped,
            "events": sorted(_events, key=lambda e: e["t_ns"]),
        }
        path = _path
    assert path is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
