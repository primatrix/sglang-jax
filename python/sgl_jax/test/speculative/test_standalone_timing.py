import json
import threading
import time

from sgl_jax.srt.speculative import standalone_timing as timing


def test_timing_is_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("SGLANG_SSD_TIMING", raising=False)
    timing.start(str(tmp_path), "target")
    with timing.span("disabled"):
        timing.event("disabled")
    timing.stop()
    assert not list(tmp_path.iterdir())


def test_timing_records_shared_clock_and_threads(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_SSD_TIMING", "1")
    before = time.monotonic_ns()
    timing.start(str(tmp_path), "draft")
    thread = threading.Thread(target=lambda: timing.event("received", round_id=7))
    thread.start()
    thread.join()
    with timing.span("collect", rows=[{"round_id": 7, "node": 12}]):
        pass
    timing.stop()
    payload = json.loads((tmp_path / "timing-draft.json").read_text())
    events = payload["events"]
    assert payload["dropped_events"] == 0
    assert [e["name"] for e in events] == ["clock_anchor", "received", "collect"]
    assert all(before <= e["t_ns"] <= time.monotonic_ns() for e in events)
    assert events[1]["tid"] != events[2]["tid"]
    assert events[2]["end_ns"] >= events[2]["t_ns"]
    timing.event("after_stop")
    assert len(timing._events) == 3


def test_timing_reports_overflow(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_SSD_TIMING", "1")
    monkeypatch.setattr(timing, "_limit", 2)
    timing.start(str(tmp_path), "draft")
    for _ in range(5):
        timing.event("sample")
    timing.stop()
    payload = json.loads((tmp_path / "timing-draft.json").read_text())
    assert len(payload["events"]) == 2
    assert payload["dropped_events"] == 4
