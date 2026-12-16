"""Unit tests for SSD Target + Draft XPlane and timing profile merging."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp

from sgl_jax.srt.speculative.standalone_profile_merge import (
    _get_xspace_class,
    merge_ssd_profiles,
    merge_timing_to_chrome_trace,
    merge_xplane_bytes,
)


def _build_synthetic_xspace(
    tpu_indices: list[int],
    host_line_name: str,
    event_name: str,
    ref_stat_name: str,
    ref_stat_value: str,
    timestamp_ns: int,
    include_custom_call: bool = False,
) -> bytes:
    xspace_cls = _get_xspace_class()
    space = xspace_cls()

    for idx in tpu_indices:
        p = space.planes.add()
        p.id = idx + 1
        p.name = f"/device:TPU:{idx}"
        em = p.event_metadata[1]
        em.id = 1
        em.name = f"{event_name}_tpu{idx}"
        line = p.lines.add()
        line.id = 1
        line.name = "XLA Modules"
        line.timestamp_ns = timestamp_ns
        ev = line.events.add()
        ev.metadata_id = 1
        ev.offset_ps = 1000
        ev.duration_ps = 5000

        if include_custom_call:
            cc = space.planes.add()
            cc.id = 100 + idx
            cc.name = f"/device:TPU:{idx} Custom Call"

    host = space.planes.add()
    host.id = 50
    host.name = "/host:CPU"
    em = host.event_metadata[1]
    em.id = 1
    em.name = event_name
    em.child_id.append(2)
    em2 = host.event_metadata[2]
    em2.id = 2
    em2.name = f"{event_name}_child"

    sm1 = host.stat_metadata[1]
    sm1.id = 1
    sm1.name = ref_stat_name
    sm2 = host.stat_metadata[2]
    sm2.id = 2
    sm2.name = ref_stat_value

    line = host.lines.add()
    line.id = 10
    line.display_id = 10
    line.name = host_line_name
    line.display_name = host_line_name
    line.timestamp_ns = timestamp_ns
    ev = line.events.add()
    ev.metadata_id = 1
    ev.offset_ps = 2000
    ev.duration_ps = 3000
    st = ev.stats.add()
    st.metadata_id = 1
    st.ref_value = 2

    te = space.planes.add()
    te.id = 99
    te.name = "Task Environment"

    return space.SerializeToString()


def test_merge_xplane_synthetic_tpu_and_host_remap():
    target_bytes = _build_synthetic_xspace(
        tpu_indices=[0, 1, 2, 3],
        host_line_name="MainThread",
        event_name="target_verify",
        ref_stat_name="hlo_module",
        ref_stat_value="target_mod",
        timestamp_ns=1_700_000_000_000_000_000,
    )
    draft_bytes = _build_synthetic_xspace(
        tpu_indices=[0],
        host_line_name="DraftLoop",
        event_name="draft_speculate",
        ref_stat_name="hlo_module",
        ref_stat_value="draft_mod",
        timestamp_ns=1_700_000_000_001_000_000,
        include_custom_call=True,
    )

    merged_bytes = merge_xplane_bytes(target_bytes, draft_bytes, draft_device_indexes=[6])
    xspace_cls = _get_xspace_class()
    merged = xspace_cls()
    merged.ParseFromString(merged_bytes)

    plane_names = [p.name for p in merged.planes]
    assert "/device:TPU:0" in plane_names
    assert "/device:TPU:3" in plane_names
    assert "/device:TPU:6" in plane_names
    assert "/device:TPU:6 Custom Call" in plane_names
    assert plane_names.count("/host:CPU") == 1
    assert plane_names.count("Task Environment") == 1

    # Plane IDs must be unique across all planes.
    plane_ids = [p.id for p in merged.planes]
    assert len(plane_ids) == len(set(plane_ids))

    # Host plane should contain both Target and [Draft] lines with intact metadata & ref_value.
    host_plane = next(p for p in merged.planes if p.name == "/host:CPU")
    assert len(host_plane.lines) == 2
    line_names = [line.name for line in host_plane.lines]
    assert "MainThread" in line_names
    assert "[Draft] DraftLoop" in line_names
    assert host_plane.lines[0].id != host_plane.lines[1].id

    draft_line = next(line for line in host_plane.lines if line.name == "[Draft] DraftLoop")
    assert draft_line.timestamp_ns == 1_700_000_000_001_000_000
    ev = draft_line.events[0]
    ev_meta = host_plane.event_metadata[ev.metadata_id]
    assert ev_meta.name == "draft_speculate"
    assert len(ev_meta.child_id) == 1
    assert host_plane.event_metadata[ev_meta.child_id[0]].name == "draft_speculate_child"

    st = ev.stats[0]
    assert host_plane.stat_metadata[st.metadata_id].name == "hlo_module"
    assert host_plane.stat_metadata[st.ref_value].name == "draft_mod"


def test_merge_real_jax_profiler_traces_and_timing(tmp_path: Path):
    target_dir = tmp_path / "profile"
    draft_dir = tmp_path / "profile-draft"
    merged_dir = tmp_path / "profile-merged"

    with jax.profiler.trace(str(target_dir)):
        x = jnp.ones((8, 8))
        with jax.profiler.TraceAnnotation("ssd_target_marker"):
            (x @ x).block_until_ready()

    with jax.profiler.trace(str(draft_dir)):
        y = jnp.ones((8, 8))
        with jax.profiler.TraceAnnotation("ssd_draft_marker"):
            (y @ y).block_until_ready()

    (draft_dir / "timing-target.json").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "name": "target.execute_verify",
                        "t_ns": 1000_000,
                        "end_ns": 8850_000,
                        "tid": 11,
                        "thread": "TargetMain",
                        "args": {"round_id": 1},
                    }
                ]
            }
        )
    )
    (draft_dir / "timing-draft.json").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "name": "draft.execute_step",
                        "t_ns": 1200_000,
                        "end_ns": 4500_000,
                        "tid": 22,
                        "thread": "DraftWorker",
                        "args": {"round_id": 2},
                    },
                    {
                        "name": "draft.publish",
                        "t_ns": 4600_000,
                        "tid": 22,
                        "thread": "DraftWorker",
                        "args": {},
                    },
                ]
            }
        )
    )

    merged_path = merge_ssd_profiles(target_dir, draft_dir, merged_dir, draft_device_indexes=[6])
    assert merged_path is not None
    assert merged_path.exists()

    xspace_cls = _get_xspace_class()
    merged = xspace_cls()
    merged.ParseFromString(merged_path.read_bytes())

    host_plane = next(p for p in merged.planes if p.name == "/host:CPU")
    event_names = {m.name for m in host_plane.event_metadata.values()}
    assert "ssd_target_marker" in event_names
    assert "ssd_draft_marker" in event_names
    assert any(line.name.startswith("[Draft] ") for line in host_plane.lines)

    timing_trace_path = merged_dir / "merged_timing_trace.json"
    assert timing_trace_path.exists()
    trace = json.loads(timing_trace_path.read_text())
    events = trace["traceEvents"]
    names = {e["name"] for e in events}
    assert "target.execute_verify" in names
    assert "draft.execute_step" in names
    assert "draft.publish" in names


def test_merge_timing_missing_returns_none(tmp_path: Path):
    assert (
        merge_timing_to_chrome_trace(
            tmp_path / "missing1.json",
            tmp_path / "missing2.json",
            tmp_path / "out.json",
        )
        is None
    )
