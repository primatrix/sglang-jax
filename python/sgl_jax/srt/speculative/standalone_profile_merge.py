"""Merge separate Target and Draft XPlane (.xplane.pb) and timing profiles.

In SSD mode, Target (e.g. TPU 0..3) and Draft (e.g. TPU 6) run in separate
processes on the same host, so ``jax.profiler.start_trace`` writes two separate
``XSpace`` protobufs. Because both processes share the host clock, merging
Draft's device planes (renamed to their physical TPU indices) and Draft's
``/host:CPU`` lines into Target's ``XSpace`` yields a single unified XProf
timeline showing Target verify and Draft speculation side-by-side.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

logger = logging.getLogger(__name__)

_TPU_PLANE_RE = re.compile(r"^(/device:TPU:)(\d+)(.*)$")
_XSPACE_CLS = None


def _get_xspace_class():
    """Build a minimal XSpace protobuf class matching tsl/profiler/protobuf/xplane.proto.

    Uses ``google.protobuf`` directly so merging works without ``tensorflow`` or
    ``xprof`` installed. Any fields not explicitly listed are preserved verbatim
    by protobuf's unknown-field handling.
    """
    global _XSPACE_CLS
    if _XSPACE_CLS is not None:
        return _XSPACE_CLS

    fdp = descriptor_pb2.FileDescriptorProto()
    fdp.name = "sgl_jax_ssd_xplane.proto"
    fdp.package = "tensorflow.profiler"
    fdp.syntax = "proto3"

    F = descriptor_pb2.FieldDescriptorProto

    def _add_field(
        msg,
        name: str,
        number: int,
        field_type: int,
        label: int = F.LABEL_OPTIONAL,
        type_name: str | None = None,
        oneof_index: int | None = None,
    ):
        f = msg.field.add()
        f.name = name
        f.number = number
        f.type = field_type
        f.label = label
        if type_name is not None:
            f.type_name = type_name
        if oneof_index is not None:
            f.oneof_index = oneof_index
        return f

    # XStat
    xstat = fdp.message_type.add()
    xstat.name = "XStat"
    xstat.oneof_decl.add().name = "value"
    _add_field(xstat, "metadata_id", 1, F.TYPE_INT64)
    _add_field(xstat, "double_value", 2, F.TYPE_DOUBLE, oneof_index=0)
    _add_field(xstat, "uint64_value", 3, F.TYPE_UINT64, oneof_index=0)
    _add_field(xstat, "int64_value", 4, F.TYPE_INT64, oneof_index=0)
    _add_field(xstat, "str_value", 5, F.TYPE_STRING, oneof_index=0)
    _add_field(xstat, "bytes_value", 6, F.TYPE_BYTES, oneof_index=0)
    _add_field(xstat, "ref_value", 7, F.TYPE_UINT64, oneof_index=0)

    # XEvent
    xevent = fdp.message_type.add()
    xevent.name = "XEvent"
    xevent.oneof_decl.add().name = "data"
    _add_field(xevent, "metadata_id", 1, F.TYPE_INT64)
    _add_field(xevent, "offset_ps", 2, F.TYPE_INT64, oneof_index=0)
    _add_field(xevent, "num_occurrences", 5, F.TYPE_INT64, oneof_index=0)
    _add_field(xevent, "duration_ps", 3, F.TYPE_INT64)
    _add_field(xevent, "stats", 4, F.TYPE_MESSAGE, F.LABEL_REPEATED, ".tensorflow.profiler.XStat")

    # XEventMetadata
    xevent_meta = fdp.message_type.add()
    xevent_meta.name = "XEventMetadata"
    _add_field(xevent_meta, "id", 1, F.TYPE_INT64)
    _add_field(xevent_meta, "name", 2, F.TYPE_STRING)
    _add_field(xevent_meta, "metadata", 3, F.TYPE_BYTES)
    _add_field(xevent_meta, "display_name", 4, F.TYPE_STRING)
    _add_field(
        xevent_meta, "stats", 5, F.TYPE_MESSAGE, F.LABEL_REPEATED, ".tensorflow.profiler.XStat"
    )
    _add_field(xevent_meta, "child_id", 6, F.TYPE_INT64, F.LABEL_REPEATED)

    # XStatMetadata
    xstat_meta = fdp.message_type.add()
    xstat_meta.name = "XStatMetadata"
    _add_field(xstat_meta, "id", 1, F.TYPE_INT64)
    _add_field(xstat_meta, "name", 2, F.TYPE_STRING)
    _add_field(xstat_meta, "description", 3, F.TYPE_STRING)

    # XLine
    xline = fdp.message_type.add()
    xline.name = "XLine"
    _add_field(xline, "id", 1, F.TYPE_INT64)
    _add_field(xline, "display_id", 10, F.TYPE_INT64)
    _add_field(xline, "name", 2, F.TYPE_STRING)
    _add_field(xline, "display_name", 11, F.TYPE_STRING)
    _add_field(xline, "timestamp_ns", 3, F.TYPE_INT64)
    _add_field(xline, "duration_ps", 9, F.TYPE_INT64)
    _add_field(xline, "events", 4, F.TYPE_MESSAGE, F.LABEL_REPEATED, ".tensorflow.profiler.XEvent")

    # XPlane
    xplane = fdp.message_type.add()
    xplane.name = "XPlane"
    _add_field(xplane, "id", 1, F.TYPE_INT64)
    _add_field(xplane, "name", 2, F.TYPE_STRING)
    _add_field(xplane, "lines", 3, F.TYPE_MESSAGE, F.LABEL_REPEATED, ".tensorflow.profiler.XLine")

    em_entry = xplane.nested_type.add()
    em_entry.name = "EventMetadataEntry"
    em_entry.options.map_entry = True
    _add_field(em_entry, "key", 1, F.TYPE_INT64)
    _add_field(
        em_entry, "value", 2, F.TYPE_MESSAGE, type_name=".tensorflow.profiler.XEventMetadata"
    )
    _add_field(
        xplane,
        "event_metadata",
        4,
        F.TYPE_MESSAGE,
        F.LABEL_REPEATED,
        ".tensorflow.profiler.XPlane.EventMetadataEntry",
    )

    sm_entry = xplane.nested_type.add()
    sm_entry.name = "StatMetadataEntry"
    sm_entry.options.map_entry = True
    _add_field(sm_entry, "key", 1, F.TYPE_INT64)
    _add_field(sm_entry, "value", 2, F.TYPE_MESSAGE, type_name=".tensorflow.profiler.XStatMetadata")
    _add_field(
        xplane,
        "stat_metadata",
        5,
        F.TYPE_MESSAGE,
        F.LABEL_REPEATED,
        ".tensorflow.profiler.XPlane.StatMetadataEntry",
    )

    _add_field(xplane, "stats", 6, F.TYPE_MESSAGE, F.LABEL_REPEATED, ".tensorflow.profiler.XStat")

    # XSpace
    xspace = fdp.message_type.add()
    xspace.name = "XSpace"
    _add_field(xspace, "planes", 1, F.TYPE_MESSAGE, F.LABEL_REPEATED, ".tensorflow.profiler.XPlane")
    _add_field(xspace, "errors", 2, F.TYPE_STRING, F.LABEL_REPEATED)
    _add_field(xspace, "warnings", 3, F.TYPE_STRING, F.LABEL_REPEATED)
    _add_field(xspace, "hostnames", 4, F.TYPE_STRING, F.LABEL_REPEATED)

    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    _XSPACE_CLS = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("tensorflow.profiler.XSpace")
    )
    return _XSPACE_CLS


def _remap_stats(stats, stat_id_offset: int) -> None:
    for stat in stats:
        if stat.metadata_id:
            stat.metadata_id += stat_id_offset
        if stat.WhichOneof("value") == "ref_value":
            stat.ref_value += stat_id_offset


def _merge_plane_into(dst_plane, src_plane, line_prefix: str = "") -> None:
    """Merge ``src_plane`` lines and metadata into ``dst_plane`` with remapped IDs."""
    event_id_offset = max(dst_plane.event_metadata.keys(), default=0) + 1
    stat_id_offset = max(dst_plane.stat_metadata.keys(), default=0) + 1
    line_id_offset = (
        max(
            (max(line.id, line.display_id) for line in dst_plane.lines),
            default=0,
        )
        + 1
    )

    for key, meta in src_plane.event_metadata.items():
        new_key = key + event_id_offset
        dst_meta = dst_plane.event_metadata[new_key]
        dst_meta.CopyFrom(meta)
        dst_meta.id = new_key
        _remap_stats(dst_meta.stats, stat_id_offset)
        if dst_meta.child_id:
            remapped_children = [cid + event_id_offset for cid in dst_meta.child_id]
            del dst_meta.child_id[:]
            dst_meta.child_id.extend(remapped_children)

    for key, meta in src_plane.stat_metadata.items():
        new_key = key + stat_id_offset
        dst_meta = dst_plane.stat_metadata[new_key]
        dst_meta.CopyFrom(meta)
        dst_meta.id = new_key

    for line in src_plane.lines:
        dst_line = dst_plane.lines.add()
        dst_line.CopyFrom(line)
        dst_line.id = line.id + line_id_offset
        if line.display_id:
            dst_line.display_id = line.display_id + line_id_offset
        if line_prefix:
            if dst_line.name and not dst_line.name.startswith(line_prefix):
                dst_line.name = f"{line_prefix}{dst_line.name}"
            if dst_line.display_name and not dst_line.display_name.startswith(line_prefix):
                dst_line.display_name = f"{line_prefix}{dst_line.display_name}"
        for ev in dst_line.events:
            if ev.metadata_id:
                ev.metadata_id += event_id_offset
            _remap_stats(ev.stats, stat_id_offset)


def merge_xplane_bytes(
    target_bytes: bytes,
    draft_bytes: bytes,
    draft_device_indexes: Sequence[int] | None = None,
) -> bytes:
    """Merge Target and Draft serialized ``XSpace`` protobufs into one ``XSpace``."""
    xspace_cls = _get_xspace_class()
    target_space = xspace_cls()
    target_space.ParseFromString(target_bytes)
    draft_space = xspace_cls()
    draft_space.ParseFromString(draft_bytes)

    target_by_name = {p.name: p for p in target_space.planes}
    used_plane_ids = {p.id for p in target_space.planes}
    next_plane_id = max(used_plane_ids, default=0) + 1

    used_tpu_indices: set[int] = set()
    for p in target_space.planes:
        m = _TPU_PLANE_RE.match(p.name)
        if m:
            used_tpu_indices.add(int(m.group(2)))

    draft_tpu_remap: dict[int, int] = {}
    draft_idx_list = list(draft_device_indexes or ())

    def _map_draft_tpu_index(local_idx: int) -> int:
        if local_idx in draft_tpu_remap:
            return draft_tpu_remap[local_idx]
        candidate = draft_idx_list[local_idx] if local_idx < len(draft_idx_list) else None
        if candidate is None or candidate in used_tpu_indices:
            candidate = max(used_tpu_indices, default=-1) + 1
        used_tpu_indices.add(candidate)
        draft_tpu_remap[local_idx] = candidate
        return candidate

    for d_plane in draft_space.planes:
        m = _TPU_PLANE_RE.match(d_plane.name)
        if m:
            prefix, idx_str, suffix = m.group(1), m.group(2), m.group(3)
            mapped_idx = _map_draft_tpu_index(int(idx_str))
            new_plane = target_space.planes.add()
            new_plane.CopyFrom(d_plane)
            new_plane.name = f"{prefix}{mapped_idx}{suffix}"
            if new_plane.id in used_plane_ids or new_plane.id == 0:
                new_plane.id = next_plane_id
                next_plane_id += 1
            used_plane_ids.add(new_plane.id)
            continue

        if d_plane.name == "Task Environment" and "Task Environment" in target_by_name:
            continue

        if d_plane.name in target_by_name:
            line_prefix = "[Draft] " if d_plane.name == "/host:CPU" else ""
            _merge_plane_into(target_by_name[d_plane.name], d_plane, line_prefix=line_prefix)
            continue

        new_plane = target_space.planes.add()
        new_plane.CopyFrom(d_plane)
        if new_plane.id in used_plane_ids or new_plane.id == 0:
            new_plane.id = next_plane_id
            next_plane_id += 1
        used_plane_ids.add(new_plane.id)
        target_by_name[new_plane.name] = new_plane

    for err in draft_space.errors:
        if err not in target_space.errors:
            target_space.errors.append(err)
    for warn in draft_space.warnings:
        if warn not in target_space.warnings:
            target_space.warnings.append(warn)
    for host in draft_space.hostnames:
        if host not in target_space.hostnames:
            target_space.hostnames.append(host)

    return target_space.SerializeToString()


def _find_latest_xplane(root: Path) -> Path | None:
    if not root.exists():
        return None
    candidates = sorted(root.rglob("*.xplane.pb"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def merge_timing_to_chrome_trace(
    target_timing_path: Path,
    draft_timing_path: Path,
    output_path: Path,
) -> Path | None:
    """Convert ``timing-target.json`` and ``timing-draft.json`` into one Perfetto JSON."""
    if not target_timing_path.exists() or not draft_timing_path.exists():
        return None
    target_events = json.loads(target_timing_path.read_text()).get("events", [])
    draft_events = json.loads(draft_timing_path.read_text()).get("events", [])
    all_ts = [e["t_ns"] for e in target_events + draft_events if "t_ns" in e]
    if not all_ts:
        return None
    base_ns = min(all_ts)

    trace_events: list[dict] = [
        {"name": "process_name", "ph": "M", "pid": 1, "args": {"name": "Target"}},
        {"name": "process_name", "ph": "M", "pid": 2, "args": {"name": "Draft"}},
    ]
    seen_threads: set[tuple[int, int]] = set()

    for pid, events in ((1, target_events), (2, draft_events)):
        for ev in events:
            t_ns = ev.get("t_ns")
            if t_ns is None:
                continue
            tid = int(ev.get("tid", 0))
            if (pid, tid) not in seen_threads:
                seen_threads.add((pid, tid))
                trace_events.append(
                    {
                        "name": "thread_name",
                        "ph": "M",
                        "pid": pid,
                        "tid": tid,
                        "args": {"name": ev.get("thread") or f"tid-{tid}"},
                    }
                )
            ts_us = (t_ns - base_ns) / 1000.0
            end_ns = ev.get("end_ns")
            if end_ns is not None:
                trace_events.append(
                    {
                        "name": ev["name"],
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": ts_us,
                        "dur": max(0.0, (end_ns - t_ns) / 1000.0),
                        "args": ev.get("args") or {},
                    }
                )
            else:
                trace_events.append(
                    {
                        "name": ev["name"],
                        "ph": "i",
                        "s": "t",
                        "pid": pid,
                        "tid": tid,
                        "ts": ts_us,
                        "args": ev.get("args") or {},
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"traceEvents": trace_events}, separators=(",", ":")))
    return output_path


def merge_ssd_profiles(
    target_profile_dir: str | Path,
    draft_profile_dir: str | Path,
    merged_profile_dir: str | Path | None = None,
    draft_device_indexes: Sequence[int] | None = None,
) -> Path | None:
    """Merge Target and Draft XPlane + timing profiles into ``<target>-merged``."""
    target_dir = Path(target_profile_dir)
    draft_dir = Path(draft_profile_dir)
    out_dir = (
        Path(merged_profile_dir) if merged_profile_dir else Path(f"{target_profile_dir}-merged")
    )

    target_xplane = _find_latest_xplane(target_dir)
    draft_xplane = _find_latest_xplane(draft_dir)
    merged_path: Path | None = None
    if target_xplane is not None and draft_xplane is not None:
        merged_bytes = merge_xplane_bytes(
            target_xplane.read_bytes(),
            draft_xplane.read_bytes(),
            draft_device_indexes=draft_device_indexes,
        )
        run_name = target_xplane.parent.name
        merged_path = out_dir / "plugins" / "profile" / run_name / "merged.xplane.pb"
        merged_path.parent.mkdir(parents=True, exist_ok=True)
        merged_path.write_bytes(merged_bytes)
        logger.info("Merged SSD XPlane trace written to: %s", merged_path)

    timing_out = merge_timing_to_chrome_trace(
        draft_dir / "timing-target.json",
        draft_dir / "timing-draft.json",
        out_dir / "merged_timing_trace.json",
    )
    if timing_out is not None:
        logger.info("Merged SSD timing trace written to: %s", timing_out)

    return merged_path
