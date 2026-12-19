"""Transport boundary between Target clients and standalone Draft engines."""

from __future__ import annotations

import contextlib
import copy
import logging
import multiprocessing as mp
import os
import queue
import threading
from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Protocol

import jax

from sgl_jax.srt.speculative.standalone_devices import (
    TPU_PROCESS_ENV,
    draft_device_environment,
)
from sgl_jax.srt.speculative.standalone_draft_process import (
    run_standalone_draft_process,
)
from sgl_jax.srt.speculative.standalone_protocol import (
    CandidateMessage,
    DiscardRequest,
    DraftCommand,
    DraftEvent,
    ErrorMessage,
    GenerateBatchRequest,
    GenerateRequest,
    OpenRequest,
    OutcomeBatchMessage,
    OutcomeMessage,
    PlanBatchRequest,
    PlanRequest,
    ProfileRequest,
    ProfileResult,
    ReadyMessage,
    RequestKey,
    ShutdownRequest,
    SnapshotMessage,
    SnapshotRequest,
    StoppedMessage,
)
from sgl_jax.utils import get_exception_traceback

if TYPE_CHECKING:
    from sgl_jax.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


class DraftTransport(Protocol):
    """Transport used by the Target-side standalone client."""

    def send(self, message: DraftCommand) -> None: ...

    def receive(self, timeout: float | None = None) -> DraftEvent: ...

    def is_alive(self) -> bool: ...

    def close(self) -> None: ...


class SerialDraftTransport:
    """Run the serial Draft engine on the Target process and mesh."""

    def __init__(
        self,
        args: ServerArgs,
        target_vocab: Mapping[str, int],
        target_architectures: Sequence[str],
        target_vocab_size: int,
    ) -> None:
        from sgl_jax.srt.speculative.standalone_draft_engine import SerialDraftEngine

        self._events: queue.Queue[DraftEvent] = queue.Queue()
        self._engine = SerialDraftEngine(
            args,
            target_vocab,
            target_architectures,
            target_vocab_size,
        )
        self._keys = {}
        self._closed = False
        self._events.put(ReadyMessage(self._engine.mode, os.getpid()))

    def send(self, message: DraftCommand) -> None:
        if self._closed:
            raise RuntimeError("Serial Draft transport is closed")
        try:
            if isinstance(message, OpenRequest):
                identity = (message.key.client_id, message.key.rid)
                previous = self._keys.get(identity)
                if previous is not None and previous != message.key:
                    self._engine.discard(previous)
                self._keys[identity] = message.key
                self._engine.open(message.key, message.prefix)
            elif isinstance(message, (GenerateRequest, GenerateBatchRequest)):
                requests = (
                    message.requests if isinstance(message, GenerateBatchRequest) else (message,)
                )
                requests = tuple(
                    req
                    for req in requests
                    if self._keys.get((req.key.client_id, req.key.rid)) == req.key
                )
                results = self._engine.generate_batch(
                    [(req.key, req.round_id, req.count) for req in requests]
                )
                for req, (candidates, failed) in zip(requests, results, strict=True):
                    self._events.put(
                        CandidateMessage(
                            req.key, req.round_id, candidates, complete=True, failed=failed
                        )
                    )
            elif isinstance(message, OutcomeMessage):
                identity = (message.key.client_id, message.key.rid)
                if self._keys.get(identity) != message.key:
                    return
                self._engine.commit(
                    message.key,
                    message.round_id,
                    message.tokens,
                    message.accepted_length,
                    message.recovery_token,
                    message.finished,
                    message.next_candidate_count,
                )
                if message.finished:
                    self._keys.pop(identity, None)
            elif isinstance(message, DiscardRequest):
                identity = (message.key.client_id, message.key.rid)
                if self._keys.get(identity) == message.key:
                    self._engine.discard(message.key)
                    self._keys.pop(identity, None)
            elif isinstance(message, SnapshotRequest):
                self._events.put(SnapshotMessage(message.ticket, self._engine.snapshot()))
            elif isinstance(message, ShutdownRequest):
                self.close()
            else:
                raise TypeError(f"Unsupported serial Draft command: {type(message).__name__}")
        except Exception:
            if isinstance(message, GenerateBatchRequest):
                detail = get_exception_traceback()
                for req in message.requests:
                    self._events.put(
                        ErrorMessage(
                            "GenerateBatchRequest", detail, key=req.key, round_id=req.round_id
                        )
                    )
                return
            self._events.put(
                ErrorMessage(
                    operation=type(message).__name__,
                    detail=get_exception_traceback(),
                    key=getattr(message, "key", None),
                    round_id=getattr(message, "round_id", None),
                )
            )

    def receive(self, timeout: float | None = None) -> DraftEvent:
        return self._events.get(timeout=timeout)

    def is_alive(self) -> bool:
        return not self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._engine.close()
        self._events.put(StoppedMessage())


class _PipeEndpoint:
    """Thread-safe Queue-compatible wrapper around a unidirectional OS Pipe."""

    def __init__(self, conn) -> None:
        self._conn = conn
        self._lock = threading.Lock()

    def __getstate__(self):
        return self._conn

    def __setstate__(self, conn) -> None:
        self._conn = conn
        self._lock = threading.Lock()

    def put(self, message) -> None:
        with self._lock:
            self._conn.send(message)

    def get(self, timeout: float | None = None):
        if timeout is not None and not self._conn.poll(timeout):
            raise queue.Empty
        try:
            return self._conn.recv()
        except EOFError as exc:
            raise queue.Empty from exc

    def close(self) -> None:
        self._conn.close()


class DraftProcessTransport:
    """One local Draft process behind low-latency unidirectional OS pipes."""

    def __init__(
        self,
        args: ServerArgs,
        target_vocab: Mapping[str, int],
        target_architectures: Sequence[str],
        target_vocab_size: int,
    ) -> None:
        context = mp.get_context("spawn")
        cmd_recv, cmd_send = context.Pipe(duplex=False)
        evt_recv, evt_send = context.Pipe(duplex=False)
        self._command_send = _PipeEndpoint(cmd_send)
        self._event_recv = _PipeEndpoint(evt_recv)
        self._process = context.Process(
            target=run_standalone_draft_process,
            args=(
                args,
                target_vocab,
                tuple(target_architectures),
                target_vocab_size,
                _PipeEndpoint(cmd_recv),
                _PipeEndpoint(evt_send),
            ),
            name="sglang::standalone_draft",
            daemon=True,
        )
        self._closed = False
        draft_environment = draft_device_environment(args)
        previous = {name: os.environ.get(name) for name in TPU_PROCESS_ENV}
        try:
            os.environ.update(draft_environment)
            self._process.start()
        finally:
            cmd_recv.close()
            evt_send.close()
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/enqueue_command")
    def send(self, message: DraftCommand) -> None:
        if not self._process.is_alive():
            raise RuntimeError(
                f"Standalone Draft process exited with code {self._process.exitcode}"
            )
        self._command_send.put(message)

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/wait_event")
    def receive(self, timeout: float | None = None) -> DraftEvent:
        return self._event_recv.get(timeout=timeout)

    def is_alive(self) -> bool:
        return self._process.is_alive()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.is_alive():
            with contextlib.suppress(OSError):
                self._command_send.put(ShutdownRequest())
            self._process.join(timeout=30)
        if self._process.is_alive():
            logger.error("Standalone Draft did not stop in time; terminating it")
            self._process.terminate()
            self._process.join(timeout=5)
        self._command_send.close()
        self._event_recv.close()


def _merge_snapshot_stats(dicts: Sequence[Mapping[str, object]]) -> dict[str, object]:
    merged: dict[str, object] = {}
    for stats in dicts:
        for k, v in stats.items():
            if k == "draft_max_batch" and isinstance(v, (int, float)):
                prev = merged.get(k, 0)
                merged[k] = max(prev if isinstance(prev, (int, float)) else 0, v)
            elif isinstance(v, bool):
                merged[k] = v
            elif isinstance(v, (int, float)):
                prev = merged.get(k, 0)
                merged[k] = (prev if isinstance(prev, (int, float)) else 0) + v
            else:
                merged.setdefault(k, v)
    return merged


class ShardedDraftTransport:
    """Data-parallel router across N independent single-chip DraftProcessTransport shards."""

    def __init__(
        self,
        args: ServerArgs,
        target_vocab: Mapping[str, int],
        target_architectures: Sequence[str],
        target_vocab_size: int,
        *,
        shards: Sequence[DraftTransport] | None = None,
    ) -> None:
        if shards is not None:
            self._shards: list[DraftTransport] = list(shards)
        else:
            dp_size = int(getattr(args, "speculative_ssd_draft_dp_size", 1))
            devices = list(args.speculative_draft_device_indexes or [])
            if dp_size < 2 or len(devices) % dp_size != 0:
                raise ValueError(
                    f"ShardedDraftTransport requires dp_size >= 2 dividing {len(devices)} devices"
                )
            per_shard = len(devices) // dp_size
            self._shards = []
            for i in range(dp_size):
                shard_args = copy.copy(args)
                shard_args.speculative_draft_device_indexes = devices[
                    i * per_shard : (i + 1) * per_shard
                ]
                shard_args.speculative_ssd_draft_dp_size = 1
                shard_args._ssd_dp_peers = dp_size
                self._shards.append(
                    DraftProcessTransport(
                        shard_args,
                        target_vocab,
                        target_architectures,
                        target_vocab_size,
                    )
                )
        self._dp_size = len(self._shards)
        self._events: queue.Queue[DraftEvent] = queue.Queue()
        self._route_lock = threading.Lock()
        self._key_to_shard: dict[RequestKey, int] = {}
        self._shard_load: list[int] = [0] * self._dp_size
        self._agg_lock = threading.Lock()
        self._ready_seen = 0
        self._stopped_seen = 0
        self._snapshots: dict[int, list[Mapping[str, object]]] = {}
        self._profiles: dict[int, list[ProfileResult]] = {}
        self._closed = False
        self._threads = [
            threading.Thread(
                target=self._forward_loop,
                args=(idx, shard),
                name=f"sglang::ssd_dp_rx_{idx}",
                daemon=True,
            )
            for idx, shard in enumerate(self._shards)
        ]
        for thread in self._threads:
            thread.start()

    def _forward_loop(self, idx: int, shard: DraftTransport) -> None:
        while True:
            try:
                event = shard.receive(timeout=0.1)
            except queue.Empty:
                if self._closed or not shard.is_alive():
                    return
                continue
            except OSError:
                return
            if isinstance(event, ReadyMessage):
                with self._agg_lock:
                    self._ready_seen += 1
                    if self._ready_seen == self._dp_size:
                        self._events.put(event)
            elif isinstance(event, SnapshotMessage):
                with self._agg_lock:
                    bucket = self._snapshots.setdefault(event.ticket, [])
                    bucket.append(event.values)
                    if len(bucket) == self._dp_size:
                        merged = _merge_snapshot_stats(self._snapshots.pop(event.ticket))
                        self._events.put(SnapshotMessage(event.ticket, merged))
            elif isinstance(event, ProfileResult):
                with self._agg_lock:
                    bucket = self._profiles.setdefault(event.ticket, [])
                    bucket.append(event)
                    if len(bucket) == self._dp_size:
                        results = self._profiles.pop(event.ticket)
                        err = next((r.error for r in results if r.error), None)
                        self._events.put(ProfileResult(event.ticket, err))
            elif isinstance(event, StoppedMessage):
                with self._agg_lock:
                    self._stopped_seen += 1
                    if self._stopped_seen == self._dp_size:
                        self._events.put(event)
                return
            else:
                self._events.put(event)

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/enqueue_command")
    def send(self, message: DraftCommand) -> None:
        if isinstance(message, OpenRequest):
            with self._route_lock:
                shard_idx = min(range(self._dp_size), key=lambda i: (self._shard_load[i], i))
                self._key_to_shard[message.key] = shard_idx
                self._shard_load[shard_idx] += 1
            self._shards[shard_idx].send(message)
        elif isinstance(message, (PlanRequest, GenerateRequest)):
            with self._route_lock:
                shard_idx = self._key_to_shard.get(message.key)
            if shard_idx is not None:
                self._shards[shard_idx].send(message)
        elif isinstance(message, (OutcomeMessage, DiscardRequest)):
            finished = isinstance(message, DiscardRequest) or message.finished
            with self._route_lock:
                shard_idx = (
                    self._key_to_shard.pop(message.key, None)
                    if finished
                    else self._key_to_shard.get(message.key)
                )
                if finished and shard_idx is not None:
                    self._shard_load[shard_idx] = max(0, self._shard_load[shard_idx] - 1)
            if shard_idx is not None:
                self._shards[shard_idx].send(message)
        elif isinstance(message, PlanBatchRequest):
            grouped: dict[int, list[PlanRequest]] = {}
            with self._route_lock:
                for req in message.requests:
                    shard_idx = self._key_to_shard.get(req.key)
                    if shard_idx is not None:
                        grouped.setdefault(shard_idx, []).append(req)
            for shard_idx, items in grouped.items():
                self._shards[shard_idx].send(PlanBatchRequest(tuple(items)))
        elif isinstance(message, OutcomeBatchMessage):
            grouped_out: dict[int, list[OutcomeMessage]] = {}
            with self._route_lock:
                for item in message.outcomes:
                    shard_idx = (
                        self._key_to_shard.pop(item.key, None)
                        if item.finished
                        else self._key_to_shard.get(item.key)
                    )
                    if item.finished and shard_idx is not None:
                        self._shard_load[shard_idx] = max(0, self._shard_load[shard_idx] - 1)
                    if shard_idx is not None:
                        grouped_out.setdefault(shard_idx, []).append(item)
            for shard_idx, items in grouped_out.items():
                self._shards[shard_idx].send(OutcomeBatchMessage(tuple(items)))
        elif isinstance(message, GenerateBatchRequest):
            grouped_gen: dict[int, list[GenerateRequest]] = {}
            with self._route_lock:
                for req in message.requests:
                    shard_idx = self._key_to_shard.get(req.key)
                    if shard_idx is not None:
                        grouped_gen.setdefault(shard_idx, []).append(req)
            for shard_idx, items in grouped_gen.items():
                self._shards[shard_idx].send(GenerateBatchRequest(tuple(items)))
        elif isinstance(message, (SnapshotRequest, ProfileRequest, ShutdownRequest)):
            for shard in self._shards:
                shard.send(message)
        else:
            raise TypeError(f"Unsupported DP Draft command: {type(message).__name__}")

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/wait_event")
    def receive(self, timeout: float | None = None) -> DraftEvent:
        return self._events.get(timeout=timeout)

    def is_alive(self) -> bool:
        return all(shard.is_alive() for shard in self._shards)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for shard in self._shards:
            shard.close()
        for thread in self._threads:
            thread.join(timeout=5)
