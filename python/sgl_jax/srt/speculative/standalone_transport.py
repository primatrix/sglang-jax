"""Transport boundary between Target clients and standalone Draft engines."""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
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
    OutcomeMessage,
    ReadyMessage,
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


class DraftProcessTransport:
    """One local Draft process behind typed command and event queues."""

    def __init__(
        self,
        args: ServerArgs,
        target_vocab: Mapping[str, int],
        target_architectures: Sequence[str],
        target_vocab_size: int,
    ) -> None:
        context = mp.get_context("spawn")
        self._command_queue = context.Queue(maxsize=4096)
        self._event_queue = context.Queue(maxsize=4096)
        self._process = context.Process(
            target=run_standalone_draft_process,
            args=(
                args,
                target_vocab,
                tuple(target_architectures),
                target_vocab_size,
                self._command_queue,
                self._event_queue,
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
        self._command_queue.put(message)

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/wait_event")
    def receive(self, timeout: float | None = None) -> DraftEvent:
        return self._event_queue.get(timeout=timeout)

    def is_alive(self) -> bool:
        return self._process.is_alive()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.is_alive():
            self._command_queue.put(ShutdownRequest())
            self._process.join(timeout=30)
        if self._process.is_alive():
            logger.error("Standalone Draft did not stop in time; terminating it")
            self._process.terminate()
            self._process.join(timeout=5)
        self._command_queue.close()
        self._event_queue.close()
