"""Transport boundary between Target clients and standalone Draft engines."""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

from sgl_jax.srt.speculative.standalone_devices import (
    TPU_PROCESS_ENV,
    draft_device_environment,
)
from sgl_jax.srt.speculative.standalone_draft_process import (
    run_standalone_draft_process,
)
from sgl_jax.srt.speculative.standalone_protocol import (
    DraftCommand,
    DraftEvent,
    ShutdownRequest,
)

if TYPE_CHECKING:
    from sgl_jax.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


class DraftTransport(Protocol):
    """Transport used by the Target-side standalone client."""

    def send(self, message: DraftCommand) -> None: ...

    def receive(self, timeout: float | None = None) -> DraftEvent: ...

    def is_alive(self) -> bool: ...

    def close(self) -> None: ...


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

    def send(self, message: DraftCommand) -> None:
        if not self._process.is_alive():
            raise RuntimeError(
                f"Standalone Draft process exited with code {self._process.exitcode}"
            )
        self._command_queue.put(message)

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
