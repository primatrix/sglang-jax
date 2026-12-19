"""Draft process entry point for standalone speculative decoding."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from sgl_jax.srt.speculative import standalone_timing as timing
from sgl_jax.srt.speculative.standalone_devices import isolate_draft_devices
from sgl_jax.srt.speculative.standalone_protocol import (
    BranchCandidateMessage,
    CandidateMessage,
    DiscardRequest,
    ErrorMessage,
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


def run_standalone_draft_process(
    args: ServerArgs,
    target_vocab: Mapping[str, int],
    target_architectures: Sequence[str],
    target_vocab_size: int,
    commands: Any,
    events: Any,
) -> None:
    """Own the Draft model and all Draft request/KV state."""

    keys: dict[tuple[str, str], RequestKey] = {}

    def publish(
        key: RequestKey,
        round_id: int,
        candidates: Sequence[int],
        complete: bool,
        failed: bool,
    ) -> None:
        identity = (key.client_id, key.rid)
        if keys.get(identity) == key:
            if timing.enabled():
                timing.event(
                    "draft.publish", **timing.identity(key, round_id), count=len(candidates)
                )
            with jax.profiler.TraceAnnotation("standalone/ssd/draft/enqueue_candidates"):
                events.put(
                    CandidateMessage(
                        key=key,
                        round_id=round_id,
                        candidates=tuple(candidates),
                        complete=complete,
                        failed=failed,
                    )
                )

    def publish_branch(key, round_id, outcome_tokens, candidates):
        if keys.get((key.client_id, key.rid)) == key:
            if timing.enabled():
                timing.event(
                    "draft.publish_branch",
                    **timing.identity(key, round_id),
                    count=len(candidates),
                    outcome_tokens=tuple(outcome_tokens),
                )
            with jax.profiler.TraceAnnotation("standalone/ssd/draft/enqueue_branch"):
                events.put(
                    BranchCandidateMessage(key, round_id, tuple(outcome_tokens), tuple(candidates))
                )

    engine = None
    try:
        args = isolate_draft_devices(args)
        import jax

        from sgl_jax.srt.utils.common_utils import configure_logger

        configure_logger(args, prefix=" Draft")

        # Import after TPU visibility is process-local and before PJRT starts.
        from sgl_jax.srt.speculative.standalone_draft_engine import (
            SerialDraftEngine,
            SSDDraftEngine,
        )

        engine_cls = (
            SSDDraftEngine if args.speculative_standalone_mode == "ssd" else SerialDraftEngine
        )
        engine = engine_cls(
            args,
            target_vocab,
            target_architectures,
            target_vocab_size,
            publish=publish,
            publish_branch=publish_branch,
        )
        events.put(ReadyMessage(engine.mode, os.getpid()))

        while True:
            with jax.profiler.TraceAnnotation("standalone/ssd/draft/wait_command"):
                command = commands.get()
            with jax.profiler.TraceAnnotation(
                "standalone/ssd/draft/handle_command", command=type(command).__name__
            ):
                try:
                    if isinstance(command, ShutdownRequest):
                        break
                    if isinstance(command, ProfileRequest):
                        # Startup must finish before Target resumes scheduling;
                        # queued Outcomes otherwise create a false wait bubble.
                        try:
                            if command.output_dir is None:
                                timing.stop()
                                jax.profiler.stop_trace()
                            else:
                                options = jax.profiler.ProfileOptions()
                                if command.host_tracer_level is not None:
                                    options.host_tracer_level = command.host_tracer_level
                                if command.python_tracer_level is not None:
                                    options.python_tracer_level = command.python_tracer_level
                                jax.profiler.start_trace(
                                    command.output_dir, profiler_options=options
                                )
                                timing.start(command.output_dir, "draft")
                        except Exception:
                            events.put(ProfileResult(command.ticket, get_exception_traceback()))
                        else:
                            events.put(ProfileResult(command.ticket))
                    elif isinstance(command, OpenRequest):
                        identity = (command.key.client_id, command.key.rid)
                        previous = keys.get(identity)
                        if previous is not None and previous != command.key:
                            engine.discard(previous)
                        keys[identity] = command.key
                        engine.open(command.key, command.prefix)
                    elif isinstance(command, GenerateRequest):
                        identity = (command.key.client_id, command.key.rid)
                        if keys.get(identity) != command.key:
                            continue
                        candidates, failed = engine.generate(
                            command.key, command.round_id, command.count
                        )
                        publish(
                            command.key,
                            command.round_id,
                            candidates,
                            True,
                            failed,
                        )
                    elif isinstance(command, PlanBatchRequest):
                        engine.plan_batch(
                            [
                                (req.key, req.round_id, req.candidates)
                                for req in command.requests
                                if keys.get((req.key.client_id, req.key.rid)) == req.key
                            ]
                        )
                    elif isinstance(command, PlanRequest):
                        identity = (command.key.client_id, command.key.rid)
                        if keys.get(identity) == command.key:
                            engine.plan(command.key, command.round_id, command.candidates)
                    elif isinstance(command, OutcomeBatchMessage):
                        batch_items = []
                        for item in command.outcomes:
                            identity = (item.key.client_id, item.key.rid)
                            if keys.get(identity) != item.key:
                                continue
                            batch_items.append(
                                (
                                    item.key,
                                    item.round_id,
                                    item.tokens,
                                    item.accepted_length,
                                    item.recovery_token,
                                    item.finished,
                                    item.next_candidate_count,
                                    item.next_plan_candidates,
                                )
                            )
                            if item.finished:
                                keys.pop(identity, None)
                        engine.commit_batch(batch_items)
                    elif isinstance(command, OutcomeMessage):
                        identity = (command.key.client_id, command.key.rid)
                        if keys.get(identity) != command.key:
                            continue
                        engine.commit(
                            command.key,
                            command.round_id,
                            command.tokens,
                            command.accepted_length,
                            command.recovery_token,
                            command.finished,
                            command.next_candidate_count,
                            command.next_plan_candidates,
                        )
                        if command.finished:
                            keys.pop(identity, None)
                    elif isinstance(command, DiscardRequest):
                        identity = (command.key.client_id, command.key.rid)
                        if keys.get(identity) == command.key:
                            engine.discard(command.key)
                            keys.pop(identity, None)
                    elif isinstance(command, SnapshotRequest):
                        events.put(SnapshotMessage(command.ticket, engine.snapshot()))
                    else:
                        raise TypeError(f"Unsupported Draft command: {type(command).__name__}")
                except Exception:
                    if isinstance(command, PlanBatchRequest):
                        detail = get_exception_traceback()
                        for req in command.requests:
                            events.put(
                                ErrorMessage(
                                    operation="PlanBatchRequest",
                                    detail=detail,
                                    key=req.key,
                                    round_id=req.round_id,
                                )
                            )
                        continue
                    events.put(
                        ErrorMessage(
                            operation=type(command).__name__,
                            detail=get_exception_traceback(),
                            key=getattr(command, "key", None),
                            round_id=getattr(command, "round_id", None),
                        )
                    )
    except Exception:
        events.put(ErrorMessage("startup", get_exception_traceback(), fatal=True))
    finally:
        if engine is not None:
            engine.close()
        events.put(StoppedMessage())
