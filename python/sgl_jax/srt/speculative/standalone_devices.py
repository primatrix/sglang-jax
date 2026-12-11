"""Process-local device visibility for standalone Target and Draft roles."""

from __future__ import annotations

import copy
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sgl_jax.srt.server_args import ServerArgs

TPU_PROCESS_ENV = (
    "TPU_PROCESS_BOUNDS",
    "TPU_CHIPS_PER_PROCESS_BOUNDS",
    "TPU_VISIBLE_CHIPS",
)


def _tpu_bounds(device_count: int) -> str:
    if device_count <= 4:
        return f"1,{device_count},1"
    if device_count % 4 == 0:
        return f"{device_count // 4},4,1"
    return f"1,{device_count},1"


def _cores_per_chip() -> int:
    accelerator = os.environ.get("TPU_ACCELERATOR_TYPE", "").lower()
    return 2 if accelerator.startswith(("tpu7x", "v7x")) else 1


def _chip_indexes(indexes: Sequence[int]) -> list[int]:
    cores = _cores_per_chip()
    return sorted({index // cores for index in indexes})


def _local_indexes(indexes: Sequence[int]) -> list[int]:
    cores = _cores_per_chip()
    chips = _chip_indexes(indexes)
    return [chips.index(index // cores) * cores + index % cores for index in indexes]


def _tpu_environment(indexes: Sequence[int]) -> dict[str, str]:
    # TPU_VISIBLE_CHIPS filters physical chips, whereas CLI device indexes
    # refer to JAX cores. Ironwood exposes two independently visible cores
    # per chip; treating core IDs as chip IDs exposes extra Target devices
    # and leaves the upper-half Draft partition empty.
    chips = _chip_indexes(indexes)
    return {
        "TPU_PROCESS_BOUNDS": "1,1,1",
        "TPU_CHIPS_PER_PROCESS_BOUNDS": _tpu_bounds(len(chips)),
        "TPU_VISIBLE_CHIPS": ",".join(map(str, chips)),
    }


def draft_device_environment(args: ServerArgs) -> dict[str, str]:
    if args.device != "tpu":
        return {}
    indexes = args.speculative_draft_device_indexes
    if indexes is None:
        raise ValueError("STANDALONE requires Draft device indexes")
    return _tpu_environment(indexes)


def isolate_target_devices(args: ServerArgs) -> ServerArgs:
    """Restrict PJRT before the Target process first accesses TPU devices."""
    if not args.uses_standalone_draft() or args.device != "tpu":
        return args
    if args.device_indexes is None:
        raise ValueError("STANDALONE requires Target device indexes")
    physical = list(args.device_indexes)
    args.standalone_target_device_indexes = physical
    if args.speculative_standalone_mode == "ssd" and set(_chip_indexes(physical)) & set(
        _chip_indexes(args.speculative_draft_device_indexes or [])
    ):
        raise ValueError("SSD Target and Draft processes must use disjoint physical TPU chips")
    if args.speculative_standalone_mode == "serial":
        draft_physical = list(args.speculative_draft_device_indexes or physical)
        args.standalone_draft_device_indexes = draft_physical
        args.speculative_draft_device_indexes = _local_indexes(draft_physical)
    os.environ.update(_tpu_environment(physical))
    args.device_indexes = _local_indexes(physical)
    return args


def isolate_draft_devices(args: ServerArgs) -> ServerArgs:
    """Copy args and restrict PJRT before the Draft process initializes JAX."""
    args = copy.copy(args)
    if args.device != "tpu":
        return args
    if args.speculative_draft_device_indexes is None:
        raise ValueError("STANDALONE requires Draft device indexes")
    physical = list(args.speculative_draft_device_indexes)
    os.environ.update(_tpu_environment(physical))
    args.speculative_draft_device_indexes = _local_indexes(physical)
    return args
