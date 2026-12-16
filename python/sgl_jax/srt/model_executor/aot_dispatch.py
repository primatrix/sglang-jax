"""AOT execute_sharded dispatch for large-arg-count jitted functions.

Models whose weights flatten to thousands of jit arguments (GLM-5.x /
DeepSeek-V3-class MoE: ~2487 weight leaves + ~99 KV-pool leaves + metadata
~= 2600 args) pay tens of milliseconds of per-step Python dispatch in pjit's
call path: ``_infer_params``, per-argument ``sharding.is_equivalent_to``
checks, and the O(n_args) ``shard_args`` loop. On single-stream decode this
host cost dominates TPOT (measured ~34ms/step on both v6e-64 tp64 and v7x
tp16 for GLM-5.2 753B — device-independent).

``AotDispatcher`` removes the steady-state cost:

1. The first call for each dynamic-shape key lowers and compiles an AOT
   executable, then runs once through the checked ``Compiled.__call__``
   path — this validates input shardings/layouts against the executable
   exactly like normal pjit dispatch.
2. Steady state dispatches via ``xla_executable.execute_sharded`` directly:
   the stable (weight) leaves' sharded buffers are captured once per key,
   and only the small dynamic tail (forward batch, donated pools, metadata)
   goes through ``shard_args``.
3. Executables with ordered/unordered effects, host callbacks, or mutation
   permanently fall back to the checked path for that key.

Donation is unaffected: XLA input-output aliasing is baked into the
executable, and ``ExecuteReplicated`` adds no Python-side donation logic.

Enabling: ``SGLANG_JAX_AOT_DISPATCH`` = ``auto`` (on when the function sees
>= ``_AUTO_MIN_ARGS`` flat args), ``1`` (always), ``0`` (default, off).
"""

from __future__ import annotations

import logging
import os

import jax
from jax._src.interpreters import pxla
from jax._src.lib import xla_client as _xc

from sgl_jax.srt.utils.common_utils import get_bool_env_var

logger = logging.getLogger(__name__)

_ENV = os.environ.get("SGLANG_JAX_AOT_DISPATCH", "0")
_AUTO_MIN_ARGS = 512

_FALLBACK = object()


def aot_dispatch_requested() -> bool:
    """True when SGLANG_JAX_AOT_DISPATCH is set to "auto" or "1".

    Default is off: when this returns False callers should not construct an
    AotDispatcher at all, keeping the stock pjit dispatch path untouched.
    """
    return _ENV in ("auto", "1")


def aot_dispatch_enabled(num_flat_args: int) -> bool:
    if _ENV == "auto":
        return num_flat_args >= _AUTO_MIN_ARGS
    return _ENV == "1"


def decode_no_sc_gather_compiler_options_fn():
    """Temporary XLA workaround for the jax 0.11.1 SparseCore gather-offload
    decode regression on TPU v7x (#1613, jax-ml/jax#40553).

    When SGLANG_JAX_DECODE_DISABLE_SC_GATHER_OFFLOAD is set on TPU, returns a
    ``compiler_options_fn`` that compiles decode-shaped executables with the
    offload pass disabled while prefill keeps the default (the offload is
    profitable for large prefill gathers, and a process-global
    LIBTPU_INIT_ARGS disable costs ~+12% on 110k prefill). Returns ``None``
    when the workaround is not requested. Only effective together with
    SGLANG_JAX_AOT_DISPATCH since it hooks the per-shape AOT compile path.
    Remove once the upstream cost-model fix ships.
    """
    if not (
        jax.default_backend() == "tpu"
        and get_bool_env_var("SGLANG_JAX_DECODE_DISABLE_SC_GATHER_OFFLOAD")
    ):
        return None
    logger.info(
        "SGLANG_JAX_DECODE_DISABLE_SC_GATHER_OFFLOAD: decode executables "
        "will be compiled with SparseCore gather offload disabled."
    )

    def _compiler_options_fn(dyn_args):
        forward_batch = dyn_args[0]
        if forward_batch.forward_mode.is_decode():
            return {
                "xla_tpu_offload_gather_to_sparsecore": "false",
                "xla_tpu_offload_all_supported_gathers_to_sparsecore": "false",
            }
        return None

    return _compiler_options_fn


class AotDispatcher:
    """Dispatch ``jit_fn(*stable_call_args, *dyn_args)`` via cached AOT executables.

    Args:
      jit_fn: the ``jax.jit``-wrapped function.
      stable_call_args: positional prefix passed to ``lower``/``Compiled.__call__``
        including any static (hashable, non-array) arguments.
      stable_flat_args: the same prefix with static arguments removed — i.e.
        exactly the prefix pytrees that appear in the executable's flat input
        list. Their leaves must be the same arrays every call (weights).
      name: label for logs.

    If the caller ever replaces the stable containers (LoRA / EPLB reload),
    it must call :meth:`invalidate` (or construct a new dispatcher); the
    cheap ``id()`` guard below also catches replacement of the top-level
    containers between calls.
    """

    def __init__(
        self,
        jit_fn,
        stable_call_args: tuple,
        stable_flat_args: tuple,
        name: str,
        compiler_options_fn=None,
        *,
        always_enable: bool = False,
    ):
        self._jit_fn = jit_fn
        self._stable_call_args = stable_call_args
        self._stable_flat_args = stable_flat_args
        self._stable_ids = tuple(id(a) for a in stable_flat_args)
        self._cache = {}
        self._name = name
        self._compiler_options_fn = compiler_options_fn
        self._enabled = True if always_enable else None  # decided on first call if None
        self.last_call_missed = 0
        self._packed_target_fast = None
        self._packed_target_overlap_fast = None
        self._packed_draft_fast: dict = {}

    def _cache_size(self) -> int:
        if self._enabled:
            return len(self._cache)
        return self._jit_fn._cache_size()

    def invalidate(self) -> None:
        self._cache.clear()
        self._packed_target_fast = None
        self._packed_target_overlap_fast = None
        self._packed_draft_fast.clear()

    def ensure_stable_args(self, stable_call_args: tuple, stable_flat_args: tuple) -> None:
        """Rebind the stable containers if the caller replaced them.

        Callers that rebind a stable container to a new object (e.g. LoRA
        weight loading re-flattens ``model_state_leaves`` into a new list in
        ``tp_worker.prepare_lora_batch``) must route every call through this
        check: the dispatcher would otherwise keep executing with the buffers
        captured at construction time. No-op (two identity checks) when the
        containers are unchanged.
        """
        if len(stable_flat_args) == len(self._stable_flat_args) and all(
            a is b for a, b in zip(stable_flat_args, self._stable_flat_args)
        ):
            return
        logger.info("[aot-dispatch:%s] stable args rebound; dropping AOT cache", self._name)
        self._stable_call_args = stable_call_args
        self._stable_flat_args = stable_flat_args
        self._stable_ids = tuple(id(a) for a in stable_flat_args)
        self._cache.clear()
        self._packed_target_fast = None
        self._packed_target_overlap_fast = None
        self._packed_draft_fast.clear()

    def __call__(self, *dyn_args):
        self.last_call_missed = 0
        if self._enabled is False:
            return self._jit_fn(*self._stable_call_args, *dyn_args)
        if any(
            id(a) != expected_id for a, expected_id in zip(self._stable_flat_args, self._stable_ids)
        ):
            logger.info("[aot-dispatch:%s] stable args replaced; recompiling", self._name)
            self._stable_ids = tuple(id(a) for a in self._stable_flat_args)
            self._cache.clear()
            self._packed_target_fast = None
            self._packed_target_overlap_fast = None

        dyn_leaves, dyn_tree = jax.tree_util.tree_flatten(dyn_args)
        # Batch mode and other pytree metadata can change the program even
        # when all array shapes match. Scalar types also affect compilation.
        key = (
            dyn_tree,
            tuple(
                (
                    (a.shape, a.dtype, a.weak_type)
                    if isinstance(a, jax.Array)
                    else ((aval := jax.typeof(a)).shape, aval.dtype, aval.weak_type)
                )
                for a in dyn_leaves
            ),
        )
        entry = self._cache.get(key)
        if entry is None:
            self.last_call_missed = 1
            return self._compile_and_first_call(key, dyn_args)
        if entry is _FALLBACK:
            return self._jit_fn(*self._stable_call_args, *dyn_args)

        (
            xla_exec,
            out_handlers,
            out_tree,
            call_bufs,
            n_static,
            dyn_kept,
            dyn_shardings,
            dyn_layouts,
            dyn_copy,
            accepted_shardings,
            accepted_formats,
        ) = entry
        n_dyn = len(dyn_kept)
        direct = True
        for j in range(n_dyn):
            a = dyn_leaves[dyn_kept[j]]
            if not isinstance(a, _xc.ArrayImpl):
                direct = False
                break
            a_sharding = a.sharding
            if a_sharding is not accepted_shardings[j]:
                exp_s = dyn_shardings[j]
                if a_sharding == exp_s:
                    accepted_shardings[j] = a_sharding
                else:
                    direct = False
                    break
            exp_l = dyn_layouts[j]
            if exp_l is not None:
                a_format = a.format
                if a_format is not accepted_formats[j]:
                    if a_format.layout == exp_l:
                        accepted_formats[j] = a_format
                    else:
                        direct = False
                        break
            call_bufs[n_static + j] = a
        if not direct:
            dyn_bufs = pxla.shard_args(
                dyn_shardings, dyn_layouts, dyn_copy, [dyn_leaves[i] for i in dyn_kept]
            )
            call_bufs[n_static:] = dyn_bufs
        try:
            results = xla_exec.execute_sharded(call_bufs)
        finally:
            call_bufs[n_static:] = [None] * n_dyn
        out_flat = results.consume_with_handlers(out_handlers)
        return jax.tree_util.tree_unflatten(out_tree, out_flat)

    def call_packed_target(self, forward_batch, memory_pools, logits_metadata, packed_inputs):
        """Zero-flatten fast path for steady-state packed SSD Target verify."""
        fast = self._packed_target_fast
        if fast is not None:
            (
                exp_fwd_id,
                exp_logits_id,
                exp_pools_id,
                exp_packed_shape,
                exp_packed_dtype,
                exp_packed_weak,
                exp_packed_sharding,
                exp_packed_layout,
                kv_pool,
                kv_len,
                exp_kv_shape,
                exp_kv_sharding,
                kv_start,
                kv_end,
                packed_pos,
                xla_exec,
                out_handlers,
                fast_bufs,
                none_kv,
            ) = fast
            kv_list = kv_pool.kv_buffer
            if (
                id(forward_batch) == exp_fwd_id
                and id(logits_metadata) == exp_logits_id
                and id(memory_pools) == exp_pools_id
                and isinstance(packed_inputs, _xc.ArrayImpl)
                and packed_inputs.shape == exp_packed_shape
                and packed_inputs.dtype == exp_packed_dtype
                and packed_inputs.weak_type == exp_packed_weak
                and (
                    packed_inputs.sharding is exp_packed_sharding
                    or packed_inputs.sharding == exp_packed_sharding
                )
                and (exp_packed_layout is None or packed_inputs.format.layout == exp_packed_layout)
                and isinstance(kv_list, list)
                and len(kv_list) == kv_len
                and (
                    kv_list[0].sharding is exp_kv_sharding or kv_list[0].sharding == exp_kv_sharding
                )
                and kv_list[0].shape == exp_kv_shape
            ):
                self.last_call_missed = 0
                fast_bufs[kv_start:kv_end] = kv_list
                fast_bufs[packed_pos] = packed_inputs
                try:
                    results = xla_exec.execute_sharded(fast_bufs)
                finally:
                    fast_bufs[kv_start:kv_end] = none_kv
                    fast_bufs[packed_pos] = None
                out_flat = results.consume_with_handlers(out_handlers)
                return out_flat[0], out_flat[1:]

        predictions, updates = self(forward_batch, memory_pools, logits_metadata, packed_inputs)
        self._try_capture_packed_target_fast(
            forward_batch, memory_pools, logits_metadata, packed_inputs, updates
        )
        return predictions, updates

    def call_packed_target_overlap(
        self,
        forward_batch,
        memory_pools,
        logits_metadata,
        packed_base,
        prev_predictions,
        branch_table,
    ):
        """Zero-flatten fast path for steady-state Overlap-1 SSD Target verify."""
        fast = self._packed_target_overlap_fast
        if fast is not None:
            (
                exp_fwd_id,
                exp_logits_id,
                exp_pools_id,
                exp_specs,
                kv_pool,
                kv_len,
                exp_kv_shape,
                exp_kv_sharding,
                kv_start,
                kv_end,
                extra_positions,
                xla_exec,
                out_handlers,
                fast_bufs,
                none_kv,
            ) = fast
            kv_list = kv_pool.kv_buffer
            s0, s1, s2 = exp_specs
            if (
                id(forward_batch) == exp_fwd_id
                and id(logits_metadata) == exp_logits_id
                and id(memory_pools) == exp_pools_id
                and isinstance(kv_list, list)
                and len(kv_list) == kv_len
                and (
                    kv_list[0].sharding is exp_kv_sharding or kv_list[0].sharding == exp_kv_sharding
                )
                and kv_list[0].shape == exp_kv_shape
                and isinstance(packed_base, _xc.ArrayImpl)
                and packed_base.shape == s0[0]
                and packed_base.dtype == s0[1]
                and packed_base.weak_type == s0[2]
                and (packed_base.sharding is s0[3] or packed_base.sharding == s0[3])
                and (s0[4] is None or packed_base.format.layout == s0[4])
                and isinstance(prev_predictions, _xc.ArrayImpl)
                and prev_predictions.shape == s1[0]
                and prev_predictions.dtype == s1[1]
                and prev_predictions.weak_type == s1[2]
                and (prev_predictions.sharding is s1[3] or prev_predictions.sharding == s1[3])
                and (s1[4] is None or prev_predictions.format.layout == s1[4])
                and isinstance(branch_table, _xc.ArrayImpl)
                and branch_table.shape == s2[0]
                and branch_table.dtype == s2[1]
                and branch_table.weak_type == s2[2]
                and (branch_table.sharding is s2[3] or branch_table.sharding == s2[3])
                and (s2[4] is None or branch_table.format.layout == s2[4])
            ):
                self.last_call_missed = 0
                p0, p1, p2 = extra_positions
                fast_bufs[kv_start:kv_end] = kv_list
                fast_bufs[p0] = packed_base
                fast_bufs[p1] = prev_predictions
                fast_bufs[p2] = branch_table
                try:
                    results = xla_exec.execute_sharded(fast_bufs)
                finally:
                    fast_bufs[kv_start:kv_end] = none_kv
                    fast_bufs[p0] = None
                    fast_bufs[p1] = None
                    fast_bufs[p2] = None
                out_flat = results.consume_with_handlers(out_handlers)
                return out_flat[0], out_flat[1:]

        predictions, updates = self(
            forward_batch,
            memory_pools,
            logits_metadata,
            packed_base,
            prev_predictions,
            branch_table,
        )
        self._try_capture_packed_target_overlap_fast(
            forward_batch,
            memory_pools,
            logits_metadata,
            packed_base,
            prev_predictions,
            branch_table,
            updates,
        )
        return predictions, updates

    def _try_capture_packed_target_overlap_fast(
        self,
        forward_batch,
        memory_pools,
        logits_metadata,
        packed_base,
        prev_predictions,
        branch_table,
        updates,
    ) -> None:
        extras = (packed_base, prev_predictions, branch_table)
        if not self._enabled or not all(isinstance(arr, _xc.ArrayImpl) for arr in extras):
            return
        pools = getattr(memory_pools, "_pools", None)
        if not isinstance(pools, dict) or len(pools) != 1 or "token_to_kv_pool" not in pools:
            return
        kv_pool = pools["token_to_kv_pool"]
        kv_list = getattr(kv_pool, "kv_buffer", None)
        if not isinstance(kv_list, list) or not kv_list:
            return
        if not isinstance(updates, dict) or set(updates.keys()) != {"token_to_kv_pool"}:
            return
        new_kv = updates["token_to_kv_pool"]
        if not isinstance(new_kv, list) or len(new_kv) != len(kv_list):
            return
        dyn_args = (
            forward_batch,
            memory_pools,
            logits_metadata,
            packed_base,
            prev_predictions,
            branch_table,
        )
        dyn_leaves, dyn_tree = jax.tree_util.tree_flatten(dyn_args)
        key = (
            dyn_tree,
            tuple(
                (
                    (a.shape, a.dtype, a.weak_type)
                    if isinstance(a, jax.Array)
                    else ((aval := jax.typeof(a)).shape, aval.dtype, aval.weak_type)
                )
                for a in dyn_leaves
            ),
        )
        entry = self._cache.get(key)
        if entry is None or entry is _FALLBACK:
            return
        (
            xla_exec,
            out_handlers,
            _out_tree,
            call_bufs,
            n_static,
            dyn_kept,
            dyn_shardings,
            dyn_layouts,
            _dyn_copy,
            _accepted_shardings,
            _accepted_formats,
        ) = entry
        if len(out_handlers) != 1 + len(kv_list):
            return
        kv_ids = {id(b): idx for idx, b in enumerate(kv_list)}
        extra_ids = {id(arr): idx for idx, arr in enumerate(extras)}
        kv_positions = []
        extra_positions: list[int | None] = [None] * len(extras)
        extra_js: list[int | None] = [None] * len(extras)
        template_bufs = []
        template_positions = []
        for j, leaf_idx in enumerate(dyn_kept):
            leaf = dyn_leaves[leaf_idx]
            pos = n_static + j
            if id(leaf) in extra_ids:
                idx = extra_ids[id(leaf)]
                extra_positions[idx] = pos
                extra_js[idx] = j
            elif id(leaf) in kv_ids:
                kv_positions.append((kv_ids[id(leaf)], pos))
            else:
                if not isinstance(leaf, _xc.ArrayImpl):
                    return
                template_positions.append(pos)
                template_bufs.append(leaf)
        if any(p is None for p in extra_positions) or len(kv_positions) != len(kv_list):
            return
        kv_positions.sort(key=lambda pair: pair[0])
        kv_start = kv_positions[0][1]
        if any(pos != kv_start + idx for idx, pos in kv_positions):
            return
        exp_specs = []
        for arr, j in zip(extras, extra_js):
            assert j is not None
            if arr.sharding != dyn_shardings[j]:
                return
            exp_specs.append((arr.shape, arr.dtype, arr.weak_type, arr.sharding, dyn_layouts[j]))
        fast_bufs = list(call_bufs)
        for pos, buf in zip(template_positions, template_bufs):
            fast_bufs[pos] = buf
        self._packed_target_overlap_fast = (
            id(forward_batch),
            id(logits_metadata),
            id(memory_pools),
            tuple(exp_specs),
            kv_pool,
            len(kv_list),
            new_kv[0].shape,
            new_kv[0].sharding,
            kv_start,
            kv_start + len(kv_list),
            tuple(extra_positions),
            xla_exec,
            out_handlers,
            fast_bufs,
            [None] * len(kv_list),
        )

    def call_packed_draft_step(
        self,
        forward_batch,
        memory_pools,
        logits_metadata,
        previous_ranked,
        packed_inputs,
        page_copy_pairs=None,
    ):
        """Zero-flatten fast path for steady-state packed SSD Draft decode steps."""
        has_copy = page_copy_pairs is not None
        fast_key = (id(forward_batch), id(logits_metadata), has_copy)
        fast = self._packed_draft_fast.get(fast_key)
        if fast is not None:
            (
                exp_pools_id,
                exp_specs,
                kv_pool,
                kv_len,
                exp_kv_shape,
                exp_kv_sharding,
                kv_start,
                kv_end,
                extra_positions,
                xla_exec,
                out_handlers,
                fast_bufs,
                none_kv,
            ) = fast
            kv_list = kv_pool.kv_buffer
            extras = (
                (previous_ranked, packed_inputs, page_copy_pairs)
                if has_copy
                else (previous_ranked, packed_inputs)
            )
            if (
                id(memory_pools) == exp_pools_id
                and isinstance(kv_list, list)
                and len(kv_list) == kv_len
                and (
                    kv_list[0].sharding is exp_kv_sharding or kv_list[0].sharding == exp_kv_sharding
                )
                and kv_list[0].shape == exp_kv_shape
                and all(
                    isinstance(arr, _xc.ArrayImpl)
                    and arr.shape == spec[0]
                    and arr.dtype == spec[1]
                    and arr.weak_type == spec[2]
                    and (arr.sharding is spec[3] or arr.sharding == spec[3])
                    and (spec[4] is None or arr.format.layout == spec[4])
                    for arr, spec in zip(extras, exp_specs)
                )
            ):
                self.last_call_missed = 0
                fast_bufs[kv_start:kv_end] = kv_list
                for pos, arr in zip(extra_positions, extras):
                    fast_bufs[pos] = arr
                try:
                    results = xla_exec.execute_sharded(fast_bufs)
                finally:
                    fast_bufs[kv_start:kv_end] = none_kv
                    for pos in extra_positions:
                        fast_bufs[pos] = None
                out_flat = results.consume_with_handlers(out_handlers)
                return out_flat[0], out_flat[1:-1], out_flat[-1]

        ranked, updates, next_decode = self(
            forward_batch,
            memory_pools,
            logits_metadata,
            previous_ranked,
            packed_inputs,
            page_copy_pairs,
        )
        self._try_capture_packed_draft_fast(
            fast_key,
            forward_batch,
            memory_pools,
            logits_metadata,
            previous_ranked,
            packed_inputs,
            page_copy_pairs,
            updates,
            next_decode,
        )
        return ranked, updates, next_decode

    def _try_capture_packed_draft_fast(
        self,
        fast_key,
        forward_batch,
        memory_pools,
        logits_metadata,
        previous_ranked,
        packed_inputs,
        page_copy_pairs,
        updates,
        next_decode,
    ) -> None:
        has_copy = page_copy_pairs is not None
        extras = (
            (previous_ranked, packed_inputs, page_copy_pairs)
            if has_copy
            else (previous_ranked, packed_inputs)
        )
        if (
            not self._enabled
            or not isinstance(next_decode, _xc.ArrayImpl)
            or not all(isinstance(arr, _xc.ArrayImpl) for arr in extras)
        ):
            return
        pools = getattr(memory_pools, "_pools", None)
        if not isinstance(pools, dict) or len(pools) != 1 or "token_to_kv_pool" not in pools:
            return
        kv_pool = pools["token_to_kv_pool"]
        kv_list = getattr(kv_pool, "kv_buffer", None)
        if not isinstance(kv_list, list) or not kv_list:
            return
        if isinstance(updates, dict):
            if set(updates.keys()) != {"token_to_kv_pool"}:
                return
            new_kv = updates["token_to_kv_pool"]
        elif isinstance(updates, list):
            new_kv = updates
        else:
            return
        if not isinstance(new_kv, list) or len(new_kv) != len(kv_list):
            return
        dyn_args = (
            forward_batch,
            memory_pools,
            logits_metadata,
            previous_ranked,
            packed_inputs,
            page_copy_pairs,
        )
        dyn_leaves, dyn_tree = jax.tree_util.tree_flatten(dyn_args)
        key = (
            dyn_tree,
            tuple(
                (
                    (a.shape, a.dtype, a.weak_type)
                    if isinstance(a, jax.Array)
                    else ((aval := jax.typeof(a)).shape, aval.dtype, aval.weak_type)
                )
                for a in dyn_leaves
            ),
        )
        entry = self._cache.get(key)
        if entry is None or entry is _FALLBACK:
            return
        (
            xla_exec,
            out_handlers,
            _out_tree,
            call_bufs,
            n_static,
            dyn_kept,
            dyn_shardings,
            dyn_layouts,
            _dyn_copy,
            _accepted_shardings,
            _accepted_formats,
        ) = entry
        if len(out_handlers) != 2 + len(kv_list):
            return
        kv_ids = {id(b): idx for idx, b in enumerate(kv_list)}
        extra_ids = {id(arr): idx for idx, arr in enumerate(extras)}
        kv_positions = []
        extra_positions: list[int | None] = [None] * len(extras)
        extra_js: list[int | None] = [None] * len(extras)
        template_bufs = []
        template_positions = []
        for j, leaf_idx in enumerate(dyn_kept):
            leaf = dyn_leaves[leaf_idx]
            pos = n_static + j
            if id(leaf) in extra_ids:
                idx = extra_ids[id(leaf)]
                extra_positions[idx] = pos
                extra_js[idx] = j
            elif id(leaf) in kv_ids:
                kv_positions.append((kv_ids[id(leaf)], pos))
            else:
                if not isinstance(leaf, _xc.ArrayImpl):
                    return
                template_positions.append(pos)
                template_bufs.append(leaf)
        if any(p is None for p in extra_positions) or len(kv_positions) != len(kv_list):
            return
        kv_positions.sort(key=lambda pair: pair[0])
        kv_start = kv_positions[0][1]
        if any(pos != kv_start + idx for idx, pos in kv_positions):
            return
        exp_specs = []
        for arr, j in zip(extras, extra_js):
            assert j is not None
            if arr.sharding != dyn_shardings[j]:
                return
            exp_specs.append((arr.shape, arr.dtype, arr.weak_type, arr.sharding, dyn_layouts[j]))
        fast_bufs = list(call_bufs)
        for pos, buf in zip(template_positions, template_bufs):
            fast_bufs[pos] = buf
        self._packed_draft_fast[fast_key] = (
            id(memory_pools),
            tuple(exp_specs),
            kv_pool,
            len(kv_list),
            new_kv[0].shape,
            new_kv[0].sharding,
            kv_start,
            kv_start + len(kv_list),
            tuple(extra_positions),
            xla_exec,
            out_handlers,
            fast_bufs,
            [None] * len(kv_list),
        )

    def _try_capture_packed_target_fast(
        self, forward_batch, memory_pools, logits_metadata, packed_inputs, updates
    ) -> None:
        if not self._enabled or not isinstance(packed_inputs, _xc.ArrayImpl):
            return
        pools = getattr(memory_pools, "_pools", None)
        if not isinstance(pools, dict) or len(pools) != 1 or "token_to_kv_pool" not in pools:
            return
        kv_pool = pools["token_to_kv_pool"]
        kv_list = getattr(kv_pool, "kv_buffer", None)
        if not isinstance(kv_list, list) or not kv_list:
            return
        if not isinstance(updates, dict) or set(updates.keys()) != {"token_to_kv_pool"}:
            return
        new_kv = updates["token_to_kv_pool"]
        if not isinstance(new_kv, list) or len(new_kv) != len(kv_list):
            return
        dyn_args = (forward_batch, memory_pools, logits_metadata, packed_inputs)
        dyn_leaves, dyn_tree = jax.tree_util.tree_flatten(dyn_args)
        key = (
            dyn_tree,
            tuple(
                (
                    (a.shape, a.dtype, a.weak_type)
                    if isinstance(a, jax.Array)
                    else ((aval := jax.typeof(a)).shape, aval.dtype, aval.weak_type)
                )
                for a in dyn_leaves
            ),
        )
        entry = self._cache.get(key)
        if entry is None or entry is _FALLBACK:
            return
        (
            xla_exec,
            out_handlers,
            _out_tree,
            call_bufs,
            n_static,
            dyn_kept,
            dyn_shardings,
            dyn_layouts,
            _dyn_copy,
            _accepted_shardings,
            _accepted_formats,
        ) = entry
        if len(out_handlers) != 1 + len(kv_list):
            return
        kv_ids = {id(b): idx for idx, b in enumerate(kv_list)}
        kv_positions = []
        packed_pos = None
        packed_j = None
        template_bufs = []
        template_positions = []
        for j, leaf_idx in enumerate(dyn_kept):
            leaf = dyn_leaves[leaf_idx]
            pos = n_static + j
            if leaf is packed_inputs:
                packed_pos = pos
                packed_j = j
            elif id(leaf) in kv_ids:
                kv_positions.append((kv_ids[id(leaf)], pos))
            else:
                if not isinstance(leaf, _xc.ArrayImpl):
                    return
                template_positions.append(pos)
                template_bufs.append(leaf)
        if packed_pos is None or packed_j is None or len(kv_positions) != len(kv_list):
            return
        # Require KV buffers to appear in contiguous layer order.
        kv_positions.sort(key=lambda pair: pair[0])
        kv_start = kv_positions[0][1]
        if any(pos != kv_start + idx for idx, pos in kv_positions):
            return
        if packed_inputs.sharding != dyn_shardings[packed_j]:
            return
        fast_bufs = list(call_bufs)
        for pos, buf in zip(template_positions, template_bufs):
            fast_bufs[pos] = buf
        self._packed_target_fast = [
            id(forward_batch),
            id(logits_metadata),
            id(memory_pools),
            packed_inputs.shape,
            packed_inputs.dtype,
            packed_inputs.weak_type,
            packed_inputs.sharding,
            dyn_layouts[packed_j],
            kv_pool,
            len(kv_list),
            new_kv[0].shape,
            new_kv[0].sharding,
            kv_start,
            kv_start + len(kv_list),
            packed_pos,
            xla_exec,
            out_handlers,
            fast_bufs,
            [None] * len(kv_list),
        ]

    def _compile_and_first_call(self, key, dyn_args):

        if self._enabled is None:
            n_flat = len(jax.tree_util.tree_leaves((self._stable_flat_args + dyn_args, {})))
            self._enabled = aot_dispatch_enabled(n_flat)
            if not self._enabled:
                logger.info(
                    "[aot-dispatch:%s] disabled (%d flat args, env=%s)",
                    self._name,
                    n_flat,
                    _ENV,
                )
                return self._jit_fn(*self._stable_call_args, *dyn_args)

        compile_opts = self._compiler_options_fn(dyn_args) if self._compiler_options_fn else None
        lowered = self._jit_fn.lower(*self._stable_call_args, *dyn_args)
        if compile_opts:
            logger.info(
                "[aot-dispatch:%s] compiling with compiler_options=%s",
                self._name,
                compile_opts,
            )
            compiled = lowered.compile(compiler_options=compile_opts)
        else:
            compiled = lowered.compile()
        unsafe = compiled._executable.unsafe_call
        if (
            unsafe.ordered_effects
            or unsafe.has_unordered_effects
            or unsafe.has_host_callbacks
            or unsafe.mut is not None
        ):
            logger.warning(
                "[aot-dispatch:%s] effects/mutation present; falling back to "
                "checked dispatch for this shape",
                self._name,
            )
            self._cache[key] = _FALLBACK
            return self._jit_fn(*self._stable_call_args, *dyn_args)

        # Flat layout: [stable leaves][dyn leaves]; kept_var_idx is the
        # DCE-surviving subset, in order, matching in_handler's shardings.
        n_stable = len(jax.tree_util.tree_leaves(self._stable_flat_args))
        kept = sorted(unsafe.kept_var_idx)
        n_static = sum(1 for i in kept if i < n_stable)
        dyn_kept = [i for i in kept if i >= n_stable]
        shardings = unsafe.in_handler.in_shardings
        layouts = unsafe.in_handler.in_layouts

        args_flat, _ = jax.tree_util.tree_flatten((self._stable_flat_args + dyn_args, {}))
        reuse = [_xc.ArrayCopySemantics.REUSE_INPUT] * n_static
        static_bufs = list(
            pxla.shard_args(
                shardings[:n_static],
                layouts[:n_static],
                reuse,
                [args_flat[i] for i in kept[:n_static]],
            )
        )
        dyn_kept_rel = tuple(i - n_stable for i in dyn_kept)
        call_bufs = static_bufs + [None] * len(dyn_kept_rel)
        dyn_shardings_t = tuple(shardings[n_static:])
        dyn_layouts_t = tuple(layouts[n_static:])
        self._cache[key] = (
            unsafe.xla_executable,
            unsafe.out_handler.handlers,
            compiled._params.out_tree,
            call_bufs,
            n_static,
            dyn_kept_rel,
            dyn_shardings_t,
            dyn_layouts_t,
            [_xc.ArrayCopySemantics.REUSE_INPUT] * len(dyn_kept_rel),
            list(dyn_shardings_t),
            [None] * len(dyn_kept_rel),
        )
        logger.info(
            "[aot-dispatch:%s] compiled shape key (%d stable + %d dyn kept args)",
            self._name,
            n_static,
            len(dyn_kept),
        )
        # First call goes through the checked path: validates that every
        # input's sharding/layout matches what the executable expects.
        return compiled(*self._stable_flat_args, *dyn_args)
