# Standalone & SSD Speculative Decoding

`--speculative-algorithm STANDALONE` runs an independent full-model Draft alongside the Target model on a single-host TPU setup:

- **`--speculative-standalone-mode serial`** (default): Draft and Target share the same process and device mesh, running Draft generation followed by Target verification synchronously.
- **`--speculative-standalone-mode ssd`**: Draft runs in a dedicated `spawn` subprocess on a disjoint TPU mesh (`--speculative-draft-device-indexes`), advancing speculative outcome branches asynchronously while Target verifies the current window.

## Architecture & Module Layout

| Path | Responsibility |
| --- | --- |
| `python/sgl_jax/srt/managers/scheduler.py` | Target standalone lifecycle, decode verification dispatch, and deferred output streaming. |
| `python/sgl_jax/srt/managers/scheduler_output_processor_mixin.py` | Target KV trimming and immediate `OutcomeMessage` dispatch after verification. |
| `python/sgl_jax/srt/speculative/standalone_spec_worker.py` | `serial` mode adapter reusing the fused recurrent EAGLE3 decoder for full-model Drafts. |
| `python/sgl_jax/srt/speculative/standalone_worker.py` | Target-side client, neural candidate synchronization, packed verification, and outcome tracking. |
| `python/sgl_jax/srt/speculative/standalone_verify.py` | `AotDispatcher` step wrapper and `VerifyMetadataCache` packed metadata uploads. |
| `python/sgl_jax/srt/speculative/standalone_protocol.py` | Typed IPC commands and events (`RequestKey`, `PlanBatchRequest`, `OutcomeMessage`, `BranchCandidateMessage`). |
| `python/sgl_jax/srt/speculative/standalone_transport.py` | In-process `SerialDraftTransport` and `spawn`-isolated `DraftProcessTransport`. |
| `python/sgl_jax/srt/speculative/standalone_devices.py` | Pre-PJRT `TPU_VISIBLE_CHIPS` and process-bounds isolation for Target and Draft processes. |
| `python/sgl_jax/srt/speculative/standalone_draft_process.py` | Draft subprocess command loop and synchronized profiler control. |
| `python/sgl_jax/srt/speculative/standalone_draft_engine.py` | Draft producer, single-step pipelining, device token/metadata handoff, and cohort compaction. |
| `python/sgl_jax/srt/speculative/standalone_draft_state.py` | Per-request active chain, `(accepted_length, bonus_token)` branch tree, and in-flight node retention. |
| `python/sgl_jax/srt/speculative/standalone_draft_kv.py` | Reference-counted shared prefix KV pages, private tail-page copies, and batched reclamation. |

## Round Dataflow (`ssd` Mode)

1. **Open & Plan**: Target registers eligible greedy requests with `OpenRequest` and sends each verification round's candidate window via `PlanBatchRequest`. Batches of at most 16 requests wait for complete neural proposals (including active-prefix repair on branch misses).
2. **Branch Expansion & Pipelining**: Draft ranks local top-2 tokens across vocabulary shards, predicts next-round branches for each configured acceptance length (`0..K` by default, or `--speculative-ssd-branch-accept-lengths`), shares immutable full KV pages via reference counting, copies partial tail pages on device, and pipelines at most one device-handoff continuation step ahead.
3. **Verification & Promotion**: Target verifies `[anchor, *candidates]` in one packed `AotDispatcher` call, trims rejected Target KV slots, and immediately sends `OutcomeMessage`. Draft promotes a matching branch (retaining any in-flight sibling nodes until their futures drain) or repairs from the confirmed prefix.

## Example Launch (`ssd` Mode)

```bash
python -m sgl_jax.launch_server \
  --model-path Qwen/Qwen3-32B \
  --device tpu \
  --dtype bfloat16 \
  --attention-backend fa \
  --tp-size 4 \
  --device-indexes 0 1 2 3 \
  --page-size 128 \
  --speculative-algorithm STANDALONE \
  --speculative-draft-model-path Qwen/Qwen3-0.6B \
  --speculative-standalone-mode ssd \
  --speculative-num-draft-tokens 4 \
  --speculative-eagle-topk 1 \
  --speculative-num-steps 3 \
  --speculative-draft-device-indexes 6 7
```

## Local CPU AOT Smoke Test

```bash
USE_DEVICE_TYPE=cpu JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 \
SGLANG_JAX_AOT_DISPATCH=1 uv run --project python \
python benchmark/ssd/cpu_aot_smoke.py --output-dir /tmp/ssd-cpu-aot
```
