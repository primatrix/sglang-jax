# Standalone and SSD profiling scopes

These scopes cover both standalone speculative decoding modes, including the
shared EAGLE3 implementation used by the serial worker. They describe phases,
not Python filenames. Existing model/layer scopes remain nested below them.

## Reading the timeline

Host phases use `jax.profiler.TraceAnnotation` (or `annotate_function`). Device
operations use `jax.named_scope` **inside** each JIT. Host `submit` measures
preparation and dispatch, not device completion. `collect` includes waiting for
results. Neither scope inserts a synchronization just for profiling.

| Scope prefix | Meaning |
| --- | --- |
| `standalone/serial/draft/prefill` | Ingest the original prompt into the independent Draft model |
| `standalone/serial/draft/bootstrap_or_reuse` | Create the first chain or reuse the previously computed one |
| `standalone/serial/draft/recurrent` | Fused independent Draft chain on the device |
| `speculative/host/*` | Shared scheduler, batch preparation, Target verify and Draft launch/collection |
| `speculative/target/verify` | Fused Target model and acceptance computation |
| `speculative/verify/*` | Chain construction, attention metadata and acceptance selection |
| `speculative/relay/*` | Device-resident state passed between overlapping rounds |
| `standalone/ssd/target/round` | One asynchronous Target verification round |
| `standalone/ssd/target/select_candidates` | Select current-prefix candidates using the batch-size policy below |
| `standalone/ssd/target/wait_neural_candidates` | For batches up to 16, wait for complete neural candidates, including active-prefix repair |
| `standalone/ssd/target/prepare_verify` | Allocate Target slots and assemble its verification batch |
| `standalone/ssd/target/execute_verify` | Submit Target computation and collect token predictions |
| `standalone/ssd/target/prepare_cached_metadata` | Reuse unchanged device inputs and upload changed Target metadata |
| `standalone/host/collect_predictions` | Materialize model predictions; includes completion and transfer waiting |
| `standalone/ssd/target/accept_predictions` | Accept the matching prefix and select recovery/bonus tokens |
| `standalone/target/commit_and_send_outcome` | Update confirmed tokens and send the outcome to Draft |
| `standalone/ssd/target/{enqueue_command,wait_event,apply_event}` | Target side of the process protocol |
| `standalone/ssd/draft/{wait_command,handle_command}` | Draft command thread; command type is trace metadata |
| `standalone/ssd/draft/receive_plan_batch` | Apply one Target batch's plans under one producer lock |
| `standalone/draft/apply_target_outcome` | Match/promote a branch or arrange prefix repair |
| `standalone/ssd/draft/schedule` | Plan future branches, reclaim dead rows and select the next batch |
| `standalone/ssd/draft/wait_for_work` | Intentional producer sleep when no row can advance |
| `standalone/ssd/draft/prepare_batch` | Reserve slots, copy private KV tails and build the model batch |
| `standalone/draft/kv/*` | Prefix inheritance, slot reservation, rollback and page release |
| `standalone/draft/kv/release_batch` | Reclaim dead branches with one allocator free-list merge; nested `release_pages` retains per-node reference counting |
| `standalone/ssd/draft/copy_kv` | Host dispatch of batched private tail-page copies |
| `standalone/ssd/kv/copy_private_pages` | Device-side KV copies |
| `standalone/ssd/draft/submit_step` | Prepare and dispatch one forward; the next step can consume its device token future |
| `standalone/ssd/draft/reuse_decode_metadata` | Reuse device page/row mapping and the preceding step's device-generated lengths, positions and slots; no metadata upload |
| `standalone/ssd/draft/rebuild_metadata` | Build/upload metadata on entry, after prefix extend, at a page boundary or after changing the cohort |
| `standalone/ssd/draft/prepare_next` | Reserve the next step's slots and prepare metadata while the current step runs |
| `standalone/ssd/draft/compact_cohort` | Prepare and dispatch a small device gather for surviving rows without draining the current forward |
| `standalone/ssd/draft/compact_tokens` | Device token-row gather; its source/destination shapes do not affect the model executable |
| `standalone/ssd/draft/collect_step` | Receive one step's predictions after submitting at most one continuation |
| `standalone/ssd/draft/accept_predictions` | Validate request generation/prefix and retain useful in-flight results |
| `standalone/ssd/draft/{publish_candidates,enqueue_candidates,enqueue_branch}` | Publish this round and predicted future branches |
| `standalone/ssd/draft/step/{extend_prefix,decode_token}` | One independently dispatched model forward, with shared EAGLE3 attention metadata construction |
| `standalone/ssd/draft/step/device_token_handoff` | Consume the preceding JIT's ranked token directly on device |
| `standalone/ssd/draft/step/advance_decode_metadata` | Compute the next decode's lengths, positions and slots in the existing model JIT |

Within the serial recurrent device scope, `extend_prefix` ingests the
confirmed/repaired prefix; `decode_step_1`, `decode_step_2`, etc. remain unrolled
inside one JIT. SSD instead dispatches one forward per JIT invocation, reusing
the compiled decode executable across depths. `select_candidates` remains fused
with each forward. Shared metadata builders do not mean SSD's Target scheduler
uses EAGLEWorker.

With three candidates per verification window, the active path predicts a
fourth token only when needed to construct the all-accepted (`acc_len=3`) bonus
branch. Once a branch's recovery/bonus token is known, **every branch**, including
`acc_len=3`, needs three forwards to produce its next three candidates. Prefix
repair/prefill can require additional batches. Omitting the all-accepted outcome
also removes the active path's bonus-only forward.

SSD queues at most one continuation before collecting and publishing the
current step. Token and KV futures preserve device dependencies without a Host
token round trip. Each boundary checks the latest Target outcome. Already
submitted work drains before KV can be reclaimed. If some rows retire or reach
their candidate limit, a small device gather selects the surviving token futures
and the smaller batch is submitted before collecting the current step. Completed
branches do not run an extra masked forward alongside the active path. When no
row can continue, or prepared work becomes stale, the pipeline drains and returns
to the scheduler. Lookahead remains bounded to one forward.

Stable decode batches reuse their page table, row mapping and logits metadata.
The current model JIT also returns the next lengths, positions and KV slots.
Within private partial pages, Host reservation only records the already-owned
slot; it bypasses the general page allocator. Crossing a page, changing rows or
switching from prefix extend to decode rebuilds metadata. No global cache spans
unrelated requests or relies on recycled request row IDs. Single-token recurrent
attention uses RPA's DECODE range (`[N,N,N]` cumulative endpoints), including the
shared serial/EAGLE3 metadata helper.

`draft_step_handoffs` counts device-token continuations;
`draft_cohort_compactions` counts launches with fewer live rows;
`draft_handoff_repaddings` counts extend-to-decode handoffs that resize the
ranked-token future without changing the live rows;
`draft_host_metadata_reuses` counts prepared batches sharing the Host mapping;
`draft_device_metadata_reuses` counts submissions reusing device metadata.
Prepared Host reuse can be discarded before submission. `draft_forward_us`
sums per-step host-observed latency and can overlap. These changes still need
TPU profile measurements; local tests do not establish the remaining gap size.

## SSD Target metadata and plan submission

The local, DP1 Qwen3 verification path reuses the shared speculative forward
and logits metadata builders. Forward and attention share `seq_lens`; forward
and logits share `extend_seq_lens`. A bounded cache keeps one immutable Host
snapshot and device value per field. Values, dtype and sharding are checked on
each use, so page changes, different row order and recycled request slots do not
reuse stale metadata. Changed inputs use a single local `device_put` per field.
FlashAttention consumes its compact page table and does not upload the unused
token-sized `ForwardBatch.cache_loc`; native CPU attention retains that input.
LoRA, other attention backends and meshes spanning hosts retain the ordinary
preparation path. Model execution, greedy selection and acceptance are unchanged.

Snapshots expose `verify_metadata.uploaded_arrays`, `uploaded_bytes` and
`reused_arrays`. Reuse counts include sharing between metadata consumers within
one round, not only reuse across rounds. Host metadata construction still runs;
this cache removes redundant uploads rather than all preparation work.

Target sends all `PlanRequest` records for one verification batch in a single
`PlanBatchRequest`, before dispatching its model. Draft applies them under one
condition lock, retaining round/generation validation and preventing the producer
from scheduling a partially applied plan batch. Outcomes remain per request.
CPU metadata tests and reduced-Qwen3 AOT check correctness; TPU bubble reduction
must be measured separately with warmed ten-step profiles.

## Complete neural candidates for small SSD batches

SSD verification batches with **at most 16 requests** (including BS1/4/16)
require the complete neural proposal for each request's candidate budget.
The usual budget is three tokens; remaining output/context capacity and the
batch token budget can shorten it. A fully ready outcome-cache hit proceeds
immediately. A partial/in-flight hit waits for its remaining tokens. A missed
outcome, including a wrong recovery token or omitted acceptance-length branch,
repairs the active path using the actual confirmed prefix and valid shared KV.
Target waits for those neural predictions before dispatching verification.
Neither an elapsed `--speculative-ssd-wait-ms` nor an empty/partial publication
permits n-gram fallback on this path. Requests with zero candidate budget do not
wait. Draft failure, process exit or request replacement raises an error instead
of silently advancing verification.

Candidate generation and round checks remain in force. A late ancestor result
is reusable only if its complete confirmed prefix matches; old errors cannot
mark a newer round as failed. The producer yields speculative continuations
when a different active path needs candidates, drains already submitted work,
then returns to active-row-first scheduling. It does not cancel device work or
reclaim in-flight KV early.

Target counters `ssd_neural_wait_batches`, `ssd_neural_wait_requests` and
`ssd_neural_wait_us` measure actual waits; `ssd_neural_verify_batches` counts
verification batches under this policy. Draft's `draft_active_priority_yields`
counts returns to scheduling to serve a missing active proposal. These waits
are algorithmic dependencies and should be separated from Host preparation
bubbles when reading profiles. Batches larger than 16 retain the existing
bounded-wait and n-gram fallback policy.

## Capture and compare

Warm up all measured shapes, then capture **10 Target scheduler steps**. For SSD,
start/stop both process profilers from Target control signals. The Draft may run
a different number of batches in that window. Capture control is experimental
instrumentation, separate from these permanent scope annotations.

Use a new profile directory for each configuration and preserve launch args,
source hashes, batch/concurrency limits and compilation counters. A concurrency
limit of 16 is not a promise of a fixed batch size throughout generation.

Inspect XLA modules and host phases together. Module gaps exclude leading and
trailing profiler startup/flush time; they are **not MXU utilization**. Queue
waits on a receiver thread can overlap useful work on the producer thread and
must not be added to device idle time. Likewise, a `schedule` span can contain a
nested `wait_for_work`; subtract the wait before interpreting scheduler CPU cost.

## Selective SSD branch experiments

`--speculative-ssd-branch-accept-lengths 2 3` precomputes only those two
outcomes. The length counts accepted Draft tokens and excludes the Target
bonus/recovery token; omitting the flag retains all outcomes. A skipped branch
still commits the verified Target output and repairs the active prefix.
Batches of at most 16 wait for the repaired neural proposal; larger batches
may use n-gram fallback under their bounded-wait policy. Neither policy skips
Target verification.

Compare `accepted_draft_length_*` and `verified_requests` counters with Draft
rows, neural candidate fraction, throughput and the profile's padded batch
shapes. A lower branch count need not produce a lower compiled batch bucket.

## Draft startup compilation

SSD limits its executable batch buckets to the configured request limit times
`1 + selected outcome count`. The request/KV pool retains its larger capacity
for ancestors and work that is still draining. With 16 requests and outcomes
`2 3`, the execution buckets are `1 2 4 8 16 32 48`, replacing `64 80` at the top.
Token buckets and prefix chunking are preserved.

Draft extend uses one padded row shape per token bucket, independent of the
number of live requests. The row shape is the batch bucket covering
`min(token_bucket, maximum_execution_batch)`. With the token buckets
`128 256 512 1024 2048` and an execution cap of 48, all five extend shapes use
48 padded rows. Zero-length rows do not allocate KV or publish candidates;
unused token slots retain the `-1` write sentinel. Tiny token buckets use
smaller row shapes to limit logits and page-metadata padding. Target verify
keeps its existing row bucketing.

Host-seeded decode and device-to-device continuation supply the same ranked-ID
array shape, dtype and sharding to the single-step executable. One decode
precompile per batch bucket therefore covers both inputs; no separate handoff
model precompile is needed. Extend-to-decode transitions resize the token
future with the same small gather used for cohort compaction, even if no live
row retires. Decode retains its fine-grained batch buckets.

For 16 requests and token buckets `128 256 512 1024 2048`, split-step startup
now warms 12 model entry/shape combinations with outcomes `2 3` (7 decode +
5 extend), down from 36. All outcomes need 13 (8 decode + 5 extend), down
from 42. These are shape counts, not measured startup seconds or exact XLA
compilation counts. Startup precompilation remains enabled. Larger padded
extend row shapes can increase logits and metadata work for small cohorts;
TPU latency and startup-time gains still need measurement.

Compaction warms small ranked-token gathers separately for reachable shrinking
bucket pairs (including unchanged padded buckets). Seven batch buckets need 28
tiny gather shapes; these contain no model or KV computation and do not increase
the 12 model entry/shape combinations above. Their precompile time is logged
separately. Metadata reuse adds no second model executable for steady decode.

Draft subprocess logs carry a `Draft` prefix. They report model/KV initialization,
the execution buckets, each precompile shape's start and duration, and the total
duration and JIT cache misses. A JIT dispatch cache miss can reuse a persistent
compiled executable, so it does not by itself prove a fresh XLA compilation.
