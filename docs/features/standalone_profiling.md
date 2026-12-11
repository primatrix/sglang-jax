# Standalone and SSD profiling scopes

These scopes cover both standalone speculative decoding modes, including the
shared EAGLE3 implementation used by the serial worker. They describe phases,
not Python filenames. Existing model/layer scopes remain nested below them.

## Reading the timeline

Host phases use `jax.profiler.TraceAnnotation` (or `annotate_function`). Device
operations use `jax.named_scope` **inside** the shared JIT. Host `submit` measures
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
| `standalone/ssd/target/select_candidates` | Read ready neural candidates, bounded wait, or n-gram fallback |
| `standalone/ssd/target/prepare_verify` | Allocate Target slots and assemble its verification batch |
| `standalone/ssd/target/execute_verify` | Submit Target computation and collect token predictions |
| `standalone/ssd/target/accept_predictions` | Accept the matching prefix and select recovery/bonus tokens |
| `standalone/target/commit_and_send_outcome` | Update confirmed tokens and send the outcome to Draft |
| `standalone/ssd/target/{enqueue_command,wait_event,apply_event}` | Target side of the process protocol |
| `standalone/ssd/draft/{wait_command,handle_command}` | Draft command thread; command type is trace metadata |
| `standalone/draft/apply_target_outcome` | Match/promote a branch or arrange prefix repair |
| `standalone/ssd/draft/schedule` | Plan future branches, reclaim dead rows and select the next batch |
| `standalone/ssd/draft/wait_for_work` | Intentional producer sleep when no row can advance |
| `standalone/ssd/draft/prepare_batch` | Reserve slots, copy private KV tails and build the model batch |
| `standalone/draft/kv/*` | Prefix inheritance, slot reservation, rollback and page release |
| `standalone/draft/kv/release_batch` | Reclaim dead branches with one allocator free-list merge; nested `release_pages` retains per-node reference counting |
| `standalone/ssd/draft/copy_kv` | Host dispatch of batched private tail-page copies |
| `standalone/ssd/kv/copy_private_pages` | Device-side KV copies |
| `standalone/ssd/draft/{submit,collect}` | Dispatch the chain and receive its predictions |
| `standalone/ssd/draft/accept_predictions` | Validate request generation/prefix and retain useful in-flight results |
| `standalone/ssd/draft/{publish_candidates,enqueue_candidates,enqueue_branch}` | Publish this round and predicted future branches |
| `standalone/ssd/draft/recurrent` | SSD's use of the shared EAGLE3 recurrent executable |

Within a recurrent device scope, `extend_prefix` ingests the confirmed/repaired
prefix; `decode_step_1`, `decode_step_2`, etc. are the unrolled predictions.
`select_candidates` identifies ranking. These names do not split the JIT into
separate dispatches. SSD still owns its asynchronous branch protocol; shared
recurrent scopes do not mean its Target scheduler uses EAGLEWorker.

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
still commits the verified Target output, repairs the active prefix, and uses
the existing n-gram fallback until neural candidates are ready. It does not
skip Target verification or force n-gram tokens when a neural continuation is ready.

Compare `accepted_draft_length_*` and `verified_requests` counters with Draft
rows, neural candidate fraction, throughput and the profile's padded batch
shapes. A lower branch count need not produce a lower compiled batch bucket.
