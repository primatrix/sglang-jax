# Standalone and SSD Profiling Scopes

Host phases use `jax.profiler.TraceAnnotation` (or `annotate_function`), and device phases use `jax.named_scope` inside JIT executables. Neither inserts extra device synchronization.

## Trace Scopes

| Scope | Meaning |
| --- | --- |
| `standalone/serial/draft/{prefill,bootstrap_or_reuse,recurrent}` | Serial standalone Draft prompt ingestion, bootstrap, and fused recurrent chain |
| `speculative/host/*` | Shared scheduler, batch preparation, Target verify, and Draft launch/collection |
| `speculative/target/verify`, `speculative/verify/*`, `speculative/relay/*` | Fused Target verification, chain metadata, acceptance, and overlap relay buffers |
| `standalone/ssd/target/round` | One asynchronous SSD Target verification round |
| `standalone/ssd/target/{select_candidates,wait_neural_candidates}` | Candidate selection and strict neural-candidate wait (for batches `<= 16`) |
| `standalone/ssd/target/{prepare_verify,pack_metadata,pack_metadata_direct}` | Target slot reservation and packed metadata preparation |
| `standalone/ssd/target/{execute_verify,forward_and_select,unpack_metadata}` | Target `AotDispatcher` forward + greedy selection and in-JIT metadata unpack |
| `standalone/host/collect_predictions` | Host wait and transfer for model predictions |
| `standalone/ssd/target/{accept_predictions,trim_rejected_kv}` | Greedy prefix acceptance, Target KV rollback, and early `OutcomeMessage` send |
| `standalone/target/{open_request,commit_and_send_outcome,discard_request}` | Request lifecycle transitions on Target |
| `standalone/ssd/target/{enqueue_command,wait_event,apply_event}` | Target IPC transport operations |
| `standalone/ssd/draft/{wait_command,handle_command,receive_plan_batch}` | Draft subprocess command handling |
| `standalone/draft/apply_target_outcome` | Branch promotion or active-prefix repair on Target outcome |
| `standalone/ssd/draft/{schedule,wait_for_work,prepare_batch}` | Producer scheduling, idle wait, and batch/KV preparation |
| `standalone/draft/kv/{inherit_prefix,reserve_slots,cancel_reservation,trim_suffix,release_pages,release_batch}` | Reference-counted Draft KV page management |
| `standalone/ssd/draft/copy_kv`, `standalone/ssd/kv/copy_private_pages` | Host dispatch and device execution of private tail-page copies |
| `standalone/ssd/draft/{submit_step,reuse_decode_metadata,rebuild_metadata}` | Single-step Draft dispatch and metadata reuse/rebuild |
| `standalone/ssd/draft/{prepare_next,compact_cohort,resize_token_handoff,compact_tokens}` | Bounded 1-step lookahead preparation and device token-future compaction |
| `standalone/ssd/draft/{collect_step,accept_predictions,publish_candidates}` | Prediction collection, validation, and candidate publication |
| `standalone/ssd/draft/step/{extend_prefix,decode_token,device_token_handoff,advance_decode_metadata}` | Device scopes inside `standalone_draft_step` |

## Host Timeline (`SGLANG_SSD_TIMING=1`)

Setting `SGLANG_SSD_TIMING=1` enables a bounded, lock-protected `time.monotonic_ns()` host event buffer (`standalone_timing.py`) across the Target and Draft processes on the same host. No file I/O runs during model steps; `timing-target.json` and `timing-draft.json` are written when profiling stops.

## Profiling Capture Notes

- Warm up all measured batch shapes before starting a capture window (typically 10 Target steps).
- `SchedulerProfilerMixin` synchronizes Draft trace start and flush via `ProfileRequest` / `ProfileResult` so profiler initialization does not introduce synthetic candidate-wait bubbles.
