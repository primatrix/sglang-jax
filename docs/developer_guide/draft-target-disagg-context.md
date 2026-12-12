# Draft-Target Disaggregated Speculative Decoding Context

This document records the background, current code state, completed experiments, observed problems, and handoff boundaries for the `draft-target-disagg` project. It is intended for engineers who need to continue development or reproduce the experiments. Experiment names use the `draft-target-disagg` prefix.

## Current state

The active branch is `feat/ssd-disagg`. The latest commit is `90482d7b7`, already pushed to `origin/feat/ssd-disagg`. The worktree was clean before this document was added.

The latest remote optimization experiment, `exp-b00v4vn0tg`, was stopped at the user's request and its TPU service was cleaned up. No TPU experiment is running now.

The current code has the following behavior.

- Target and Draft use separate device meshes. The usual configuration places Target TP4 on devices 0, 1, 2, and 3, and Draft TP2 on devices 6 and 7. Devices 4 and 5 are unused.
- There is one HTTP server process. It contains the Target worker, Draft worker, Target scheduler thread, Draft producer thread, and message transport. This is not two independent HTTP services and is not PD disaggregation.
- SSD Draft reuses the existing EAGLE3 recurrent builder, attention metadata construction, and KV donation. SSD owns the asynchronous Target verification path, cross-worker protocol semantics, branch management, and KV page ownership.
- For batches of at most 16 requests, Target requires a complete neural candidate. If a candidate is incomplete, incorrect, or based on a mismatched active prefix, Draft must repair it from the actual confirmed prefix. This path does not silently fall back to n-gram candidates.
- The default and validated experimental `page_size` is 128. It affects the Target and Draft KV allocators, page tables, and attention metadata.
- Profiles normally capture only 10 warmed Target scheduler steps. The capture window must exclude profiler startup effects.

## Goals and constraints

The original goal was to reserve one `tpuv7x-8` on `gke-tpu-train-us-central1-2-prod`, run the current Standalone Draft and SSD implementations, compare normal decode, Standalone, and SSD for score and throughput, and save XProf profiles.

The fixed constraints are as follows.

- Target model `Qwen/Qwen3-32B`.
- Draft model `Qwen/Qwen3-0.6B`.
- BF16, greedy decoding, random seed 42, and thinking disabled.
- GSM8K comparisons use the same saved set of 16 questions.
- A separate fixed-token workload uses `input_ids=[42]` and ISL/OSL=`1/1024` for profiles and short throughput tests.
- Every result must distinguish output throughput, score, accepted length, neural candidate fraction, Target/Draft compilation misses, and n-gram candidate count.
- Complete neural candidate repair must remain enabled for the relevant small-batch paths. N-gram fallback must not be mixed into their correctness conclusions.

## Algorithm and execution flow

### Standalone serial path

The intended Standalone semantics are Draft first, followed by Target verification. The two stages may run serially, but requests should still form a batch at each candidate depth. The early `_serial_generate` implementation called Draft separately for every request. At concurrency 16 this produced about 1,920 single-row Draft forwards, while a properly batched serial path should need roughly one multi-row forward per candidate depth.

This explains why the early Standalone TP8 throughput looked implausibly low. The issue was missing request-level Draft batching, rather than an extremely low Draft acceptance rate. The later batching repair was validated through CPU and AOT checks, but TPU resources were queued before a complete new TP8 comparison was completed.

### SSD path

SSD advances Target and Draft asynchronously on separate devices. Each request tracks an active node, confirmed tokens, candidate tokens, prediction caches, branch nodes, and KV page ownership.

A typical round proceeds as follows.

1. Target sends a batch of plans for the current candidate window.
2. The Draft producer applies the plans, promotes a completed matching branch, or schedules repair from the actual confirmed prefix.
3. Draft advances the active path and may prepare branches for the next round before the current result arrives.
4. Target verifies the candidates and produces the complete output token list, accepted length, and recovery or bonus token.
5. After trimming Target KV and obtaining the complete output, Target sends one Outcome immediately. Draft can begin promotion or repair at once.
6. Later Target commit bookkeeping only advances state and does not send the same round's Outcome again.

The current lookahead is bounded to one continuation. Submitted device work must drain before its KV can be released or reused. Candidate and KV reuse must validate the request generation, complete confirmed prefix, page mapping, and row mapping.

### Accepted length and branches

`branch_accept_lengths` counts accepted Draft tokens and excludes the Target recovery or bonus token. With the default three-token candidate window, the implementation plans branches for `acc_len=0,1,2,3`. `acc_len=3` is the all-accepted bonus path. Passing `2 3` on the command line keeps only two branch outcomes. It does not mean that final output lengths are limited to 2 or 3.

The selective branch experiment regressed at low concurrency and gave a small gain at high concurrency, so it was not made the default. Complete branch planning remains the default path.

## Experiment history and main results

### Early GSM8K results and corrections

The early experiments used the same v7x-8 and the same 16 seed-42 GSM8K questions. Historical tables contain TP8 Standalone, SSD TP4+TP4, and normal decode results, but those runs used different commits, candidate sources, and scheduling implementations. They must not be treated as one controlled speed comparison.

The two most important corrections were the missing cross-request Draft batching in the early Standalone path and n-gram fallback in some early SSD measurements. The original reports remain available, but their numbers do not establish a fair neural-Draft comparison.

Other confirmed early problems were as follows.

- At Standalone TP8 concurrency 16, effective Draft rows remained close to one, showing that requests were not merged into Draft batches.
- In some early SSD measurements, the Draft forward count did not increase and candidates came mainly from n-gram fallback. Those runs cannot evaluate the independent Draft model.
- A speculative output truncation bug allowed some attempts to return more than 1,024 tokens. Commit `a18e7da98` fixed the finished length, returned content, and completion token while retaining raw output IDs for KV reclamation.

### Standalone TP4, SSD TP4+TP4, and host reclamation

Experiment `exp-33ozcf3ufd` compared Standalone TP4 and SSD TP4+TP4 on the same class of seed-42 GSM8K workload. This run primarily validated namescopes, KV reclamation, and profile accounting.

| Configuration | Concurrency 1 | Concurrency 4 | Concurrency 16 |
| --- | ---: | ---: | ---: |
| Standalone TP4 | 278.93 | 755.55 | 1509.70 |
| SSD scopes baseline | 220.98 | 598.97 | 1128.73 |
| SSD batched KV reclamation | 219.74 | 624.37 | 1157.89 |

The batched KV reclamation change uses the allocator's free-group API to merge the free list once for a group of dead branches instead of once per node. It reduced Draft host reclaim overhead, but did not remove Target host preparation or Draft branch preparation bubbles.

KV-copy fusion was rejected as a separate ablation. It removed one dispatch, but concurrency-16 throughput stayed flat and the sampled Draft module gap increased. It is not part of the selected implementation.

### Fixed token 42, BS1 SSD optimization

The target workload was Target TP4, Draft TP2, input token 42, and 1,024 output tokens. This workload is useful for fast iteration and is not equivalent to random input or GSM8K.

For `exp-cs2pgt2spi` / `art-8yi69dfx70`, the final packed Target metadata run reached about 358.26 tok/s in aggregate across two independent service starts. The later early-Outcome and Draft-handoff runs produced the following representative results.

| Variant | Median throughput | Aggregate throughput | Minimum single run |
| --- | ---: | ---: | ---: |
| `03-early-outcome` | 371.88 | 366.60 | 351.75 |
| `04-early-outcome-repeat` | 368.03 | 363.55 | 347.70 |

Both groups produced the same output hash as the baseline. `ssd_early_outcome_sends` was 1,799, and Target/Draft compilation misses were zero. Early Outcome clearly helped BS1, but it is incorrect to claim that every individual run exceeded 350 tok/s. The 347.70 tok/s minimum must remain visible in the report.

### Selective branch experiment

Experiment `exp-ozx46bwc1d` tested `--speculative-ssd-branch-accept-lengths 2 3`.

| Concurrency | All branches | Only 2/3 | Change |
| ---: | ---: | ---: | ---: |
| 1 | 225.65 | 199.00 | -11.81% |
| 4 | 637.90 | 589.99 | -7.51% |
| 16 | 1173.00 | 1222.46 | +4.22% |

Keeping only 2/3 reduces logical Draft rows, but at low concurrency it also reduces candidate supply and lowers throughput. Keep this as an explicit ablation option rather than the default policy.

### Random ISL/OSL=1/1024 comparison

The experiment directory is `work_dirs/draft-target-disagg-random-1-1024-20261211`. Every request has one input token and 1,024 output tokens. This run measures decode behavior and has no accuracy score.

| BS | Normal decode TP8 | Standalone TP8 | SSD TP4+TP2 |
| ---: | ---: | ---: | ---: |
| 1 | 158.25 | 317.02 | 210.33 |
| 2 | 324.99 | 455.22 | 316.90 |
| 4 | 624.71 | 720.82 | 506.43 |
| 8 | 955.51 | 1170.35 | 799.50 |
| 16 | 1665.32 | 1915.29 | 1113.39 |

SSD pure-Draft accepted length was approximately 1.83, 1.84, 1.83, 2.02, and 2.02 across BS1, 2, 4, 8, and 16. At BS16, neural-candidate waiting accumulated about 70.14 seconds, or roughly 52.79% of measurement time. A high accepted length therefore does not imply that the next candidate was ready in time. Candidate supply remains a major SSD issue.

### Latest TP4+TP2 direction

In the later `exp-wuwj0a6qrh` run, all-branch TP4+TP2 reached about 1,233.57 tok/s median at concurrency 16. The three all-branch repetitions were approximately 1,233.57, 1,221.41, and 1,238.46 tok/s. The simultaneous 2/3-only group reached about 1,217.31 tok/s median, again supporting all branches as the default.

These TP4+TP2 results used different source versions and device layouts from the TP4+TP4, Standalone TP4, and Standalone TP8 runs. They are directional evidence and do not isolate the contribution of TP2 by itself.

## Profile observations and bubble attribution

Profiles capture 10 warmed Target scheduler steps. The XLA module gap is measured on one local TPU device from the first to the last module, excluding leading and trailing profiler idle time. It is not MXU utilization and is not the total hardware idle rate.

### Capture timing problem

The earliest SSD BS1 profile showed a roughly 184 ms `wait_neural_candidates` interval. The Draft command thread synchronously executed `jax.profiler.start_trace()`, while Target had already sent Plan and Outcome messages. Those messages accumulated in the Draft command queue. This bubble was mainly caused by profile startup and must not be used as a steady-state algorithm bubble.

Commit `ef7a1bd22` added Draft profiler start/stop acknowledgements and a Target ready barrier. Future captures must wait for both profilers to become ready, then confirm that both flush to `profile_status=idle`. The xplane files and TPU module tracks must also be non-empty.

### Draft continuous steps and cohort switches

Profiles show that consecutive Draft continuation steps usually have a step-to-step gap near 0.01 ms. The launch-next-step-before-collect mechanism is therefore working. The larger gaps occur when execution returns to full scheduling after a cohort switch.

A typical restart path contains the following operations.

- Collect the previous step.
- Release dead branch KV pages.
- Inherit a common prefix and reserve slots for active and branch nodes.
- Run `copy_private_pages` when a partial page needs private ownership.
- Rebuild the batch, page table, and logits metadata.
- Submit the next Draft forward.

In the BS1 profile, the median Draft restart gap was about 2.44 ms, and the BS2 median was about 2.71 ms. Metadata rebuild averaged about 0.58 ms, while the reuse path averaged about 0.009 ms. Reuse coverage was still limited. The main optimization target is to carry stable page and row mappings across cohort switches and avoid repeated small-array uploads and full scheduling.

### Target bubble

Target module gaps were about 30% to 32% in several profiles. The standalone argmax kernel itself took only about 0.04 ms and cannot explain multi-millisecond round gaps. The larger path includes candidate waiting, Target metadata preparation, small-array uploads, completion notifications, host verification, and the next dispatch.

Commit `bfcc44734` packs Target verification metadata into one upload. In the fixed-token-42 profile, median metadata host time fell from about 1.10–1.23 ms to about 0.286–0.289 ms. Target forward time remained about 7.9 ms.

### `copy_private_pages`

`copy_private_pages` gives a branch a private writable page for a partial KV tail. This prevents sibling branches from overwriting shared writable tail pages. It cannot simply be removed unless KV ownership is redesigned or later writes are proven to be non-conflicting.

In the historical BS1 profile, device copy consumed about 7% of Draft module time. It is worth optimizing, but it cannot explain the full 2–3 ms cohort restart gap and cannot explain the 184 ms profiler-startup anomaly.

The current commit computes safe source and destination sorting and uniqueness flags outside JIT and passes them as static arguments to the JAX scatter fast path. This change has CPU test evidence only. It has not yet had an independent TPU A/B measurement, so no end-to-end gain should be claimed.

## Merged changes

### Code commits

| Commit | Content |
| --- | --- |
| `fc0cfac19` | Reduced Draft precompile variants and recorded startup timing |
| `22867b339` | Reused decode metadata and compacted live Draft rows |
| `15c3691b1` | Shared Draft extend executables across live batch sizes |
| `189409168` | Required complete repaired neural proposals for small batches |
| `a18e7da98` | Fixed speculative output exceeding `max_new_tokens` |
| `ef7a1bd22` | Fixed profile start/stop handshaking and flush timing |
| `bfcc44734` | Packed Target verification metadata upload |
| `90482d7b7` | Added Draft handoff, early Outcome, and copy-page fast path |

### Latest commit `90482d7b7`

The latest commit does the following.

- When Draft decode page mapping, row mapping, and batch shape are stable, it reuses the existing base metadata and refreshes only lengths, positions, and output cache locations.
- When live rows form a contiguous prefix, it uses an explicitly sharded device slice handoff to avoid a small device gather.
- After Target verification trims KV and obtains the complete output token list, it sends one `OutcomeMessage` immediately.
- `commit()` checks `outcome_sent_round` to prevent duplicate sends for the same round.
- `copy_private_pages` computes safe scatter fast-path flags outside JIT and uses them as static JIT arguments.
- Tests cover early Outcome, duplicate suppression, accepted/recovery tokens, page copies, KV ownership, cohort compaction, and metadata reuse.

## Known problems and risks

1. Historical low Standalone throughput is not a fair neural-Draft baseline until cross-request Draft batching is reconfirmed.
2. TP4+TP2 uses only six devices, leaving devices 4 and 5 unused. Differences from TP4+TP4 and TP8 include TP layout, communication, and source-version changes.
3. Complete neural candidate repair for BS1, BS4, and BS16 intentionally waits for candidates. This is a correctness dependency and exposes Draft scheduling bubbles. N-gram fallback must not hide this wait.
4. `branch_pending_hits` means that a branch prefix matched but its branch tokens were not fully computed. It is not accepted length and does not by itself prove that Draft is fast enough.
5. The `copy_private_pages` host scope covers dispatch and buffer updates, while the device copy is asynchronous. Their durations cannot be added directly.
6. Target and Draft traces use separate process time origins. Without additional synchronization, subtracting their timestamps does not provide communication latency.
7. XProf summaries lack embedded HLO module protos, so static-memory analysis and serving MFU are unavailable. Training MFU is not applicable to this serving trace.
8. Current short profiles contain only 10 steps, and Draft may execute a different number of batches during that window. Module gaps are useful for path diagnosis but are not long-run utilization.
9. `page_size=64` has not been validated on TPU. It doubles the page count for a 1,024-token sequence, increases page-table and boundary activity, reduces tokens per partial-page copy, and triggers new JIT and attention shapes. PD `disaggregation_mode` validates a minimum page size of 128, so standalone SSD behavior cannot be used to infer PD support.
10. The current copy scatter fast path has CPU test evidence only. TPU validation must confirm that the sorting and uniqueness promises match allocator-produced indices before comparing profile and throughput.

## Recommended next steps

1. Keep `page_size=128` as the baseline and measure `page_size=64` with a separate `JAX_COMPILATION_CACHE_DIR`. Record startup compile time, copy module time, metadata rebuild count, throughput, and output hash.
2. Validate the copy fast path and device trace first on fixed token 42, BS1, ISL/OSL=`1/1024`, then extend to BS4 and BS16.
3. Reduce per-node prefix scans, KV reserve/free operations, page-table rebuilds, and small-array uploads during Draft cohort switches. Prioritize stable row/page mapping reuse, then evaluate fixed rows with masks if the padding cost is acceptable.
4. Reduce Target per-round host metadata and completion-notification overhead. Focus on packed metadata, device futures, result collection, and next-round dispatch synchronization.
5. Continue analyzing the repair path. After an Outcome arrives, prioritize candidates needed by the active prefix and defer irrelevant branches when possible. Preserve complete neural candidate and KV ownership semantics.
6. Tune attention and KV copy kernels after the host dispatch, result collection, and cohort-switch costs are separately measured.

## Reproduction reference

The common fixed-token-42 SSD launch shape is shown below. Use the `run.py`, `benchmark-report.md`, and `provenance.json` in the experiment directory for the exact port, work directory, source archive, and revision.

```bash
python -m sgl_jax.launch_server \
  --model-path Qwen/Qwen3-32B \
  --device tpu \
  --dtype bfloat16 \
  --attention-backend fa \
  --random-seed 42 \
  --disable-radix-cache \
  --mem-fraction-static 0.75 \
  --max-running-requests 4 \
  --max-total-tokens 16384 \
  --page-size 128 \
  --context-length 2048 \
  --chunked-prefill-size 128 \
  --precompile-token-paddings 128 \
  --precompile-bs-paddings 1 2 4 5 \
  --tp-size 4 \
  --device-indexes 0 1 2 3 \
  --speculative-algorithm STANDALONE \
  --speculative-draft-model-path Qwen/Qwen3-0.6B \
  --speculative-standalone-mode ssd \
  --speculative-num-draft-tokens 4 \
  --speculative-eagle-topk 1 \
  --speculative-num-steps 3 \
  --speculative-draft-device-indexes 6 7
```

Warm up before profiling, then capture 10 Target scheduler steps. Check all of the following.

- Target and Draft profile status both return to `idle`.
- Each target trace contains an `.xplane.pb` or equivalent trace file.
- TPU device module tracks are non-empty.
- The capture has no compilation misses.
- The remote service and experiment are stopped only after artifacts are preserved, including profiles, launch arguments, source hashes, and counters.

## Artifact index

- Fixed-token-42 BS1 final report `work_dirs/draft-target-disagg-token42-bs1-20261211/report-zh.md`
- Fixed-token-42 benchmark report `work_dirs/draft-target-disagg-token42-bs1-20261211/benchmark-report.md`
- Random ISL/OSL=1/1024 report `work_dirs/draft-target-disagg-random-1-1024-20261211/report.md`
- SSD TP4+TP2 bubble analysis `work_dirs/draft-target-disagg-tp4-tp2-bubbles-20261211/report.md`
- SSD profile analysis `work_dirs/draft-target-disagg-random-1-1024-20261211/ssd-profile-analysis/report.md`
- Standalone batching diagnosis `work_dirs/draft-target-disagg-20261210/serial-throughput-diagnosis.md`
- Profile namescope reference `docs/features/standalone_profiling.md`
- Speculative decoding architecture `docs/architecture/09-speculative-decoding.md`

## Current validation

The latest commit `90482d7b7` passed 114 focused CPU tests. Pre-commit hooks for the changed Python files also passed, including AST checks, isort, ruff, black, codespell, and mypy. The tests cover Draft split steps, cohort compaction, repair, KV page ownership, early Outcome, page copy, and metadata reuse.

These CPU and AOT results establish control-flow and data-structure correctness. They do not replace a TPU A/B test for page size, the scatter kernel, or end-to-end throughput. The next TPU experiment must record compile time and counters again and keep the profile window to 10 steps.
