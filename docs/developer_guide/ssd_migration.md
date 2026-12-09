# SSD 迁移到 SGLang-JAX

项目从 SGLang-JAX 本地 `main` 的 `ae890f343` 开始。这里保存 SSD 的协议、实现入口和 TPU 验收计划。TorchTPU 跑分和复现方式见 [SSD 历史实验](ssd_torchtpu_experiments.md)。SGLang-JAX 的 SSD 运行时代码待实现。

## 目标与第一阶段范围

在同一台 TPU v7x 上，让独立 Draft 在 Target 验证当前草稿时提前生成下一轮候选。首版使用 Qwen3-32B Target、Qwen3-0.6B Draft、BF16、greedy、每轮最多三个候选。先验证一个 Target TP2 加一个 Draft TP1，再测同一个 Target TP2 加两个 Draft TP1。后者将 `acc_len=0/1` 和 `2/3` 分给两个 Draft，总预算始终为四条分支。概率采样、跨机部署和 Prefill/Decode 分离留给后续阶段。

## 每轮数据流

1. Target 首次发送请求时附带完整前缀。后续更新发送请求 ID、消息 ID、轮次、接受长度、Target 产生的 bonus token 和已确认长度。请求完成、取消、抢占或超时时，发送清理消息。遇到状态不匹配时，用已确认前缀重新同步。
2. 每个 Draft 独立管理模型和 KV。以 `(request_id, round_id, acc_len, bonus_token)` 定位分支。已确认前缀页允许在同一 Draft 内复用，分支写入共享尾页前执行 copy-on-write。每个接受长度先保留一条分支，bonus 候选可从已验证历史或 Draft 打分取得。
3. Target 结果到达时，Draft 立即返回精确分支中已就绪的候选。缺少的部分可用同接受长度分支或 n-gram 补齐，也允许缩短草稿。候选由 Target 的 greedy verify 验证，实际输出由 Target 决定。按 ID、轮次和已确认长度校验回复，迟到或过期的回复应丢弃。
4. 双 Draft 模式由命中长度对应的 Draft 回包。Target 选中的候选序列同步给另一侧，两边以同一序列为基础构建各自的下一轮分支。每个 Draft 的物理 KV 页编号只在本地有效。

## SGLang-JAX 接入位置

| 路径 | 接入工作 |
| --- | --- |
| `python/sgl_jax/srt/managers/scheduler.py` | 接收远端候选并按请求安排 verify，记录等待、轮询和过期时间。以现有正常与重叠事件循环为接入边界。 |
| `python/sgl_jax/srt/managers/scheduler_output_processor_mixin.py` | 从 verify 已提交的 token 中取得接受长度和 bonus，发送更新。请求结束时发清理消息。 |
| `python/sgl_jax/srt/speculative/base_worker.py`、`eagle_info.py` | 检查现有 greedy verify 能否接收外部线性候选。验证窗口同时包含候选和 bonus 位置，需显式验证长度与 padding 映射。 |
| `python/sgl_jax/srt/managers/tp_worker.py`、`model_executor/model_runner.py` | 在独立的 JAX mesh 上加载 Qwen3 Draft，复用模型加载和编译前向。将同一自回归深度已就绪的分支打包执行。 |
| `python/sgl_jax/srt/mem_cache/allocator.py`、`memory_pool.py` | 复用分页 KV 分配和请求槽位，验证分支裁剪、尾页复制及清理。 |
| `python/sgl_jax/srt/managers/tp_worker_overlap_thread.py`、`speculative/eagle_draft_worker.py` | 参考现有异步回传。设备中的候选继续作为下一步输入，CPU 同时准备已知元数据，异步取回少量 token ID 供回包。 |

现有 `STANDALONE` 路径作为同机放置的本地对照。远端 SSD 优先复用 Target verify、Qwen3 和分页 KV。单独计量 Draft 收包和推进状态的时间，避免 RPC 提前回包后，下一轮 lookahead 仍排在整个旧批之后。 [Speculative Decoding](../architecture/09-speculative-decoding.md) · [KV Cache](../architecture/07-kv-cache.md)

## 验收顺序

1. 在 SGLang-JAX 上跑通纯 Target 和 `STANDALONE` 的固定输入。针对纯 Target 的 greedy token 测试零接受、部分接受、全接受、EOS 和跨页拒绝。核对 TP2 的实际设备、KV 容量和偏移，区分 token 差异与性能结果。
2. 接入单 Draft，先实现请求轮次、线性候选验证、超时和取消清理，再加入按接受长度分支及部分回包。验证重复与乱序消息、KV 页引用回收和候选在真实前缀上的验证路径。
3. 在同一台 v7x-8 上顺序测单 Draft 与双 Draft。先沿用 seed 42 的 GSM8K 16 题，测 BS=1/4，再扩展到 BS=1/2/4/8/16 和固定单 token、随机长输入工作负载。BS=4 的 700 tok/s 是历史测量目标，适用性以原生 JAX 基线和运行布局为准。
4. 将预热、计时和 XProf 分开。按请求和轮次记录 verify、Draft 提交、设备执行、候选发布和 Target 读包。每次 Falcon 评估保存并检查 Draft XProf。记录吞吐、TTFT、TPOT P50/P95、接受长度、完整就绪率、回退率、两侧拓扑、代码 SHA、实验 ID 与产物。实验代码用本地签名提交。 [Benchmark and Profiling](benchmark_and_profiling.md)
