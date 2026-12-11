# SSD 迁移到 SGLang-JAX

项目从 SGLang-JAX 本地 `main` 的 `ae890f343` 开始。这里保存 SSD 的协议、实现入口和 TPU 验收计划。TorchTPU 跑分和复现方式见 [SSD 历史实验](ssd_torchtpu_experiments.md)。`STANDALONE` 是统一入口；其中 `serial` 在 Target 进程和 mesh 上同步执行 Draft，作为传统基线，`ssd` 使用独立 Draft 进程和异步多分支缓存。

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
| `python/sgl_jax/srt/managers/scheduler.py` | 启动 Target 侧 standalone client，接收候选并安排 verify；退出时关闭 Draft transport。 |
| `python/sgl_jax/srt/managers/scheduler_output_processor_mixin.py` | 从 verify 已提交的 token 中取得接受长度和 bonus，发送更新。请求结束时发清理消息。 |
| `python/sgl_jax/srt/speculative/standalone_worker.py` | Target 侧 verify、候选缓存和模式对应的 Draft transport。 |
| `python/sgl_jax/srt/speculative/standalone_protocol.py` | 固定的请求 key、round、candidate、outcome 和生命周期消息。 |
| `python/sgl_jax/srt/speculative/standalone_transport.py` | serial 的同进程同步 transport 和 SSD 的本地 spawn/queue transport；后续多 Target/Draft 路由替换这一层。 |
| `python/sgl_jax/srt/speculative/standalone_draft_process.py` | Draft 子进程命令循环；模型和 KV 不跨进程。 |
| `python/sgl_jax/srt/speculative/standalone_draft_engine.py` | serial 生成和 SSD producer/分支执行。 |
| `python/sgl_jax/srt/speculative/standalone_draft_state.py`、`standalone_draft_kv.py` | Draft 请求树、分支选择、分页 KV 引用及回收。 |

现有 `STANDALONE` 路径作为同机放置的本地对照。远端 SSD 优先复用 Target verify、Qwen3 和分页 KV。单独计量 Draft 收包和推进状态的时间，避免 RPC 提前回包后，下一轮 lookahead 仍排在整个旧批之后。 [Speculative Decoding](../architecture/09-speculative-decoding.md) · [KV Cache](../architecture/07-kv-cache.md)

## 验收顺序

1. 在 SGLang-JAX 上跑通纯 Target 和 `STANDALONE` 的固定输入。针对纯 Target 的 greedy token 测试零接受、部分接受、全接受、EOS 和跨页拒绝。核对 TP2 的实际设备、KV 容量和偏移，区分 token 差异与性能结果。
2. 接入单 Draft，先实现请求轮次、线性候选验证、超时和取消清理，再加入按接受长度分支及部分回包。验证重复与乱序消息、KV 页引用回收和候选在真实前缀上的验证路径。
3. 在同一台 v7x-8 上顺序测单 Draft 与双 Draft。先沿用 seed 42 的 GSM8K 16 题，测 BS=1/4，再扩展到 BS=1/2/4/8/16 和固定单 token、随机长输入工作负载。BS=4 的 700 tok/s 是历史测量目标，适用性以原生 JAX 基线和运行布局为准。
4. 将预热、计时和 XProf 分开。按请求和轮次记录 verify、Draft 提交、设备执行、候选发布和 Target 读包。每次 Falcon 评估保存并检查 Draft XProf。记录吞吐、TTFT、TPOT P50/P95、接受长度、完整就绪率、回退率、两侧拓扑、代码 SHA、实验 ID 与产物。实验代码用本地签名提交。 [Benchmark and Profiling](benchmark_and_profiling.md)


## 当前实现与本地验证

使用 `--speculative-algorithm STANDALONE` 启用 standalone Draft。
`--speculative-standalone-mode serial` 是默认同步路径：Draft 与 Target 共享进程和设备，
每轮先由 Draft 串行生成候选，再交给 Target verify。显式选择
`--speculative-standalone-mode ssd` 后在独立 Draft 子进程启动 producer、outcome branches 和
Target/Draft overlap。Target TP 来自 `--tp-size`；serial 的 Draft 使用同一 mesh，SSD 的 Draft TP
来自 Draft device indexes 的数量，并且两组设备必须互不重叠。
`--speculative-num-draft-tokens 4` 表示每个请求最多三个候选和一个 Target bonus，
完整窗口的固定 fan-out 为 `acc_len=0/1/2/3` 各一条。部分回包只准备实际窗口对应的结果。

Draft 保留每个位置的 top-2。拒绝位置排除当前候选后取最高分 token，
全接受位置额外执行一次 Draft forward 取得 top-1 bonus。主链达到候选长度后便开始
规划下一轮分支，Target 验证期间后台线程将可推进的主链与分支合并为一次 forward。
Target 返回的接受长度和真实 bonus 用于选择分支，完整或部分就绪的候选可供下一轮验证。
未命中时从真实确认前缀恢复，候选为空时尝试已确认历史的 n-gram，查不到则由 Target 推进。

KV 分配和释放全部由拥有 Draft engine 的 transport 执行；SSD 中该 owner 是 Draft 子进程。
分支共享完整且不可变的前缀页，未满尾页在私有页
重新计算。引用计数保护共享页，命中时保留原分支对象，未命中时建立新对象。
迟到 forward 仅允许向当前活跃节点发布，失效 KV 在 forward 完成后回收。

SSD 的 Target 与 Draft 使用 spawn 隔离，消息通过有界 multiprocessing queue 传输；serial
transport 在 Target 进程内同步处理相同消息。热路径不传 `Req`、JAX array 或 KV，只传
`RequestKey(client_id, rid, generation)`、`round_id`、候选 token、接受长度和 recovery token。
所有迟到消息按 key 和 round 丢弃。SSD 两个 TPU 进程在 PJRT 初始化前分别设置
`TPU_VISIBLE_CHIPS`、process bounds 和进程内本地设备索引；该拓扑设置尚未在真实 TPU 验证。

本地 CPU 测试使用真实 KV allocator 和受控模型输出，覆盖多请求 ragged verify、
所有接受长度与 bonus 映射、部分就绪命中、前向执行期间切换/丢弃、分页释放与分配失败。
这部分验证不包含 TPU kernel 执行与吞吐测量。当前在已提交 forward 执行期间提前准备下一步 decode 的 KV 槽、positions、
页表和 padding；少量 token ID 回到 CPU 后填入已准备的输入。设备端连续多步生成和双 Draft mesh
尚待后续实现。

### CPU AOT 验证

`benchmark/ssd/cpu_aot_smoke.py` 使用单层、256 词表的 dummy Qwen3 和 native attention，
在八个模拟 CPU 设备中划分 Target TP4 与 Draft TP2。复现命令如下。

```bash
USE_DEVICE_TYPE=cpu JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 \
SGLANG_JAX_AOT_DISPATCH=1 uv run --project python \
python benchmark/ssd/cpu_aot_smoke.py --output-dir /tmp/ssd-cpu-aot
```

本次验证通过两侧 BS=1/2/4/8/16 的 extend/decode，共 20 个模型 AOT executable，
重复执行输出一致，并通过真实模型 forward 完成四分支生成、全接受验证、缓存命中与回收。
脚本还通过正式 `StandaloneWorker` 运行同进程 serial transport 和 spawn SSD Draft transport，
验证 PID 归属、candidate/outcome 通信、分支提交、snapshot 和正常 shutdown。
输出目录保存 `report.json` 和 executable HLO。该检查发现并修复了 TP 词表分片上直接
调用 `lax.top_k` 的编译错误，现在只汇总各 shard 的局部 top-2 候选。

测试使用缩小配置及 dummy 权重。macOS arm64 环境未安装 TPU 编译支持，
TPU compile-only topology 查询失败，因此此结果不覆盖 TPU Pallas 编译、完整模型形状或性能。


### Draft 元数据预准备

Draft forward 和 top-2 提交后立即发起异步 host copy，然后 CPU 在收集 token 之前准备下一步
确定可继续的 decode 节点。预留的 KV 槽不计入 `processed`，因此新分支不能继承尚未执行的 KV。
下一批节点、请求对象、输入位置与预测位置完全匹配时填入 token 并复用元数据；发生请求取消、
Target outcome 切换、n-gram 插入或批次增删时撤销预留并重新组批。

准备阶段出错也会先收集已提交结果，再允许页释放。profiling 标记为 `ssd_draft_submit`、
`ssd_draft_prepare_next` 和 `ssd_draft_collect`。统计项 `draft_prepared_reused`、
`draft_prepared_discarded`、`draft_prepare_kv_pressure` 记录复用、丢弃和预留失败。

本地 CPU-AOT 的一次四分支运行复用了 5 批预准备数据，丢弃了 2 批。此计数验证控制流，
实际 TPU bubble 和吞吐变化仍需设备 profile。首轮编译、依赖新 token 的分支创建、
chunked prefill、attention backend 的设备元数据生成仍有同步工作。


### AOT 结构审计与对比边界

CPU smoke 的报告现在逐 case 记录实际 token 数、padding 后 token/BS、padding 比例和输出 ID
形状，避免把启动参数中的 bucket 当作实际编译形状。重新执行仍通过 20 个模型 AOT 配置及
四分支生成、verify、命中切换与回收。

本次默认配置的 Draft extend 在 BS=1/2/4/8/16 时实际输入为 4/8/16/32/64 token，
均 padding 到 64；decode 为 1/2/4/8/16，无额外 token padding。Target verify 的
extend 使用显式 verify buckets，分别为 4/8/16/32/64。优先研究 Draft 专用小 extend
bucket，并同时检查最大 BS、attention 元数据与预编译缓存的一致性；不能仅修改启动参数。

Draft 模型 HLO 返回每个 TP rank 的本地词表 logits（本配置 BS=1 时为 bf16[1,128]），
随后 `_draft_topk` 作为独立 JIT 执行。当前 HLO 导出仅覆盖模型 dispatcher，不包含独立
selection executable。后续应补 selection HLO，并评估将 head/top-2 纳入同一编译边界；
本地 logits 输出不等于完整词表跨设备 all-gather，现有 top-2 只交换局部候选。

`StandaloneWorker` 只持有 Target verify 和 Draft transport。serial transport 在 Target 进程和
mesh 上持有 Draft 模型与 KV；SSD Draft 子进程独占分离 mesh、模型、KV 和分支状态。
`serial` 模式同步推进 active Draft 链，按真实接受长度保留共同 KV
前缀并回滚拒绝后缀；`ssd` 模式额外启动 producer，准备接受长度对应的 outcome branches。
scheduler 只依赖 standalone 接口，不直接依赖 SSD engine。

CPU-AOT 同时运行一轮真实 `serial` 生命周期和一轮 `ssd` 生命周期，并保留同步参考、
selection HLO 和部分接受窗口检查。真实模型词表、层数与 TPU FA/Pallas lowering 仍需
另行验证；这里的 padding 比例、HLO 大小和执行次数都不代表 TPU 延迟或吞吐收益。


### CPU-AOT 对照扩展

`cpu_aot_smoke.py` 现额外执行三组检查，仍使用缩小的 dummy Qwen3：

- 小 bucket 消融：仅在本地 smoke 中临时将 Draft token buckets 改为
  1/2/4/8/16/32/64，再恢复原配置。BS=1/2/4/8 的四 token extend 从
  64 降到 4/8/16/32，所有 top-2 ID 与原 bucket 一致。共比较十组 extend/decode，
  这验证 CPU native attention 可编译，不修改服务端或 TPU 的 bucket 策略。
- 独立 selection AOT：五种 BS 的分片 top-2 导出为 `draft-selection-bs*.hlo.txt`，
  使用跨 shard 的无并列随机排列分数，与 NumPy 排序结果逐项比对。
- 同步功能参考：先串行生成三个 draft 候选，再执行 Target verify；并额外构造
  acc_len=0/1/2/3 的窗口，检查输出与 Target 自回归一致。该参考重算前缀，只有一个
  请求的一轮验证，不包含生产 KV 复用、scheduler 或吞吐对比，不能称为公平性能基线。

扩展运行通过，导出 12 个 Target、14 个 Draft 模型 executable 以及 5 个 selection HLO。
原四分支 SSD 流程仍通过，预准备复用 5 次。真实 TPU 上小 bucket 的可用性、融合收益，
以及多轮同步 serving 基线仍待实现和验证。


### 持续 KV 的多轮 CPU 检查

新增 `persistent_reference`：Target 自回归参考、串行 Draft、生产 Target verify 分别持有
独立且跨轮保留的 KV。连续九轮覆盖自然候选和强制 acc_len=0/1/2/3，直接调用
生产 `StandaloneWorker.verify` 与 `finish_verify`，检查生成前缀与自回归参考一致、
Target 已提交 KV 长度、被拒绝 token 的页表清理，以及结束后两侧 allocator/请求池
容量完全恢复。page_size=4，序列跨多个页边界；Draft 只重算回滚后的后缀。

此检查通过 CPU AOT。强制接受窗口通过干预候选 ID 构造，依旧使用真实模型前向；
权重仍为 dummy。这不是完整 scheduler 或异步 SSD 的多轮配对测试：每轮创建新的
DraftRequest 来注入候选，没有执行生产 Draft 分支 commit/切换。因此只能证明该配置
下的生产 Target verify/回滚和串行持久 KV 功能，不能据此宣称完整 standalone serving
或公平性能基线已经完成。未运行 TPU。

### 拆分 Draft step 的 CPU AOT 检查

CPU smoke 现在也将生产 `_build_standalone_draft_step` 交给 `AotDispatcher`，
验证模型与 top-2 融合后的实际 executable；单纯设置 AOT 环境变量不会自动让这个独立
JIT 走模型 runner 的 dispatcher。此适配仅在 smoke 内安装，不改变服务端 dispatch 策略。

新路径曾直接调用 FA 专用的 `get_eagle_base_metadata`，导致 CPU native attention
报错。现在 native 使用自己的 metadata 接口和 `ForwardBatch`，FA 保留设备端 metadata
构建；稳定 decode 在两种 backend 下都可复用 device 输入。

本次 Target TP4 / Draft TP2 验证通过：

- BS=1/2/4/8/16 的 extend/decode，共 10 个 split-step AOT executable；输出与普通
  模型前向的 top-2 一致，重复执行一致。
- 两个请求分别生成 3/4 个候选，顺序经过页内 metadata 复用、page_size=4 的跨页和
  batch 2→1 压缩。与独立前缀重算参考一致，KV/请求池恢复，未新增完整模型 executable。
- 五种 BS 的 FA decode metadata 单独 AOT 编译并执行，确认有效行走 `[N,N,N]`，
  padded rows、query/KV offsets 和页表正确。此项不执行 TPU RPA kernel。
- 原有九轮持久 KV 验证及 serial / spawn SSD transport 生命周期继续通过。

输出保存 12 个 Target、14 个普通 Draft、10 个 split-step、5 个 selection、
5 个 decode metadata 和 1 个 compaction HLO，共 47 个文件；`report.json` 记录各项检查。
模型仍为单层、256 词表、dummy 权重，输出一致性不能替代真实权重的精度验证，
这些 CPU 结果也不代表 TPU 编译、bubble 或吞吐表现。
