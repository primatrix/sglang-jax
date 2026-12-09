# SSD 在 TorchTPU 上的历史实验

这些数据来自 vLLM TorchTPU，供 SGLang-JAX 迁移时复查。TTFT、TPOT 和吞吐按客户端观测，计时包含等待每批全部完成。平均接受长度指每次投机验证接受的 Draft token 数，单独记录 Target 产生的 bonus 和普通 decode 回退。 [SGLang-JAX 迁移设计](ssd_migration.md)

## GSM8K 单 Draft 与按分支拆分双 Draft

同一 Falcon v7x-8 任务内顺序执行，Qwen3-32B Target TP2、Qwen3-0.6B Draft、BF16、greedy、K=3、seed=42、同一批 16 道题。Target 使用设备 0–1，单 Draft 使用设备 6，双 Draft 使用设备 6 和 4。总分支为 `1/1/1/1`。

| BS | 单 Draft tok/s | 双 Draft tok/s | 变化 | 单/双 Draft TPOT p50（ms） | 单/双平均接受长度 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 146.81 | 168.80 | +15.0% | 6.79 / 5.87 | 1.40 / 1.78 |
| 4 | 445.69 | 410.19 | −8.0% | 7.07 / 8.20 | 1.36 / 1.77 |

XProf 显示两边设备前向重叠。单 Draft backbone p50 为 1.32 ms，拆分后分别为 0.93 和 0.94 ms。BS=1 完整精确候选比例由 961/1454（66.1%）升至 956/1248（76.6%）。BS=4，回包 RTT P95 由 0.59 升至 17.00 ms，双 Draft 从发包到 Target 读包一段为 16.58 ms，Draft 服务处理为 0.11 ms。发包到读包包含等 Target 轮询的时间。 [实验 exp-sfq0ft8p5p](https://falcon.infiscale-tech.com/v1/experiments/exp-sfq0ft8p5p/artifacts/art-e34wuqpnhb/view)

## GSM8K Target TP4 的 SSD 与 Standalone

同一批 16 道题、seed=42、greedy，计时后单独采集 SSD Draft XProf。SSD 用 Target TP4 + Draft TP2，共 6 个活跃设备。Standalone 的 Target TP4 和本地 Draft TP4 共用 4 个活跃设备。两组都在 v7x-8 上运行。

| BS | SSD tok/s | Standalone tok/s |
| ---: | ---: | ---: |
| 1 | 188.08 | 213.53 |
| 2 | 304.76 | 347.16 |
| 4 | 448.27 | 644.36 |
| 8 | 692.05 | 1051.42 |
| 16 | 1043.99 | 1901.44 |

BS=4 时 SSD / Standalone 的平均接受长度为 1.02 / 2.38。SSD 零超时，回包 RTT p50 为 0.35 ms，但只有 20/1838 次回包带齐三个精确分支候选。 [SSD exp-qgzgbf9ybk](https://falcon.infiscale-tech.com/v1/experiments/exp-qgzgbf9ybk/artifacts/art-y21pf0boiu/view) · [Standalone exp-efquyiofbm](https://falcon.infiscale-tech.com/v1/experiments/exp-efquyiofbm/artifacts/art-tigmefawor/view)

## Draft 优化对照

| 实验 | Target / Draft | BS=4 tok/s | 观测 |
| --- | --- | ---: | --- |
| 旧版固定 fan-out 与两步预热 | TP4 / TP2 | 430.04 | 两步 worker p50 8.41 ms，第 2 步输入准备 1.33 ms |
| 新版输入准备和回包重叠 | TP4 / TP2 | 448.27 | 两步 worker p50 8.22 ms，第 2 步输入准备 1.11 ms，首个 top-k 到发布由 0.83 变为 1.07 ms |
| 本地 engine core、跨步 block table 复用 | TP4 / TP1 | 578.50 | 两步 worker p50 7.84 ms，第 2 步输入准备 0.90 ms，完整精确候选 196/1407 |
| TP1 本地 engine 等满草稿 | TP4 / TP1 | 414.52 | 同组即时回包为 563.94，等待提高接受长度，同时拉长关键路径 |
| TP1 混合 bonus 打分后继续推进 | TP4 / TP1 | 480.25 | 对照 578.50，改动随后回退 |
| TP1 KV prefix copy 增量 | TP4 / TP1 | 557.78 | 对照 578.50 |

TP1 与 TP2 的对照同时改变了 Draft 的进程布局、分支批次和部分代码。可比较整套部署的结果，各个变量的贡献需要单独消融。旧版 TP2 的第 2 步 staging fence 等待 p50 约 0.013 ms。当前关注 Draft 在 Target 读包前产出了多少可验候选、一次 RPC 的时长，以及已完成候选到发布之间的等待。 [同 slice 上的 TP1/TP2 历史记录](https://falcon.infiscale-tech.com/v1/experiments/exp-f9um2pvzcj/artifacts/art-mh9brle9dv/view) · [混合推进](https://falcon.infiscale-tech.com/v1/experiments/exp-oqskcl81ln/artifacts/art-f52bri2zcc/view) · [KV prefix copy](https://falcon.infiscale-tech.com/v1/experiments/exp-vhuu7olz0f/artifacts/art-fnodm20zj9/view)

## SSD v1 短输入与随机长输入

固定输入 token `20208`、ISL/OSL=1/1024、greedy、忽略 EOS，六设备对照。SSD 分成两对 Target TP2 + Draft TP1，Standalone 由三套独立 TP2 副本分流。BS=16 输出吞吐依次为 3585.25 和 2994.98 tok/s。两种布局的 Target 副本数不同。 [SSD 原始短输入实验](https://falcon.infiscale-tech.com/v1/experiments/exp-qbgr5s9tpm/artifacts/art-yiu1s7mbh5/view) · [Standalone](https://falcon.infiscale-tech.com/v1/experiments/exp-39628n175x/artifacts/art-fjiee8tsw1e/view)

随机长输入使用固定种子、ISL/OSL=1024/4096，关闭 prefix caching 和 Target async scheduling，greedy、忽略 EOS。固定分支为 `0/0/1/1`。几何预算 6 按上一轮完整接受长度的距离排序，再按 `8:4:2:1` 权重分配。该试验同时改变了分支预算和分配规则。

| BS | SSD v1 tok/s | 几何预算 6 tok/s | Standalone tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 218.96 | 199.46 | 185.80 |
| 2 | 369.39 | 280.78 | 300.09 |
| 4 | 453.49 | 536.50 | 599.85 |
| 8 | 723.39 | 601.00 | 1079.16 |
| 16 | 1118.05 | 534.78 | 1768.36 |

BS=16 下，几何分配减少了完全 miss，但猜中而未就绪的次数由 7463 增至 45717。三个实验各档输入哈希一致，输出哈希存在差异，成因未定位。 [SSD v1](https://falcon.infiscale-tech.com/v1/experiments/exp-sg9bbro6yy/artifacts/art-xku5vd87z8/view) · [几何分配](https://falcon.infiscale-tech.com/v1/experiments/exp-mjreju8n66/artifacts/art-hihag7oksd/view) · [Standalone](https://falcon.infiscale-tech.com/v1/experiments/exp-4tegbt6ktr/artifacts/art-feiudkjn1g/view)

## 复现入口

历史实验源码在本地 `vllm-torchtpu-stage1-review` worktree 的 `feat/stage1/ssd-pr` 分支，关键目录是 `src/vllm_torchtpu/{core,spec_decode,runner,worker}` 和 `benchmark_runs/ssd-fast-miss`。Falcon 保存的 workload 固定了运行镜像、源码补丁和命令。优先从对应实验页面取 workload，以原始 artifact 核对逐批 JSON、IPC JSONL 和 Draft XProf。

| 提交 | 对应工作 |
| --- | --- |
| `b6344faf`、`9b42372a` | Draft block table 跨步复用及后台线程上下文 |
| `d5fb6d62`、`0d70f461`、`3ab5341d` | 异步上传源、前台计算期间回包和跨步回传 |
| `be7e738e01deeb78c3adc9edb05ecb4185541e59` | Target TP4 + Draft TP2 对照 Standalone TP4 |
| `04b2c648`、`e8b8291e1eb1591f5e5ce5e5940d251cf095c6da` | Target TP2 下比较单 Draft TP1 和双 Draft TP1 |

在对应的 TorchTPU 提交下，从其仓库根目录渲染原实验配置。

```bash
bash benchmark_runs/ssd-fast-miss/render_gsm8k.sh overlap-sweep-tp2 > ssd-tp4-draft2.yaml
bash benchmark_runs/ssd-fast-miss/render_gsm8k.sh standalone-tp4 > standalone-tp4.yaml
bash benchmark_runs/ssd-fast-miss/render_gsm8k.sh compare-branch-split-tp2 > ssd-tp2-branch-split.yaml
```

相关工作参照 [SSD / Saguaro](https://arxiv.org/abs/2603.03251)、[SwiftSpec](https://arxiv.org/abs/2506.11309) 和 [vLLM SSD RFC](https://github.com/vllm-project/vllm/issues/42109)。
