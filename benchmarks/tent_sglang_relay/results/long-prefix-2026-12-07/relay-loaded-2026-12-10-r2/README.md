# 中转实例带实际推理负载：R2 复采

本目录保存 2026-12-10 对“实例 A 同时运行实际推理任务”的重复实验。B 固定为 12 req/s，每批 2 个请求，持续 600 秒；`A-loaded` 窗口同时让 A 以相同的 `long_prefix.py pairs` 方式运行 12 req/s。每条路径分别测量 A 空闲和 A 有负载两种状态。

## 实验设置

- GPU0/1 为 TP=2 实例 A，GPU2/3 为 TP=2 实例 B；relay 路径使用原实验有效的 `four-split` 和 `RELAY_PERCENT=25/50`。
- `direct4` 使用 `four-direct`；三种路径都使用 batch size 2、12 req/s、6 batch/s、600 秒、3 轮固定 pair schedule，并在每个 batch 前清空 B 的设备前缀缓存。
- `A-loaded` 使用同一份 R2 `seed/cases.json` 和固定 pair schedule；`A-idle` 只保持 A 的模型服务和预热状态。
- R2 窗口顺序为 `relay50-loaded`、`relay25-loaded`、`direct4-loaded`、`relay50-idle`、`relay25-idle`、`direct4-idle`。

六个有效窗口的 B 都完成 7200/7200 请求、3600/3600 batches、0 个错误；三个 loaded 窗口的 A 也都完成 7200/7200 请求、0 个错误。每个 formal monitor 有 612 条采样，窗口覆盖完整。

## 请求延迟

下表为全体请求的 P50/P95，单位 ms。A 只在 loaded 窗口运行。

| A 状态 | B 路径 | B TTFT | B E2E | B TPOT | B queue | A TTFT | A E2E |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| idle | direct4 | 94.32 / 178.94 | 123.01 / 214.97 | 4.14 / 4.96 | 2.59 / 3.48 | - | - |
| idle | relay25 | 90.15 / 172.67 | 118.74 / 213.32 | 4.12 / 4.96 | 2.74 / 3.52 | - | - |
| idle | relay50 | 90.65 / 164.70 | 119.54 / 200.59 | 4.12 / 4.79 | 2.65 / 3.42 | - | - |
| loaded | direct4 | 95.48 / 182.85 | 124.05 / 217.32 | 4.11 / 5.25 | 2.65 / 3.50 | 102.99 / 182.82 | 131.89 / 221.31 |
| loaded | relay25 | 94.38 / 180.08 | 123.19 / 217.53 | 4.11 / 4.99 | 2.63 / 3.44 | 97.43 / 164.82 | 126.17 / 203.30 |
| loaded | relay50 | 92.81 / 156.86 | 121.15 / 191.62 | 4.11 / 4.56 | 2.67 / 3.45 | 96.91 / 143.39 | 125.62 / 173.97 |

## B 的负载影响

按相同 `batch_id` 和 `trace_row` 配对，下面是 `A-loaded - A-idle` 的 B TTFT 平均增量；区间是按每个页数档 1200 个 batch cluster bootstrap 得到的 95% 区间，单位 ms。

| B 路径 | 8 页 | 16 页 | 24 页 |
| --- | ---: | ---: | ---: |
| direct4 | +1.48 [-1.58, +4.48] | +0.79 [-2.19, +3.65] | +5.86 [+2.99, +8.81] |
| relay25 | +1.83 [-1.47, +5.15] | +3.58 [+0.67, +6.43] | +1.34 [-1.49, +4.07] |
| relay50 | -0.60 [-2.97, +1.81] | -2.08 [-4.39, +0.22] | +1.04 [-1.15, +3.23] |

R2 没有复现 R1 中 relay50 的较大额外影响：R2 的 relay50 三个档位区间均覆盖 0，均值也没有随 relay 比例呈单调增加。R2 仍观察到 direct4 的 24 页档和 relay25 的 16 页档有正增量，但这不足以说明中转比例造成了稳定的影响。

R1 与 R2 的 relay50 配对 TTFT 均值对比如下：

| 轮次 | 8 页 | 16 页 | 24 页 |
| --- | ---: | ---: | ---: |
| R1 | +8.16 [+5.32, +10.96] | +10.77 [+8.13, +13.52] | +8.53 [+6.11, +11.06] |
| R2 | -0.60 [-2.97, +1.81] | -2.08 [-4.39, +0.22] | +1.04 [-1.15, +3.23] |

因此，当前数据支持“R1 的 relay50 结果没有在重复采集中复现”，不支持把 R1 的结果解释为稳定的 A 负载效应。

## A 的路径对比

在 R2 的 loaded 窗口中，A 的 relay 相对 direct4 的配对 TTFT 均值（relay - direct4）如下，单位 ms：

| A 路径 | 8 页 | 16 页 | 24 页 |
| --- | ---: | ---: | ---: |
| relay25 | -1.81 [-4.51, +0.95] | -7.83 [-10.45, -5.31] | -12.44 [-14.55, -10.35] |
| relay50 | -6.29 [-8.52, -4.17] | -11.40 [-13.53, -9.36] | -15.16 [-17.01, -13.37] |

这些负值不能解释为 relay 给 A 带来收益。loaded 窗口顺序是 relay50、relay25、direct4，存在顺序、缓存和时间漂移混杂；每种条件只有一个窗口，也没有独立的 A-only 基线。

## 硬件与远端 KV

`B_hardware.store.remote_bytes` 是 B 在窗口内从远端 Store 读取的 KV 字节；`donor_tx` 是 GPU0/1 的 NVLink TX 计数。下表使用十进制 TB/GB。

| A 状态 | B 路径 | B 远端 KV | donor GPU0 TX | donor GPU1 TX | donor TX / 远端 KV |
| --- | --- | ---: | ---: | ---: | ---: |
| idle | direct4 | 3.661 TB | 0.0 GB | 0.0 GB | 0.0% |
| idle | relay25 | 3.667 TB | 441.8 GB | 441.8 GB | 24.1% |
| idle | relay50 | 3.668 TB | 901.4 GB | 901.4 GB | 49.2% |
| loaded | direct4 | 3.666 TB | 132.8 GB | 132.8 GB | 7.2% |
| loaded | relay25 | 3.663 TB | 574.0 GB | 574.0 GB | 31.3% |
| loaded | relay50 | 3.668 TB | 1033.7 GB | 1033.8 GB | 56.4% |

loaded-direct4 的 donor 增量在三条路径上都约为 132.8 GB/GPU，这是 A 自身 TP=2 推理产生的 NVLink 流量，不是 B 的远端 KV。用相同 loaded 状态的 direct4 相减，可以隔离 B 的中转增量：

- relay25：441.2/441.2 GB/GPU，两个 donor 合计约 882.4 GB，约占 B 远端 KV 的 24.1%。
- relay50：901.0/901.1 GB/GPU，两个 donor 合计约 1.802 TB，约占 B 远端 KV 的 49.1%。

所以本轮有数据反映 A 的远程 KV 中转量，但应使用 `relay - direct4` 的 donor NVLink TX，而不能直接使用 loaded 窗口的 donor 计数。A 负载相对 idle 在 `mlx5_4` 上额外收到约 3.72 TB，说明 A 的实际推理流量确实进入了窗口；这部分是 A 自身任务流量，不应计作 B 的 relay KV。

所有窗口的 Store 分层读取字节与按 placement 过滤的 session 远端字节一致；每个窗口两个 TP rank 的页核验也完成。

## 复采限制

- R2 内六个窗口共享同一份 `seed/cases.json` 和固定 pair schedule，因而 R2 内部的 loaded-idle 配对有效。
- R2 重新 warm 后 placement 发生变化。与 R1 的 36 条 `seed/cases.json` 记录相比，仅 1 条记录完全相同；11 个 trace branch 仍相同但页数不同，R1 的 trace row 97 被 R2 的 143 替换。因此不能把 R1 和 R2 的原始 TTFT 数值直接合并，也不能称两轮使用了逐条完全相同的输入。
- B loaded-idle 的输出 hash mismatch 数为 direct4/relay25/relay50 的 158/144/69（每组 7200 个请求）；所有请求均完成 8 token 且无客户端错误。延迟和传输统计可用，但跨窗口输出确定性仍需单独复验。
- R1 顺序为 idle 后 loaded，R2 为 loaded 后 idle；顺序被反向，但每种条件仍只有一个窗口，不能完全消除时间漂移和缓存影响。

## 文件与复算

- `analysis.json`：从本目录原始数据重算的完整统计、配对差值和硬件计数。
- `summary-r2.json`：远端实验结束时生成的原始汇总，目录字段保留远端路径。
- `direct4-*`、`relay25-*`、`relay50-*`：六个正式窗口的压缩请求、批次、Store 分层读、监控和页核验记录；loaded 窗口的 A 记录位于各自的 `background/`。
- `relay25-loaded-r2-controller-failed` 和 `relay50-loaded-r2-monitor-failed`：启动或监控失败的隔离窗口，不参与上述统计。
- `seed/`、`holder/`：R2 固定请求对、预热 key、segment 和 placement 快照。

从归档原始数据复算：

```bash
python3 benchmarks/tent_sglang_relay/relay_load_summary.py \
  benchmarks/tent_sglang_relay/results/long-prefix-2026-12-07/relay-loaded-2026-12-10-r2 \
  --suffix r2 \
  --output /tmp/relay-load-analysis-r2.json
```
