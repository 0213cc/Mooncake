# 中转实例带实际推理负载

本目录记录 2026-12-09 在原长前缀双请求实验基础上的正式复采。B 固定为 12 req/s，每批 2 个请求，持续 600 秒；A-loaded 窗口同时让 A 以相同的固定 `long_prefix.py pairs` 请求对运行 12 req/s。每个窗口均先恢复 `seed/keys.txt` 中的预热页，并在 B 上校验两个 TP rank 各 8 页。

## 窗口

窗口顺序为 `direct4-idle-r1`、`relay25-idle-r1`、`relay50-idle-r1`、`direct4-loaded-r1`、`relay25-loaded-r1`、`relay50-loaded-r1`。`idle` 只保持 A 的模型服务；`loaded` 同时运行 A 和 B。B 的 relay 配置沿用有效的 `four-split`，`RELAY_PERCENT` 为 25 或 50。

所有窗口都完成 7200/7200 请求和 3600/3600 批次，A、B 均为 0 个客户端错误。下表为全体 B 请求的 P50/P95，单位 ms；A 只在 loaded 窗口存在。

| A 状态 | B 路径 | B TTFT | B E2E | B TPOT | B queue | A TTFT | A E2E |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| idle | direct4 | 98.62 / 164.56 | 127.70 / 202.46 | 4.15 / 4.93 | 2.86 / 3.75 | - | - |
| idle | relay25 | 94.76 / 156.08 | 123.87 / 189.67 | 4.16 / 4.81 | 2.91 / 3.61 | - | - |
| idle | relay50 | 92.98 / 139.05 | 121.91 / 170.50 | 4.15 / 4.68 | 2.77 / 3.51 | - | - |
| loaded | direct4 | 101.55 / 194.52 | 130.88 / 232.34 | 4.14 / 5.36 | 2.78 / 3.67 | 111.39 / 189.95 | 140.16 / 229.08 |
| loaded | relay25 | 97.58 / 191.01 | 126.48 / 228.35 | 4.12 / 5.02 | 2.79 / 3.64 | 103.74 / 176.93 | 132.47 / 213.28 |
| loaded | relay50 | 97.18 / 186.65 | 126.31 / 222.60 | 4.14 / 5.26 | 2.85 / 3.76 | 105.71 / 184.87 | 134.46 / 221.78 |

## A 负载影响

按相同 `batch_id` 和 `trace_row` 配对，A-loaded 相对 A-idle 对 B 的 TTFT 平均增量如下；区间为按 1200 个批次 cluster bootstrap 得到的 95% 区间。

| B 路径 | 8 页 | 16 页 | 24 页 |
| --- | ---: | ---: | ---: |
| direct4 | +3.87 ms [0.84, 7.00] | +5.31 [2.60, 8.02] | +6.52 [4.02, 9.01] |
| relay25 | +5.25 [2.40, 8.07] | +6.51 [3.87, 9.09] | +5.67 [3.39, 8.07] |
| relay50 | +8.16 [5.32, 10.96] | +10.77 [8.13, 13.52] | +8.53 [6.11, 11.06] |

因此，在本次 12 req/s 的负载下，A 的实际推理任务使 B 的 TTFT 变差；影响在 50% relay 下最大，16 页档约为 10.8 ms。TPOT 增量很小，主要变化发生在 prefill/Store 读取和排队阶段。

直接比较同一 loaded 状态下 A 的请求，relay25 相对 direct4 的 TTFT 平均增量为 8/16/24 页 `-2.52/-6.25/-13.05 ms`，relay50 为 `-0.70/-3.76/-10.48 ms`。这些结果不能解释为 relay 一定提升 A：窗口只有各一轮，且顺序固定为 direct4、relay25、relay50，没有 A-only 基线和随机交叉重复；该比较存在运行顺序、缓存状态和时间漂移混杂。它只能说明本轮没有观测到明显的 A 延迟恶化。

## 硬件计数

B 每窗口实际读取的远端 KV 字节约为 3.662--3.667 TB。idle 时 donor GPU0/1 的 NVLink TX 分别为：direct4 `0/0 GB`，relay25 `461.8/461.8 GB`，relay50 `920.6/920.6 GB`，对应远端字节比例 `0%/25.2%/50.2%`。loaded 时 donor 计数包含 A 自身推理产生的约 `132.8 GB/GPU`；用同状态的 direct4 相减后，relay25 增量为 `461.2/461.2 GB`，relay50 为 `919.2/919.2 GB`，比例仍为约 `25.2%/50.2%`。

A 使用的 `mlx5_4` 在 loaded 相对 idle 的接收字节增加约 `3.716 TB`，其他网卡变化约 `1--2 GB`。这与 A 的 `single` 配置和持续 12 req/s 的实际 Store 读取一致。相对同状态 direct4，loaded relay25 将约 `146 GB` 流量从 `mlx5_6/7` 转移到 `mlx5_4/5`；relay50 的转移约 `610 GB`，路由计数符合配置的中转比例。

## 完整性与限制

- 每个窗口的 B、A（loaded）请求数均为 7200，批次数均为 3600；每个 formal monitor 有 603 或 604 条采样。
- 六个窗口都完成两个 B rank 各 8 页的 GPU 字节核验；分层读字节与按 placement 过滤后的 Store 远端字节一致。
- 跨窗口输出哈希并非完全稳定：B loaded-idle 的 mismatch 数为 direct4/relay25/relay50 的 `128/109/98`，A loaded relay-direct 为 `167/165`。所有请求都完成 8 token 且无错误，因此本文将这些数据用于延迟和传输统计，但不把输出哈希当作跨窗口完全确定性的证明；若需要严格输出一致性，应另做单请求、固定调度的复验。
- 每种条件只有一个 600 秒窗口，且窗口顺序未随机化；结论是本次实验观测，不是重复试验后的统计保证。

## 文件

- `analysis.json`：由 `relay_load_summary.py` 生成的完整统计、配对差值和硬件计数。
- `direct4-*`、`relay25-*`、`relay50-*`：六个窗口的压缩原始请求、批次、Store 分层读、监控和页核验记录；loaded 窗口的 A 记录位于各自的 `background/`。
- `seed/`、`holder/`：固定请求对、预热 key、segment 和 placement 快照。

从归档原始数据复算：

```bash
python3 benchmarks/tent_sglang_relay/relay_load_summary.py \
  benchmarks/tent_sglang_relay/results/long-prefix-2026-12-07/relay-loaded-2026-12-09 \
  --output /tmp/relay-load-analysis.json
```
