# 中转实例带实际推理负载的十分钟回放实验设计

本文档基于同目录的实验记录，描述在原有十分钟预热和十分钟回放负载上增加中转实例实际推理任务的方案。参数按本轮实验确认结果固定。

## 实验目标

原实验的前十分钟由实例 A 完成预热，后十分钟把相同工作集和相同到达序列发送给实例 B，A 在 B 回放期间保持空闲。新实验保留这两个十分钟阶段，在 B 回放的十分钟内让 A 并行执行实际 SGLang 推理请求，观察中转路径对 A 和 B 的影响。

依据原实验的路径，本文将 GPU0/1 上的 A 视为中转实例。中转路线为 `mlx5_4 → GPU0 → GPU2` 和 `mlx5_5 → GPU1 → GPU3`。GPU2/3 上的 B 继续承接十分钟回放。

## 实验阶段

### 前十分钟预热

- A 使用原实验的预热命令和 `conversation_trace.jsonl`。
- 保留原有请求内容、确定性 token 重建、模型、生成长度和到达时间。
- 预热结束后等待 Store 写回稳定，保存 `seed/keys.txt`、`warmed-placement.json` 和段信息。
- B 不进入正式计时窗口。

### 后十分钟回放

- B 使用原实验的相同请求工作集、相同生成长度和相同到达序列，完整回放 600 秒。
- B 分别运行 `direct4`、`relay25` 和 `relay50` 三条路径，每个 HTTP `/generate` 请求固定包含 2 个输入。
- `A-idle` 作为对照，A 只保持模型服务和预热状态。
- `A-loaded` 作为实验组，A 在整个 B 回放窗口内执行独立的实际推理请求。
- A 的请求流在三个 B 路径下保持完全相同，B 的请求流也保持完全相同。

这样形成六个正式窗口，也就是三个 B 路径分别配合 `A-idle` 和 `A-loaded`。`A-idle` 对照在本轮实验中重新采集。

## A 的实际负载

A 的负载不作为本轮主要扫描因素，固定为 12 req/s。复用 `long_prefix.py` 的固定请求对，用 `relay_load.py pairs --instance A` 在 A 上循环十分钟。这个速率沿用原四网卡实验的正式回放速率，能够保证 A 在窗口内持续处理请求，同时保留真实的 prefill、decode、调度和 KV 写回行为。

对应的 A、B 回放都使用 `relay_load.py pairs`，调用 `long_prefix.py` 的固定 pair schedule，将相邻的两个请求组成一个 HTTP batch，两个请求同时提交给 `/generate`，因此 batch 发起速率为 6 batch/s。A 和 B 的每个 batch 前都清空对应实例的设备前缀缓存，确保长前缀页从 Store 进入实际推理路径。

A 的这条负载流只需要在 `A-loaded` 窗口启动。每个路径使用相同的请求顺序、trace 起点、速率和时长。A 的请求结果单独记录，用来确认 A 确实在执行实际任务，并报告它自身受到中转流量后的延迟变化。

## 单个窗口的执行顺序

1. 使用 `restore.sh --keep-model-keys seed/keys.txt` 恢复预热后的 Store 对象。
2. 启动对应路径的 B，并完成健康检查。
3. 用 `check_pages.py` 在 B 的真实 Store 入口核验预热页内容和字节数。
4. 清空 B 的设备前缀缓存。A 保留预热状态，`A-loaded` 窗口同时清空 A 的设备前缀缓存。
5. 启动每秒采样一次的 `monitor.py`。
6. 在同一回放起点启动 B 的十分钟双请求 batch 流。`A-loaded` 窗口同时启动 A 的十分钟请求流，`A-idle` 窗口不启动该流。
7. 等待两侧客户端请求全部完成，保存请求日志、硬件采样和窗口边界。
8. 复核预热页的单副本位置、实际远端字节、中转 NVLink 字节和输出校验，再进入下一个窗口。

每个窗口重新启动 B，并从相同的预热清单恢复 Store。A 可以驻留以避免重复加载模型，但进入下一个窗口前需要确认上一窗口的 A 请求已经完成。

## 采集指标

### B 的请求指标

- TTFT、E2E、TPOT 和 SGLang `queue_time` 的 P50、P95、P99。
- 完成数、错误数、排空时间和完成吞吐。
- 输入哈希、输出哈希、缓存覆盖、远端字节和逐层 Store 读取耗时。
- `direct4` 与两个 relay 路径之间的逐请求配对差值，并保留每个 batch 内两个请求的独立计时。

### A 的请求指标

- A 的请求数、完成数、错误数和实际完成速率。
- A 的 TTFT、E2E、TPOT 和排队时间。
- A 的输出哈希，以及客户端请求数和 `/metrics` 的计数增量。

### 共享资源指标

- `mlx5_4/5/6/7` 的物理 RX/TX 字节。
- GPU0/1 的 NVLink TX 字节和 GPU 进程归属。
- A、B 的运行数、排队数和完成请求数时间序列。
- B 两个 TP rank 的 Store 会话、逐层读取耗时、远端字节和中转准入。
- 正式窗口前后的预热页 replica descriptor。

## 主要比较

对每条 B 路径计算 A 负载带来的变化。

```text
load_effect(path)
    = metric(path, A-loaded) - metric(path, A-idle)
```

再对相同 A 状态比较中转路径和直连路径。

```text
relay_effect(load)
    = metric(relay25 or relay50, load)
    - metric(direct4, load)
```

所有比较使用相同的 B 请求内容、到达时间和输出长度。中转比例使用 B 的 donor GPU NVLink TX 除以 B 成功读取的远端 KV 字节计算，并与 TENT 路由日志交叉核对。

## 需要增加的归档内容

现有回放归档需要补充 A 的并行负载记录。

- `background/pairs.jsonl.gz` 和 `background/pairs-window.json`，保存 A 的请求结果和窗口边界。
- `formal-monitor.jsonl.gz`，保存十分钟窗口内的 A/B 指标、NIC 和 NVLink 采样。
- `experiment.json`，保存 A/B 的 trace、速率、时长和客户端模式。
- `placement-before.json` 和 `placement-after.json`，保存正式窗口前后的预热页位置。

建议增加一个专用的回放编排脚本，在同一个监控窗口内并行启动 A 的 `A-loaded` 流和 B 的 `trace` 流。分析脚本按 `path × A-state` 汇总结果，并检查两个客户端日志、SGLang 计数、Store 会话和硬件采样的边界一致性。

## 数据完整性条件

- `A-idle` 和 `A-loaded` 的 B 请求工作集、两请求 batch 分组、到达序列和生成长度完全一致。
- 三条 B 路径在相同 A 状态下使用完全相同的 B 请求流。
- A 的实际请求数、B 的请求数和 `/metrics` 计数能够相互核对。
- idle 状态下 `direct4` 没有 donor GPU NVLink 中转流量；loaded 状态下 donor 计数还包含 A 自身推理流量，需用同状态的 `relay - direct` 差值核对中转流量。
- 每个窗口的远端 KV 页内容、每层字节数和输出校验通过。
- A 负载运行期间，预热页保持单副本和预期位置。若出现迁移或消失，需要保留该窗口并单独标记。
- 失败请求、超时请求和输出哈希不一致保留在原始归档中。

## 当前固定参数

- A 的 `A-loaded` 负载固定为 12 req/s，持续 600 秒。
- A 的 `A-idle` 对照在本轮重新采集。
- B 只测双请求 batch，每个 batch 包含 2 个请求，并固定 12 req/s，也就是 6 batch/s。
- B 的 12 req/s 表示请求速率，两个请求组成一个 batch，batch 发起速率为 6 batch/s。
- B 的路径为 `direct4`、`relay25` 和 `relay50`，relay 配置沿用原实验的 `four-split` 和 `RELAY_PERCENT=25/50`。
- 先按原实验完成固定长前缀预热并保存 key/placement，正式窗口为 600 秒 B 回放；`A-loaded` 在同一正式窗口内并行运行 600 秒 A 负载。

正式窗口由远端编排脚本启动。A-loaded 窗口同时保存 A 的 `background/pairs.jsonl`、`background/pairs-window.json` 和 B 的 `pairs.jsonl`、`pairs-window.json`。`relay_load_summary.py` 汇总请求、Store 分层读、监控和硬件计数。
