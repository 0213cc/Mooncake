# SGLang 跨实例 GPU 中转实验

实例 A 在物理 GPU0/1 上预热 KV 页，实例 B 在物理 GPU2/3 上接收重复请求。两个实例均为 TP=2。A 在回放期间保留模型和设备缓存，停止接收推理请求。B 的两个 rank 可以分别借用 GPU0、GPU1 的显存作为 RDMA 落点，随后经 NVLink 把数据送达运行推理的 GPU2、GPU3。中转显存由 B 的 TENT 进程注册和管理。

[实测报告、时延图和逐请求记录](results/cross-instance-2026-12-04/README.md)

## 对照设计

| 路径 | 主路径 | 满足分流条件的远端 KV 读 |
| --- | --- | --- |
| `single` | `mlx5_6` → GPU2/3 | 同主路径 |
| `dual` | `mlx5_6` → GPU2/3 | `mlx5_4` → GPU2/3 |
| `relay` | `mlx5_6` → GPU2/3 | `mlx5_4` → GPU0/1 → NVLink → GPU2/3 |

三组都使用 SGLang Unified external linker、Mooncake DRAM Store 和 TENT native ranged reads。B 的 `CUDA_VISIBLE_DEVICES=2,3,0,1`，两个 rank 各自加载配置。在本次控制实验中，A 空闲时开放分流，按远端地址的稳定散列从至少 512 KiB 的跨机 TENT READ 请求中选取 25%。同一 KV 页层在两个 rank、双网卡直达组和中转组使用相同的抽样规则。策略作用于 TENT 传输请求，一个推理请求可产生多个传输请求。正式回放关闭逐次中转日志，独立诊断打开日志核对物理路径。

输入文件为 `FAST25-release/traces/conversation_trace.jsonl`，SHA-256 为 `b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df`。从前 600 秒选取 2048–8192 输入 token 的 503 条记录，使用固定种子把前缀哈希映射到 512-token 块，保留共享前缀。生成上限取 trace 输出长度和 16 中的较小值。A 按原时间戳完成预热。B 压缩到达时间并循环同一工作集。三组使用逐请求相同的输入和到达时间。每组启动新的 B，按 A 预热结束时的 key 清单还原 Store，在每个负载档开始前清空 B 的设备缓存。B 服务请求时保留 SGLang 正常的写回行为。

## 复现

1. 在推理节点准备四张 H100 和两个 RDMA 端口。确认接收端 NIC 和卡间 NVLink 拓扑，必要时调整 `engine_config.py`、`worker.sh` 和 `monitor.py` 的硬件映射。把脚本和 trace 放入新的 `$RELAY_ROOT`，trace 文件名为 `conversation_trace.jsonl`。
2. 启动专用的 Mooncake master，设置 `enable_offload=false`。分别在推理、存储节点运行 `segments.py DIRECTORY HOST MASTER NIC_LIST CAPACITY_MIB`，使用 128 和 114688 MiB 的 DRAM。推理节点的 `DIRECTORY` 为 `$RELAY_ROOT/holder`，保存 `engine.json`、`segment.pid` 和 `segment.ready`。两个节点均使用 `MC_USE_TENT=1` 和与本机 RDMA 端口匹配的 `MC_TENT_CONF`。
3. 配置 `RELAY_ROOT`、`TENT_BUILD`、`TENT_LIBS`、`SGLANG_ENV`、`SGLANG_SOURCE`、`SGLANG_SITE`、`MODEL_PATH`、`JIT_CACHE`、`INFERENCE_IP`、`STORAGE_IP`、`MASTER_PORT`、`MASTER_ADMIN`、`PORT_A`、`PORT_B`。`MASTER_ADMIN` 是专用 master 的 HTTP 管理地址。`$RELAY_ROOT/overlay/mooncake` 使用匹配的 Python 包以及指向 `$TENT_BUILD/mooncake-integration` 的 `_store` 扩展。`perfquery` 可通过 `PERFQUERY` 指定，驱动需提供扩展端口计数器。
4. 从 `$RELAY_ROOT` 运行下列命令。先等待两个服务的 `/health` 成功，预热后等待异步写回完成，再保存两个 DRAM 段和模型页清单。计时期间通过 `/metrics` 观察 A。

```bash
mkdir seed
RUN_NAME=seed setsid bash worker.sh single A >seed/A.log 2>&1 </dev/null & echo $! >seed/A.pid
bash receiver.sh start pilot-single single
python3 replay.py conversation_trace.jsonl seed --ports "$PORT_A" "$PORT_B" --phase seed --label seed --seconds 600
curl -fsS "$MASTER_ADMIN/get_segments_detail" > seed/segments.json
curl -fsS "$MASTER_ADMIN/get_all_keys" | sort > seed/keys.txt
for spec in '2 45' '6 15' '12 7.5' '24 3.75'; do
    read -r rate seconds <<< "$spec"
    curl -fsS -X POST "http://127.0.0.1:$PORT_B/flush_cache?timeout=20"
    bash timed_arm.sh "$RELAY_ROOT/pilot-single" "rate$rate" "$rate" "$seconds"
done
bash receiver.sh stop pilot-single
RELAY_ROUTE_LOG=1 bash receiver.sh start diagnostic relay
bash timed_arm.sh "$RELAY_ROOT/diagnostic" route 6 4
bash receiver.sh stop diagnostic
bash formal.sh single relay dual
bash holdout.sh
bash byte_check.sh
bash original_trace.sh
```

完整十分钟回放将 A 的 503 条输入按原始时间戳各发给 B 一次。压力实验在 12 和 24 req/s 各发流 300 秒。32 req/s 发流 60 秒，将 trace 起点平移 300 秒并倒序运行三组。每档保留从发流到所有客户端请求结束的记录，包括 1,800 秒超时。客户端 TTFT 从发起 HTTP 请求算到收到第一个有生成 token 的 SSE 事件。E2E 算到流正常结束。TPOT 为首个与末个 token 之间的时间除以输出 token 数减一，只统计生成至少两个 token 的请求。分位数取成功请求。完成吞吐为成功数除以含排空期的总墙钟时间。`queue_ms` 源自 SGLang 每个请求的 `meta_info.queue_time`。

`evidence.py` 把各 rank 返回成功的 KV 字节与 master 的单 DRAM 副本位置关联。`monitor.py` 约每秒采样两张 NIC 的物理接收字节、A 两张 GPU 的 NVLink TX、两实例的排队和运行数以及 GPU 进程归属。

`archive.py ROOT DIRECTORY LABEL DESTINATION` 保存压缩的原始请求和监控记录。先用 `evidence.py DIRECTORY HOLDER REMOTE_IP LABEL` 生成对应的 `LABEL-evidence.json`，诊断组额外使用 `--route-log`。将正式 12、24、32 req/s 的档位分别归入各路径的 `mid/`、`high/`、`pressure/`，十分钟回放归入 `trace/`。12 req/s 的单路异步复测归入 `repeat-single/mid/`。`python3 analyze.py RESULTS > RESULTS/summary.json` 可从归档重算汇总和选用的逐档对照。`python3 verify.py ROOT RESULTS` 检查运行条件、物理路径和采样页。`python3 plot.py RESULTS OUTPUT.png` 绘制两个 P95 指标及队列时间序列。结束后关闭实例 A，在两个段保持挂载时执行 `bash restore.sh` 释放实验对象，再通知两侧 holder 退出并关闭专用 master。
