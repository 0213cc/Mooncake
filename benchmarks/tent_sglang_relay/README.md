# SGLang 跨实例 GPU 中转实验

实例 A 在物理 GPU0/1 上预热 KV 页，实例 B 在物理 GPU2/3 上接收重复请求。两个实例均为 TP=2。A 在回放期间保留模型和设备缓存，停止接收推理请求。B 的两个 rank 可以分别借用 GPU0、GPU1 的显存作为 RDMA 落点，随后经 NVLink 把数据送达运行推理的 GPU2、GPU3。中转显存由 B 的 TENT 进程注册和管理。

## 四网卡回放

单请求的远端页数扫描，以及两个不同输入进入同一批 KV 读取时的逐请求 TTFT，见[长前缀与双请求合批实验](results/long-prefix-2026-12-07/README.md)。

`four-direct` 将 `mlx5_4/5/6/7` 全部开放给 TENT 原生直连。`four-split` 将常规 RDMA 流量限制在 `mlx5_6/7`，已准入的两条中转路径分别使用 `mlx5_4` 和 `mlx5_5`。推理节点和存储节点分别挂载 32 GiB 和 112 GiB。负载标定、真实读取与调度排队的重叠、十分钟 TTFT 和内容核验见[四网卡直连与空闲 GPU 中转的推理回放](results/four-nic-2026-12-07/README.md)。

使用专用 master 和两端 holder，待 A、B 均就绪后执行 `bash four_nic.sh warm 12`。停止空闲 B，保留预热实例 A，然后分别执行 `bash four_nic.sh replay 12 four-direct 0 direct4`、`bash four_nic.sh replay 12 four-split 25 relay25`、`bash four_nic.sh replay 12 four-split 50 relay50`。各组读取完全相同的输入和到达时间，计时前校验目标显存，正式回放后串行核对 32 个 prompt。

## 原生直连与手动分流

双网卡原生直连、手动 0% 和 25% 的实测结果见[客户端 TTFT、物理流量和 KV 内容核验](results/manual-2026-12-07/README.md)。

| B 启动方式 | 直连选择 | 中转选择 |
| --- | --- | --- |
| `bash receiver.sh start one native-single` | TENT 原生选择，仅向 B 开放 `mlx5_6` | 关闭 |
| `bash receiver.sh start two native` | TENT 原生选择，开放 `mlx5_6,mlx5_4` | 关闭 |
| `RELAY_PERCENT=0 bash receiver.sh start zero manual` | 与 `native` 生成相同的配置 | 关闭 |
| `RELAY_PERCENT=25 bash receiver.sh start split manual` | 剩余读和准入失败的读均交给原生选择 | 合格读按地址选取 25%，仅已准入的 RDMA 腿指定 `mlx5_4` |

每次只启动一个 B。`RELAY_PERCENT` 接受 0–100 的整数，`manual` 默认 0。512 KiB 门槛作用于 TENT 参与选路的 READ。地址散列确定候选份额，实际中转字节还取决于地址复用、长度、NVLink 可达性和缓冲池余量。100 表示尝试中转全部合格读。两个 B rank 看到的设备顺序为 `2,3,0,1`，所以两条中转的物理映射分别为 GPU0→GPU2 和 GPU1→GPU3，直连始终投递到对应的 GPU2 或 GPU3。A 的路由始终使用原生配置。

原版 TENT 对照使用独立编译的 `27e01327`、`native` 和 `MC_STORE_TENT_NATIVE_RANGE_READS=0`。`TENT_BUILD`、`TENT_LIBS`、`RELAY_OVERLAY` 分别指定该组的构建目录、动态库和 Python 包覆盖目录。`serve.py` 会校验每个 rank 装入的 `_store`。修复版的 `native` 默认也使用上游 Store 的 scatter 入口。B 的 `manual` 从 0% 到 100% 默认统一使用可等待中转完成的 native ranged reads（`MC_STORE_TENT_NATIVE_RANGE_READS=1`），因此改比例只改变分流。要比较同一手动搬运入口下的一卡和两卡，请给 `native-single` 显式设置 `MC_STORE_TENT_NATIVE_RANGE_READS=1`。`MC_STORE_TENT_NATIVE_RANGE_READS=0 RELAY_PERCENT=0` 可单独验证上游 scatter 入口。

比较各组时使用相同的预热页、全新的 B、同一个异步客户端和到达序列，报告成功请求的客户端 TTFT P50/P95/P99、全部到达的完成率及两个 rank 从远端读取的字节。正式计时关闭逐请求日志。在单独的短诊断窗口开启 `RELAY_ROUTE_LOG=1`，用 `evidence.py --route-log` 检查实际准入的路径和字节。

## 历史固定网卡对照

2026-12-04 的 `single`、`dual`、`relay` 保留了当时的固定网卡规则。`dual` 强制部分地址走第二入口，原生多网卡调度的对照使用 `native`。[历史实测与逐请求记录](results/cross-instance-2026-12-04/README.md)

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
