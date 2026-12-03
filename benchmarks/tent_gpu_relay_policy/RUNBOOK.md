# 复核本轮结果

在本目录运行，分析程序只依赖 Python 标准库。

```bash
python3 analyze.py results/2026-12-03
python3 analyze.py results/2026-12-03/low-dose
python3 analyze.py results/2026-12-03/primed
python3 analyze_sweep.py results/2026-12-03/burst-sweep
```

`sessions.jsonl` 按执行顺序保存实验臂。`frozen.json` 保存进入留出阶段前锁定的参数。`measurements.jsonl.gz` 每行对应一个实验臂，包括每条流的完成数、字节、4 µs 宽的延迟直方图、约 200 ms 间隔的 NIC 在途字节与累计流量，以及 GPU1 完成数和单调时间。公开数据将每臂第一个前台进度样本的时间和计数平移至零，保留全部差分。最后一个延迟桶还容纳 ≥4092 µs 的样本。`route-proof.txt` 保存单独短测的代理准入记录和计数。`post-traffic.json` 记录实验流量停止后的前台进度。`publisher-cleanup.txt` 是 Store 清理回执。分析程序从原始记录重算每臂统计、每对差异、保护触发与最后的分流比例，并与当时的控制器输出核对。

## 重跑两机实验

1. 在两端使用含中转数据面的版本 `76b5f61c` 或其后继版本。接收端需要 CUDA、RDMA、NVLink、CMake 的 Unix Makefiles 构建和 `tent_transport_selector_test` 目标。两端的 Store/TENT 能通过已有的 master 和 P2P 元数据发现彼此。接收端的应用提供可读取的 GPU1 进度日志，格式含 `gpu=1 execution=cuda-graph replays=<累计完成数>`，约 30 秒一次。其他进度源需适配 `Progress.watch` 和窗口有效期。将下列大写环境变量替换为该环境的地址、目录、设备名和构建路径。

2. 发布端创建独立临时目录，在一个终端保持进程存活。`PUBLISHER_CONF` 配置其两张 RDMA NIC，首选传输为 RDMA。已验证环境使用 GID index 0。`STORE_PYTHON` 指向能导入 `mooncake._store` 的解释器。两个小测试对象留在该发布端的 DRAM。

```bash
pub_run=$(mktemp -d)
MC_USE_TENT=1 MC_TENT_CONF="$PUBLISHER_CONF" "$STORE_PYTHON" publisher.py \
    "$pub_run" "$PUBLISHER_IP" "$MASTER_ENDPOINT" "$PUBLISHER_NIC0,$PUBLISHER_NIC1"
```

3. 接收端创建独立临时目录。从发布端把刚生成的 `objects.json` 私下复制到读端的 `$reader_run/objects.json`。它包含本次对象的远端地址，只在发布进程存活时使用。构建目录应配置 `USE_CUDA=ON`、`USE_TENT=ON`、`BUILD_UNIT_TESTS=ON`。`LD_LIBRARY_PATH` 需能加载本次构建的 TENT 依赖、RDMA 和 CUDA 运行时。

```bash
reader_run=$(mktemp -d)
cmake --build "$TENT_BUILD" --target tent_transport_selector_test
python3 build_reader.py "$TENT_BUILD" "$reader_run/reader"
python3 reader_config.py "$reader_run/reader.json" "$READER_IP" "$SMALL_NIC" "$LARGE_NIC"
export MC_TENT_CONF="$reader_run/reader.json" GLOG_logtostderr=1
```

4. 在允许短时探测的时段进行路由短测，随后运行校准和留出实验。`GLOG_v=1` 只用于短测。`burst` 模式会持续提供网络流量，探测与保护均相对同档直达基线。当前脚本通过 `.stop` 文件结束本实验臂的所有读流，再启动下一臂。每臂初始化的四次预热与末尾的完整性检查在吞吐计时外。运行期间保留原作业的执行环境与进度日志。

```bash
GLOG_v=1 "$reader_run/reader" "$reader_run/objects.json" burst 25 0.25 \
    "$reader_run/proof.stop" >"$reader_run/proof.out" 2>"$reader_run/proof.err"
GLOG_v=0 python3 -u controller.py "$reader_run" "$GPU1_PROGRESS_LOG" \
    --seed 27183 --guard 0.02 >"$reader_run/controller.log" 2>&1
```

5. 末轮读者退出后，发布端在原目录执行 `touch "$pub_run/stop"`。发布端会删除本次创建的两个键并查询确认结果。接收端可同时记录四个无本实验传输的完整窗口，再运行本地复算。这里的停流仅指本基准停止发请求，后台业务继续运行。

```bash
python3 controller.py "$reader_run" "$GPU1_PROGRESS_LOG" --observe-only
python3 analyze.py "$reader_run" --nics "$SMALL_NIC" "$LARGE_NIC"
```

低分流补测重新执行发布、构建或复用 reader，并把新副本信息传到空实验目录。控制器使用 `--seed 27184 --guard 0.02 --low-dose`。它会重建限速和突发的直达基线，只在突发档依次探测 2%、5%、10%。越过前台预算即终止加量。有通过准入的档位就冻结并做三对突发验证，否则记录一臂恢复直达，然后清理新建对象。

预热对照使用独立目录、同样的双 NIC 拓扑和 `--seed 27185 --guard 0.02 --prime-control`。在 `GLOG_v=0 GLOG_vmodule=proxy_manager=1` 下依次跑突发直达、预热中转后全部直达、恢复直达。三个阶段使用同一二进制。第二个阶段在计时前对两个大读缓冲区各执行一次中转，之后的请求全部使用原来的直达策略。校验 `control-primed-*.stderr` 中的 `GPU read relay:` 准入行数。可使用 `nvidia-smi -i 1 --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits` 采样基准 reader 在 GPU1 占用的显存。

## 突发流量下的前台计算耗时

沿用步骤 2、3 的新 DRAM 对象、四条读流和双 NIC 配置。短测分别核对四档中转准入。计时实验关闭逐请求日志，在每臂前后读取 GPU1 各条 NVLink 的累计发送字节。读取硬件计数器使用 `nvidia-smi nvlink -i 1 -gt d`。

```bash
for share in 25 50 75 100; do
    GLOG_v=0 GLOG_vmodule=proxy_manager=1 "$reader_run/reader" \
        "$reader_run/objects.json" burst "$share" 0.32 "$reader_run/proof-$share.stop" \
        >"$reader_run/proof-$share.out" 2>"$reader_run/proof-$share.err"
done
GLOG_v=0 GLOG_vmodule= python3 -u burst_sweep.py "$reader_run" "$GPU1_PROGRESS_LOG"
python3 analyze_sweep.py "$reader_run" --nics "$SMALL_NIC" "$LARGE_NIC"
```

此次扫描依次给 `0, 25, 50, 0, 75, 100, 0, 100, 75, 0, 50, 25, 0` 百分比的大读指定中转策略。每臂观测两个完整前台窗口，每个非零档位各经过升序和降序一次。扫描关闭按减速提前停止的保护，保留前台进度有效性和传输完整性检查。结束后按步骤 5 清理发布端对象。

复算时按每臂 GPU1 首末日志的时间差除以完成的 replay 数，得到毫秒/replay。每个中转臂的直达参考取前后最近两个 0% 臂，按三个臂各自观测区间的中点时间线性插值。归档中的所有进度时间和完成数使用同一个起点，保留跨臂相对时间。两轮结果等权平均，另列完整臂和单个进度窗口的最大实测增量。
