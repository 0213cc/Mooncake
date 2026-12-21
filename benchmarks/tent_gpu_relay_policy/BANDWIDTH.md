# 双机复现 TENT 的执行深度与中转比例实验

[阶段交接](../../policy/README.md) · [传输结果](results/depth-2026-12-18/README.md)

> 本文记录已经完成的传输实验。复算时先按[归档说明](../../policy/README.md#归档与离线复算)解包 `depth-2026-12-18.tar.gz`，将 `RESULTS` 指向解包后的实验目录，另设空的 `OUT`。只查结论可直接读仓库中的表。

[实验协议](../../policy/experiments.md)定义 $p$ 为每个代理线程能同时推进的 READ 数，$W$ 为每个 rank 能同时提交的批数，$N$ 为每批互不合并的 READ 数，$k$ 为其中走中转的条数。主测保持 8 个代理线程。吞吐按目标 GPU 最终完成的有效字节和共同墙钟计算。

入口分工如下。

| 文件 | 用途 |
|---|---|
| [bandwidth_config.py](bandwidth_config.py) | 配置四张网卡、固定比例或动态模型、物理暂存池和执行深度。默认不设中转字节、逻辑槽位配额。 |
| [bandwidth_bench.cpp](bandwidth_bench.cpp)、[bandwidth_io.h](bandwidth_io.h) | 一次注册远端数据，按相同种子生成每个 rank 的地址序列，闭环补批，校验保护区及最终数据。 |
| [bandwidth_paths.cpp](bandwidth_paths.cpp) | 单独的路径对照程序。一个进程内两路流独立补批，支持只写近端、只写远端、中转、本机两槽 NVLink 分块复制及组合。 |
| [bandwidth_plan.py](bandwidth_plan.py)、[bandwidth_run.py](bandwidth_run.py) | 生成随机化配对块，逐窗口重新启动进程，共同起跑，轮询 GPU、网卡与 NVLink，自动核验实转量。 |
| [bandwidth_summary.py](bandwidth_summary.py) | 校验计划完整性、守恒、计数器和起跑偏差，输出脱敏的原始档及逐窗口 CSV。 |
| [bandwidth_study.py](bandwidth_study.py) | 固定筛查结果，生成独立验证计划，计算配对收益和置信区间，打包带摘要的结果。 |
| [bandwidth_calibrate.py](bandwidth_calibrate.py)、[compare_bandwidth.py](compare_bandwidth.py) | 仅用整数分流曲线选择模型，再按种子比较冻结参数、固定分流、初始模型和两组直连。 |
| [probe_bandwidth.py](probe_bandwidth.py)、[bandwidth_switch.py](bandwidth_switch.py) | 生成并复核同字节不同粒度、非对称分流、持续切换的对照。 |

## 1. 构建和准备

需要 Linux x86_64、同版 TENT、CUDA、GPUDirect RDMA 与 IB 工具。当前采集器针对接收端恰有 4 张可见的物理 GPU、两端同名的 mlx5_4 至 mlx5_7、端口 1 及可跨机访问的 IB LID。运行前核对实际拓扑和设备次序。在干净构建目录，从仓库根目录按项目说明配置依赖，使用 Unix Makefiles。若依赖安装在自定义前缀，在构建时提供相应 CPPFLAGS 和 LDFLAGS。

```bash
g=benchmarks/tent_gpu_relay_policy
cmake -S . -B build -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release -DUSE_TENT=ON -DUSE_CUDA=ON -DUSE_TCP=ON \
    -DWITH_TE=ON -DWITH_STORE=OFF -DWITH_STORE_RS=OFF -DWITH_STORE_RUST=OFF \
    -DWITH_STORE_GO=OFF -DWITH_EP=OFF -DWITH_CONDUCTOR=OFF \
    -DBUILD_UNIT_TESTS=ON -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF
cmake --build build --target tent_shared tent_cuda_plugin tent_transport_selector_test -j 8
bash "$g/build_bandwidth.sh" build bin
python3 -m unittest discover -s "$g" -p 'test_*.py'
```

两机均需相同的驱动程序、TENT 及依赖动态库。用 sha256sum 核对 bin 下文件。运行环境需包含项目依赖和 CUDA 的动态库搜索路径、正确的 IB provider、可用的锁页内存额度、空闲 GPU、CPU 核、DRAM 及 RDMA 资源。用 nvidia-smi topo -m、ibstat、lscpu 和 cgroup 计数核实。

**连续重启读端时固定 RPC 端口。** 独立 holder 将每张网卡的连接缓存限制为 24 个条目。若每个窗口随机换端口，旧条目会不断累积，换出时可能误伤同一窗口刚建好的连接。使用一对空闲端口，每个 rank 复用同一个端口，确保上一个窗口的进程已经退出。从干净的 holder 开始，各卡最多对应两个 rank × 四个对端网卡标识。重启后协商新的 QP，日志中原连接退役符合预期。检查每个进程的实际监听端口。遇到 WQE 错误、底层重试、分片换卡或网卡冷却，即使正式阶段前已经恢复，也保留失败记录并重跑对应的配对块。此设置只用于微基准。

两端各自设置工作目录，保持私有权限。以下 shell 片段的变量需对应当前机器。传输前对源端内存留出余量。holder 的注册时间和数据填充都在读窗口之外。

```bash
umask 077
g=benchmarks/tent_gpu_relay_policy
export LD_LIBRARY_PATH="$PWD/bin:${LD_LIBRARY_PATH:-}"
export MC_USE_TENT=1
mkdir -p -m 700 "$RUN"
```

在存储机以只提供 RDMA 的配置运行。这里的接收端和存储端地址均为两机可互访的内网地址。

```bash
export CUDA_VISIBLE_DEVICES=""
python3 "$g/bandwidth_config.py" "$HOLDER_IP" holder > "$RUN/storage.json"
mkdir -m 700 "$RUN/holder"
taskset -c 50-67 bin/bench holder "$RUN/storage.json" "$RUN/holder" 112 \
    >"$RUN/holder.log" 2>&1 &
echo $! > "$RUN/holder.pid"
```

等 source.json 发布后，经私有通道复制到接收机的 $RUN/source.json。该文件含活动端点和指针，勿放入结果目录。每次重启 holder 都重新复制。检查存储区的 /proc/PID/numa_maps，112 GiB 应在邻近四个端口的 NUMA 节点上。分别从两端读取端口 LID，以存储端 mlx5_4、5、6、7 的顺序传给采集器。若使用非系统版本的 perfquery，设置环境变量 PERFQUERY。

在接收机设置以下变量和函数。脚本的默认 CPU 集为 50–69 与 72–91，采集进程单独使用 48、49、70、71。每个进程固定一组 CPU，组内调度仍由 OS 决定。读进程初始化后重新设置线程亲和性。按硬件调整时保持所有实验臂一致。

```bash
export CUDA_VISIBLE_DEVICES=2,3,0,1
storage_lids=("$LID4" "$LID5" "$LID6" "$LID7")
run_bandwidth_phase() {
    local phase=$1 driver=$2
    shift 2
    taskset -c 48,49,70,71 python3 -u "$g/bandwidth_run.py" \
        "bin/$driver" "$READER_IP" "$RUN/source.json" \
        "$RUN/$phase.json" "$RUN/runs/$phase" \
        --reader-port-base 45321 --lids "${storage_lids[@]}" "$@" || return 1
    python3 "$g/bandwidth_summary.py" "$RUN/runs/$phase" \
        --plan "$RUN/$phase.json" --csv "$RUN/$phase.csv" \
        --archive "$RUN/$phase.jsonl.gz" > "$RUN/$phase.report"
}
```

## 2. 顺序、复核与选点

先做正确性和深度。程序会校验每一批的成功字节，以及预检阶段每个逻辑请求的完成状态。预检和正式排空后，对每个槽位最后一次写入的数据和两侧 64 B 保护区逐字节比对。保持 128 个暂存块。普通窗口预热 5 秒，测量 15 秒，并计入排空。P0 只运行有限批数验证，计时值不用于吞吐比较。

```bash
python3 "$g/bandwidth_plan.py" p0 "$RUN/p0.json"
run_bandwidth_phase p0 bench
python3 "$g/bandwidth_plan.py" depth "$RUN/depth.json" --blocks 3 --seed 22210
run_bandwidth_phase depth bench
python3 "$g/bandwidth_plan.py" depth "$RUN/confirm.json" --blocks 5 --seed 30122
run_bandwidth_phase confirm bench
python3 "$g/bandwidth_plan.py" depth "$RUN/pressure.json" \
    --depths 1 8 --windows 4 8 --blocks 3 --seed 30312
run_bandwidth_phase pressure bench
python3 "$g/bandwidth_plan.py" depth "$RUN/diagnostic.json" \
    --ranks 01 --windows 4 8 --metrics --blocks 2 --seed 30621
run_bandwidth_phase diagnostic bench --pcie
python3 "$g/bandwidth_plan.py" mixed "$RUN/mixed.json" \
    --depths 1 2 4 8 --windows 1 4 --blocks 5 --seed 42212
run_bandwidth_phase mixed bench --pcie
```

结合独立确认、加倍供给、实测活跃数和混合路径复核选定 P。超过 8 的每线程深度用于额外的单块读检验。对深度 16 的 576 KiB 读，128 块恰可覆盖同一时刻的执行上限，不能据此断言足以同时容纳 128 条双缓冲的长读。

```bash
python3 "$g/bandwidth_plan.py" paths "$RUN/paths.json" \
    --depths "$P" --windows 1 4 --ranks 0 1 01 --blocks 3 --seed 48720
run_bandwidth_phase paths paths --pcie
python3 "$g/bandwidth_plan.py" ratio "$RUN/ratio.json" \
    --depths "$P" --windows 1 4 --counts 16 32 48 --blocks 3 --seed 51410
run_bandwidth_phase ratio bench --pcie
python3 "$g/bandwidth_study.py" holdout "$RUN/ratio.jsonl.gz" \
    "$RUN/validation.json" --blocks 5 --seed 61280
run_bandwidth_phase validation bench --pcie
```

每个深度完整筛查每个块共 198 个固定比例和 12 个 D、DS 对照。若混合复核发现深度与比例相互影响，用下述命令替换上面的 ratio 计划，在同一块内交错测试两个冻结深度。保留两套完整曲线、两套 D 与 DS。仍用同一 holdout 命令，每个深度还会复核另一个深度的筛查峰值及其对照。

```bash
python3 "$g/bandwidth_plan.py" paired-ratio "$RUN/ratio.json" \
    --depths 1 "$P_DEEP" --windows 1 4 --counts 16 32 48 --blocks 3 --seed 51410 \
    --warm-s 5 --seconds 8
```

本轮在双深度全扫描后、第一次独立复测前增加模型标定。先用完整网格生成单一参数文件，和两种直连、旧模型、固定点共同验证，另用一个全局固定比例作为参照。同一个 $k$ 对照只运行一次。下面的 `SECONDS_PER_POINT` 是预先约定的复测秒数，所有组相同。每个复测窗口嵌入 C 的精确参数，独立复测不更新模型。验证后用单一选定深度在未参与训练的输入上做泛化对照。

```bash
SECONDS_PER_POINT=8
python3 "$g/bandwidth_calibrate.py" fit "$RUN/ratio.jsonl.gz" \
    "$RUN/calibrated.json" > "$RUN/calibration.json"
GLOBAL=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"]["constant"]["profile"]["isolated"]["share"])' "$RUN/calibration.json")
python3 "$g/bandwidth_study.py" holdout "$RUN/ratio.jsonl.gz" "$RUN/validation.json" \
    --blocks 5 --seed 61280 --seconds "$SECONDS_PER_POINT" --constant-share "$GLOBAL" \
    --profile "$RUN/calibrated.json" > "$RUN/selection.json"
run_bandwidth_phase validation bench --pcie
python3 "$g/bandwidth_study.py" pack "$RUN" "$OUT" ratio validation
python3 "$g/bandwidth_study.py" analyze "$OUT" "$OUT"
DEPTH=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$OUT/deployment.json")
python3 "$g/bandwidth_calibrate.py" generalize "$RUN/calibrated.json" "$RUN/generalization.json" \
    --depth "$DEPTH" --blocks 5 --seed 72720 --seconds "$SECONDS_PER_POINT" --constant-share "$GLOBAL" \
    --shape 8 576 1 --shape 8 576 4 --shape 24 576 1 --shape 24 576 4 \
    --shape 40 576 1 --shape 40 576 4 --shape 64 576 1 --shape 64 576 4 \
    --shape 32 576 2 --shape 32 576 8 --shape 1 18432 1 --shape 1 18432 4 \
    --shape 18 1024 1 --shape 18 1024 4 --shape 72 256 1 --shape 72 256 4
run_bandwidth_phase generalization bench --pcie
cp "$OUT/deployment.json" "$RUN/deploy.json"
for phase in granularity grancheck asymmetric rankcheck; do
    python3 "$g/probe_bandwidth.py" "$RUN" "$RUN/$phase.json" --plan "$phase"
    run_bandwidth_phase "$phase" bench --pcie
done
python3 "$g/read_cost.py" "$RUN" "$RUN/readcost.json" --plan
run_bandwidth_phase readcost bench --pcie
python3 "$g/read_depth.py" --plan "$RUN/readdepth.json"
run_bandwidth_phase readdepth bench --pcie
python3 "$g/bandwidth_switch.py" plan "$RUN/calibration.json" "$RUN/switch.json" \
    --depth "$DEPTH" --blocks 5 --seed 84100 --step-s 5 --cycles 2
run_bandwidth_phase switch bench --pcie
```

变负载对照每 5 秒在 9、27、18 MiB 和 1、4 批在途之间切换，详见[轨迹定义](../../policy/experiments.md#持续运行的变负载验证)。`switch` 窗口的 `n`、`w` 是预分配上限。实际的提交数见 `shape_batches`。每个 rank 的 `trace` 每行依次是相对开始时间 ns、提交字节、计划中转字节、准入中转字节、已完成批次的有效字节，除时间外均为累计值。最后一行在排空后记录。将 `ratio validation generalization asymmetric switch` 等阶段一起打包，再运行 `analyze`，可复核切换轨迹、冻结参数以及对应的配对统计。

粒度与非对称对照的规则见[追加诊断](../../policy/experiments.md#追加诊断的预先约定)。上面的循环依次生成两对筛查和独立复测计划。每项复测只从该项筛查文件中选点，沿用传输主实验的部署深度和配置。归档阶段列表包含 granularity、grancheck、asymmetric、rankcheck 时，执行以下命令即可复核打乱顺序、数据、选点与新种子结果。固定比例点 i/8 表示目标，实际完成份额使用 fraction。双 rank 点 a/b 为两个 rank 各自每批的中转条数。结果的 paired_ratios 保留原始的块内比值。相同对照合并后标为 coincident。

    python3 "$g/probe_bandwidth.py" "$RESULTS" "$OUT"

可将 readcost 与 granularity 一起归档。按[逐条读成本修正规则](../../policy/experiments.md#细粒度回退后的修正与验证)重算系数、逐窗复核两个版本 2 配置和原始顺序，并生成 read_cost.csv 与 read_cost.json。前者以 n 表示每批 18 MiB 分成的 READ 数，后者保留全部候选、配对比值和未见长度的汇总。

    python3 "$g/read_cost.py" "$RESULTS" "$OUT"

将 readdepth 与其他阶段一起归档。按[细粒度执行深度复核](../../policy/experiments.md#细粒度执行深度复核)分别汇总关闭代理计时的吞吐、延迟和开启计时的并发数。

    python3 "$g/read_depth.py" "$RESULTS" "$OUT"

为复现额外阶段，可从结果包中的 spec 按顺序重新生成完整计划。采集选项 --pcie 需要 NVML，它读取每秒一次的短窗口速率，只作旁证。缺少该字段的历史窗口不可补零。

```bash
PYTHONPATH="$g" python3 - "$RESULTS" "$PHASE" "$RUN" <<'PY'
import json
import sys
from pathlib import Path
from bandwidth_study import replay
root, phase, dest = sys.argv[1:]
rows = list(replay(Path(root), phase))
(Path(dest) / (phase + ".json")).write_text(json.dumps([r["spec"] for r in rows]))
print("Use paths for path controls, otherwise bench.",
      "PCIe enabled", any("pcie_kB_s" in t for r in rows for t in r["telemetry"]))
PY
```

一个实验目录只对应一份计划，正常中断后同一命令可跳过校验过的完整窗口，未完成的子目录另存。外部任务侵入、设备错误、实转率不符、端口计数重置等需先保留现场并排查，再重做受影响的配对块。所有读结束后，在存储机执行以下命令并检查 stopped.json 的 released 字段。holder 最长运行 20 小时。

```bash
touch "$RUN/holder/stop"
wait "$(cat "$RUN/holder.pid")"
cat "$RUN/holder/stopped.json"
```

### 额外的线程分派对照

[单独的诊断构建](build_worker_control.py)从同一源码及 Makefile 产物单独编译 proxy_manager.cpp，重新链接到新目录。引擎依然创建 8 个线程，只有前 $A$ 个收到带宽中转工作。配置本身的线程数字段保持 8，runner 必须从日志确认实际分派数，并对照 $A p$ 检查活跃峰值。所有线程数对照包括 $A=8$ 使用同一诊断库。它有额外取模开销，结果单列。主测和路径对照保持原来的库。

```bash
python3 "$g/build_worker_control.py" . build "$RUN/control"
python3 "$g/bandwidth_plan.py" workers "$RUN/workers.json" --blocks 5 --seed 43641
python3 "$g/bandwidth_plan.py" workers "$RUN/workerstats.json" --blocks 2 --seed 44210 --metrics
(
    export LD_LIBRARY_PATH="$RUN/control:$LD_LIBRARY_PATH"
    run_bandwidth_phase workers bench
    run_bandwidth_phase workerstats bench
)
```

## 3. 归档与复核

示例中的阶段列表仅作示范。打包时传入全部实际完成的阶段。归档不包含活动地址、LID、主机名、PID、日志或连接配置。原始 JSONL 中每行一个独立窗口，保留随机种子、参数、起止时间、成功字节、批延迟分位数、计数差分所需的原值和硬件采样。窗口内 100 ms 计数和每秒采样不可作为独立重复。

```bash
python3 "$g/bandwidth_study.py" pack "$RUN" "$RESULTS" \
    p0 depth confirm pressure diagnostic mixed paths ratio validation
python3 "$g/bandwidth_study.py" analyze "$RESULTS" "$OUT"
```

analyze 使用标准库校验每个压缩包的 SHA-256、记录顺序、配置和计数，生成 points.csv、selection.json 和 validation.csv。双深度扫描还生成 depth_effects.csv，包含不同深度取各自峰值及在同一比例下的配对比较。每个有效窗口对每个 rank 独立复核总量。95% 区间按种子配对，重采样 10,000 次，取中位数的百分位区间。少量块和全曲线多重比较都会影响覆盖率。筛查赢家仅用于冻结候选，提升用独立验证块估计。若候选无显著优势，保留完整曲线和差距。

对[这轮测量](results/depth-2026-12-18/README.md)可额外执行 `python3 "$g/verify_bandwidth_retest.py" "$RESULTS" > "$OUT/retest.json"`。它检查 P1b 全组替换、其他窗口逐字段一致、P2a 两份扫描的顺序与配置相同，并独立重算旧、新峰位和系数。带 `pilot` 后缀的阶段只用于诊断，`p1repair` 是已合入的替换副本。主计数以 `manifest.json` 的 `study.phase_counts` 为准，直接将 `archives.json` 的窗口数相加会重复计数。

在已完成独立验证并生成 calibration.json 后，执行 `python3 "$g/compare_bandwidth.py" "$RESULTS" "$OUT"` 可额外生成 aggregate.csv 和 balance.csv。汇总先在同一地址种子内对各负载的候选与基线之比取等权几何平均，再跨种子取中位数及 95% 重采样区间。drained 指 $W=1$，sustained 指 $W>1$。单格表的 balance 为较慢与较快 rank 的吞吐比，jain 为两 rank 的 Jain 公平指数。端口接收字节含协议开销，按 400 Gb/s 每口归一。

同一命令生成 routes.csv 和 route_check.json。前者把每窗有效吞吐拆为近端直达 N、跨拓扑直达 F 和经供体完成的 R。各项相对同种子的基线吞吐计算增减百分点，再取算术平均，三项可以直接相加。它是流量核算，主评估仍用配对中位数。后者对照钉住路径且有逐流完成计数的窗口，检查估算与实际的最大绝对差。该估算依赖 R 全部固定在 4/5 口、6/7 仅承载 N、各口每有效字节的报文开销接近、没有可观的背景流量。保留接近零的负残差，便于看出估算误差。

需要重绘指标图时另装 Matplotlib。在已经归档全套数据的情况下，使用以下命令。

```bash
python3 "$g/bandwidth_plots.py" "$RESULTS" "$OUT"
python3 "$g/plot_bandwidth_validation.py" "$RESULTS" "$OUT"
# 先按上文运行 probe_bandwidth.py，使用生成 probes.json 的输出目录。
python3 "$g/plot_bandwidth_probes.py" "$OUT" "$OUT"
```
