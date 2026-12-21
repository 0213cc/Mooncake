# TENT 跨实例 GPU 中转的下一阶段实验

2026-12-21 交接 · `feat/tent-gpu-read-relay` · 12 月 18–20 日的传输标定和第一轮 SGLang 实验已结束。

**下一步只做 SGLang 中长上下文推理。** 保持同一组四个网口、空闲供体和已标定的传输引擎。先用一个 GQA 模型核实每个 rank 真正提交了多少远端字节、每条 READ 多大、一次合并了多少条。通过容量、正确性和远端命中检查后，再比较四口直连、固定中转和动态中转。暂不重扫代理深度、比例或微基准。

|想了解什么|从哪里读起|
|---|---|
|每一次试验，包括中断、复测、未执行的 9.4|[逐阶段实验简表](experiment-summary.md) · [完整实验协议](experiments.md)|
|为何同样四个网口能更快，何时 TTFT 反而升高|[硬件对照与时延分解](results.md) · [31 组应用及回放对照](../benchmarks/tent_sglang_relay/results/bandwidth-comparisons-2026-12-20.csv)|
|当前算法、系数的来源和局限|[策略第 2.6–2.10 节](bandwidth.md#26-由传输曲线直接标定分流量) · [传输测量](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/README.md)|
|最接近下一轮的实验|[9.7 单个长前缀](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/README.md) · [启动与复算步骤](../benchmarks/tent_sglang_relay/README.md#一个长前缀与两个半长对照) · [实测构建指纹](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/versions.json)|

## 哪些结论可以沿用

**硬件收益来自改变 DMA 落点。** 直连 D 已可用四个网口，但跨拓扑直写的流量也汇入目标 GPU2/3。让一部分流量先就近写入 GPU0/1，再经 NVLink 送入 GPU2/3，能保持近端直写速率并增加最终交付量。相同四口、分散读双流的实测从 101.35 到 138.06 GiB/s。每个有效字节只计一次。端口流量更均匀只能作为解释，主指标仍是送达目标 GPU 的速率。

**路径有价值，比例模型的独立贡献仍待证明。** 在 16 种留出负载上，C 比 D 快 30.40%，比固定 37.5% 的 F 快 0.23%，后者的 95% 区间跨零。同为每 rank 每批 18 MiB、4 批在途，C 对 D 在 32 × 576 KiB 时为 +54.47%，在 72 × 256 KiB 时为 −17.51%。后者单独复测改为 25% 中转能提高 8.34%，批 P99 却增加 12.76%。总字节数和单条粒度都要记录，不能从这里推出通用的页数阈值。

**推理收益与一次实际提交的远端读量有关。** 六项正式推理实验共 96 次重启、394,560 个输入。下表是同一实验内的配对差，负数代表首 token 更早。TTFT 从客户端实际发送到收到第一个生成 token，差值在舍入前计算。

|场景|提交方式与到达率|C 相对 D 的平均 TTFT|可以区分的影响|
|---|---|---:|---|
|[9.6 合读](../benchmarks/tent_sglang_relay/results/bandwidth-batch-2026-12-20/README.md)|两个输入合读 90 或 108 页，每秒 4 对|−8.48 ms，−7.76%|相同到达时刻改发两条独立请求，合读率不足 2%，变为 +3.17 ms|
|[9.7 L](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/summary.json)|单个前缀 90 或 108 页，每秒 4 条|−7.29 ms，−6.89%|D 105.80 → C 98.50 ms。Store 节约 10.47 ms，其他阶段增加 3.18 ms|
|9.7 H|单个前缀 45 或 54 页，每秒 4 条|+1.52 ms|与 L 同请求率，每次读量减半|
|9.7 U|单个前缀 45 或 54 页，每秒 8 条|+2.32 ms|与 L 同为 11.75 GiB/s。Store 快 3.26 ms，读后多花 5.18 ms|

9.7 L 每 rank 每层读 50.625 或 60.75 MiB，六个重启块的平均 TTFT 均改善。但 F 为 97.71 ms，C − F 为 +0.79 ms，95% 区间 [−0.25, +2.08]。C 对 D 的 P95 降 10.29 ms，合并请求的 P99 升 24.65 ms。9.1 高峰回放的 TTFT 增量 268.57 ms 中有 266.18 ms 来自排队。下一轮要同时报告尾延迟、排队和吞吐，并保留短对照与固定份额，避免把中转本身的收益全归给动态算法。

## 冻结的实验条件

- 两台服务器。存储端提供 112 GiB 注册 DRAM。接收端有四张 H100 80 GB 和四个 400 Gb/s IB 端口。A 用 GPU0/1 做 TP2 预热，先确认目标页都在远端，再挂入本地 32 GiB。计时期间 A 保留模型和缓存，停止接收推理请求。B 用 GPU2/3 做 TP2 推理，`CUDA_VISIBLE_DEVICES=2,3,0,1`。B 的两个 rank 分别借 `mlx5_4 → GPU0 → GPU2`、`mlx5_5 → GPU1 → GPU3`。暂存显存由 B 的 TENT 进程管理。
- 9.7 使用 SGLang 0.5.23（`611a703`）、DeepSeek-V2-Lite-Chat，MLA，27 层。每页 512 token，每 rank 每层读取 576 KiB，跨层为 15.1875 MiB。MLA 的共享存储对象与两 rank 的读流量分别计量。轨迹取 FAST25-release 的前 600 秒，按块标识生成确定性 token ID。追加 32 token，贪心生成 8 token。这测量实际推理时延，不能评价语义质量。
- [启动脚本](../benchmarks/tent_sglang_relay/worker.sh)使用 `MC_USE_TENT=1`、`MC_STORE_TENT_NATIVE_RANGE_READS=1`。核对 Python 实际加载的 Store 绑定、master、引擎、模型和轨迹指纹。工作区曾含未提交代码，单看 Git 提交号不足以重建实验。9.3 的减少同步补丁未通过筛选，后续保留原同步实现。

|对照|B 的启动选项|核对配置|
|---|---|---|
|D 四口直连|`bandwidth-direct`，关闭中转|[rank 0](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/dl01/config-0.json)|
|F 固定份额|`bandwidth-relay`，两条线均取 0.375，偏置为零|[fixed.json](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/fixed.json)|
|C 动态分流|`bandwidth-relay`，显式指定版本 2 参数|[bandwidth-profile-h100-4nic.json](bandwidth-profile-h100-4nic.json) · [rank 0](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/cl01/config-0.json)|

`relay_enabled` 由外部控制。每 rank 有 8 个代理线程，冻结的每线程执行深度 `p=1`，暂存池 128 × 4 MiB。旧的 18 MiB 和 32 槽逻辑配额关闭。`W` 是传输测试产生的每 rank 在途批数。生成配置时明确传 `--profile`，`bandwidth-profile.json` 和 `queue-profile.json` 留给早期对照。

[分流代码](../mooncake-transfer-engine/tent/src/runtime/bandwidth_relay.cpp)只看本 rank 一次提交中同一规则下可分流的远端 READ 总量 $S$ 和两路未完成量 $L_D,L_R$。单位用 MiB，$S>0$ 时目标中转量为

$$
u=\min(1,(L_D+L_R)/S),\qquad
x=(1-u)\max(0,0.5S-1.75)+u(23/64)S.
$$

小读按整条分配，等距时选较少中转。超过暂存块的大读可切一个 64 KiB 对齐前缀。[执行器](../mooncake-transfer-engine/tent/src/runtime/proxy_manager.cpp)独立推进。引擎不需要模型、页数、层号或首层探测。$u$ 近似反映本进程的积压，无法直接感知外部拥堵。共享端口计数另用于选卡。[当前 Store 同步读](../mooncake-store/src/client_service.cpp#L244)逐组等待，9.7 供体实测份额 44.853%，与 $u=0$ 的整窗推算吻合，$u=1$ 的预测为 35.557%。[整窗计数](../benchmarks/tent_sglang_relay/results/bandwidth-allocation-2026-12-20.csv)不能证明每次调用的 $u$ 都为零，也不足以证明在线插值带来了 TTFT 收益。

## 下一轮怎样选负载

**可检验的假设**　在相同物理资源、相同输入和可控排队下，如果单次提交足够多的远端 KV，且单条 READ 的粒度合适，中转节约的 Store 时间更可能超过其他阶段增加的时间。参数规模、上下文长度、远端命中率分别记录。更大模型可能只增加层数，更长输入也可能被设备或本地缓存命中。两者都不能单独保证收益。

### 固定远端命中的前缀 token 数，比较 KV 读量

**同样从远端命中 27,648 个前缀 token，两个 rank 读完所有层，Qwen2.5-14B 和 32B 的预计读量分别是 DeepSeek-V2-Lite-Chat 的 3.16 倍和 4.21 倍。** 选择这个长度是因为 [9.7](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/README.md#全量结果与敏感性) 已有 54 页的对照，两个候选模型在默认上下文长度内也能容纳它。跨模型比较固定远端命中 token 数，单次读量和整请求读量都是观测结果。

按 TP2、BF16 KV、每页 512 token、54 个完整页全部从远端读取计算。每份数据对每个实际读取它的 rank 计一次，不重复计入中转第二跳，不含协议开销。下表给出单请求送达两个目标 GPU 的有效字节，远端去重后的存储占用另算。

|模型|层数|每 rank 每层每 token|每 rank 每层 54 页|两 rank 全层每 token|两 rank 全层每请求|相对 DeepSeek|
|---|---:|---:|---:|---:|---:|---:|
|DeepSeek-V2-Lite-Chat，实测核对|27|1,152 B|30.375 MiB|60.75 KiB|1.6018 GiB|1.00×|
|Qwen2.5-14B-Instruct，估算|48|2,048 B|54 MiB|192 KiB|5.0625 GiB|3.16×|
|Qwen2.5-32B-Instruct，估算|64|2,048 B|54 MiB|256 KiB|6.75 GiB|4.21×|

设 $T$ 为实际从远端取回完整 KV 的前缀 token 数，$b$ 为每 rank 每层每 token 的字节数，$L$ 为层数。两 rank 均按该布局读取全部层时，每 rank 每层读取 $Tb$，整请求共读取 $2LTb$。换成其他相同的 $T$，上表的倍数保持不变。若存在局部命中、稀疏选页、跨请求合读或跨 rank 复用，按实际远端字节统计。

- [DeepSeek 的 MLA 配置](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json)对应 512 维压缩 KV 和 64 维位置编码分量，$(512+64)\times2=1{,}152$ B。每页 576 KiB。当前两个 rank 分别读取共享的存储对象。[9.7 汇总](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/summary.json)中 `pooled.direct.H54` 的 `remote_bytes` 除以 `requests` 得到 1,719,926,784 B，和上表一致。U54 及 F、C 的同长度组也一致。
- [Qwen2.5-14B](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/main/config.json) 和 [32B](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/main/config.json) 均为 8 个 KV 头、头维度 128。假设两 rank 均分 KV 头，K、V 各存一份，$b=2\times(8/2)\times128\times2=2{,}048$ B。每页 K 和 V 合计 1 MiB，可能拆成两个 512 KiB 范围。需核对实际布局、分层读取支持和分片粒度。
- **对中转的意义**　两款 Qwen 的每 rank 每层读量都是 DeepSeek 的 1.78 倍。32B 比 14B 多搬 33.3%，增量全部来自多出的 16 层。若逐层提交方式不变，32B 每层的可分流字节与 14B 相同。每层读量也可能被拆成多次提交，不能用整请求字节数直接推断单次 TENT 提交大小或 TTFT 提升。

先验证 14B，再考虑 32B。两个 Qwen 配置的 `max_position_embeddings` 均为 32,768。保留 32 个后缀和 8 个输出 token 时最多放 63 个完整前缀页。先在此范围内验证，扩展 RoPE 的实验另列。

- **存储容量**　14B 若两 rank 各存独立分片，完整逻辑页占 96 MiB。旧快照的 5,940 页需要 556.875 GiB。第一轮可试 16 个互异的 54 页前缀，半长复用各自前 27 页，共约 81 GiB。用实际唯一键数、分配开销、远端段余量及 B 的设备命中验证。若循环复用导致本地命中，先调整工作集和放置再计时。32B 同方案需 108 GiB，需重新缩减并实测余量。
- **到达率**　14B 按 54 页、每秒 4 条算，两 rank 已需 20.25 GiB/s。沿用 9.7 的请求率会同时改变传输负荷和排队。先用 D 的独立推理先导确定各组都能完成的低负载速率 $r$，再冻结计划。若要先对齐 11.75 GiB/s，可从约 2.32 条/s 估算，具体以远端实际字节为准。

### 按顺序执行

1. **核对真实读法。** 在原双机环境确认资源空闲、模型文件、版本与拓扑。检查所装 SGLang 的 `mooncake_direct_linker.py` 及 [Store 调用记录](../benchmarks/tent_sglang_relay/serve.py)。先让 A 预热一个可校验前缀，B 在 D 与 C 各读一次。逐 rank 对照对象键、K/V 分片、端口流量、远端与本地字节、每次 TENT 提交的条数和长度分布。若两者没有走同一原生接口或出现回退，先查清再扩量。Store 调用边界不一定就是 TENT 提交边界。
2. **独立适配新模型。** [worker.sh](../benchmarks/tent_sglang_relay/worker.sh) 中的 65,536 总 token 池、16 个并发请求和 8,192 分块需要重新验算。[前缀与键](../benchmarks/tent_sglang_relay/bandwidth_lengths.py)写有 `<512I`、`_cp0_pp0_k` 和固定长度。[页校验](../benchmarks/tent_sglang_relay/check_pages.py)、[统计](../benchmarks/tent_sglang_relay/prefix_summary.py)、[读序校验](../benchmarks/tent_sglang_relay/bandwidth_long_reads.py)及[批量对照](../benchmarks/tent_sglang_relay/bandwidth_batch.py)依赖旧布局或固定组数。[9.7 初始化](../benchmarks/tent_sglang_relay/bandwidth_long_setup.py)还会核对 9.6 快照。新建独立实验入口并保存新快照，保留历史校验，避免只换 `MODEL_PATH` 就开跑。
3. **先做一个模型的主对照。** L 为 54 页、每秒 $r$ 条，H 为 27 页、每秒 $r$ 条，U 为 27 页、每秒 $2r$ 条。独立 HTTP、同前缀族、后缀 32、生成 8。三种配置共享输入、时间表、放置和重启流程。参考[原顺序表](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/order.json)，六个完整重启块覆盖 D/F/C 全部排列，窗内镜像轮换 L/H/U。先冻结判断标准和排除规则，保留所有慢请求。之后再测不同负载率下满足同一尾延迟目标的可持续吞吐，以及第二个模型。
4. **报告主结果与失败边界。** 主对照为 L 的 C − D 平均 TTFT，按完整重启块配对并重采样给 95% 区间。同时列 F − D、C − F 和 H/U，区分路径增益与策略增益。报告 P50/P95/P99、TPOT、完成率、请求与 token 吞吐、排队、Store 耗时、读后时间、读期间有效带宽和各口流量。若 Store 提速而 TTFT 没改善，按上述分段解释。若 C 与 F 接近，论文中应明确动态策略的额外收益尚未确立。
5. **单列正确性与稳定性。** 9.7 的 C/D 在 L 上输出摘要全同，合计有 28/11,520 对不同，均发生在 H/U。新模型先比串行输出、读回字节和键，再单列并发差异。9.5 曾丢失远端段，9.7 存储段进程相邻重启的 RSS 增量中位数约 529 MiB。监测内存、QP、MR 和远端命中，按预先约定的块边界重建专用段。异常块保留现场并整块重跑，现有数据不能确定资源增长的根因。

## 归档与离线复算

本轮新增的实验在两个 `benchmarks/` 目录中保留汇总表、不同配置样例、重启次序、版本、清单与复现程序。已有历史数据保持原样。逐请求、逐层、硬件采样、重复配置、图和中断记录随完整实验归档保存。逐文件校验以解包后的原目录为准。仅阅读结果或分析汇总表无需解包。

本次从归档复算了 22 份传输统计、6 组正式推理汇总、9 张跨实验表及早期校准和容量汇总，均与保留文件逐字节相同。9.7 所列 55 份驱动和测试脚本与记录一致。[9.0 有四份脚本](../benchmarks/tent_sglang_relay/results/bandwidth-2026-12-19/README.md#工作负载与复算)在归档前已迭代，精确重建该轮代码环境需另找对应旧版本。

本机归档索引位于仓库旁的 `../Mooncake-relay-archive/2026-12-21/README.md`。从仓库根目录运行 `bash ../Mooncake-relay-archive/2026-12-21/recheck.sh` 可在临时目录复算并核对上述 43 份结果。15 个包按实验保存，包内路径以仓库根目录为起点。换机器时需另行提供这些包，Git 中的 [SHA-256 清单](relay-archives.sha256)用于校验。后续实验也在仓库外写完整记录，校验后再选取汇总表和配置入库。

在仓库根目录用 Bash 运行以下示例。`python` 指向 Python 3，本次离线核对用 3.13。它会在独立临时目录恢复数据，并逐字节比较 9.7 的汇总，原工作区保持不变。

```bash
set -euo pipefail
repo=$PWD
packs="$repo/../Mooncake-relay-archive/2026-12-21/experiments"
(cd "$packs" && shasum -a 256 -c "$repo/policy/relay-archives.sha256")
audit=$(mktemp -d)
echo "$audit"
for name in tent_sglang_relay tent_gpu_relay_policy; do
    dest="$audit/benchmarks/$name"
    mkdir -p "$dest"
    cp "benchmarks/$name/"*.py "$dest/"
done
cp -R policy "$audit/"
while read -r digest pack; do
    tar -xzf "$packs/$pack" -C "$audit"
done < "$repo/policy/relay-archives.sha256"
cd "$audit/benchmarks/tent_sglang_relay"
r=results/bandwidth-long-2026-12-20
python bandwidth_long.py analyze "$r" > "$audit/long.json"
cmp "$audit/long.json" "$r/summary.json"
echo "9.7 summary.json OK"
```

继续在临时目录按[跨阶段复算说明](../benchmarks/tent_sglang_relay/README.md#跨阶段比较)或[传输复核步骤](../benchmarks/tent_gpu_relay_policy/BANDWIDTH.md#3-归档与复核)核对其余结果。复算 9.7 的分析只需该轮数据，重新执行当时的预热与回放还需要上一轮的输入及实际双机环境。
