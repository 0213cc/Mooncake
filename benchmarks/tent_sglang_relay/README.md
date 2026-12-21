# SGLang 跨实例 GPU 中转实验

[下一阶段与归档说明](../../policy/README.md) · [实验简表](../../policy/experiment-summary.md) · [31 组跨阶段对照](results/bandwidth-comparisons-2026-12-20.csv)

> 12 月 14 日起的实验在仓库内保留结果表、配置、版本和复现程序。下面涉及逐请求、逐层或硬件采样的复算命令都在[解包后的独立工作副本](../../policy/README.md#归档与离线复算)中执行。完整性检查使用原始清单，直接对精简目录执行会报告文件缺失。

实例 A 在物理 GPU0/1 上预热 KV 页，实例 B 在物理 GPU2/3 上接收重复请求。两个实例均为 TP=2。A 在回放期间保留模型和设备缓存，停止接收推理请求。B 的两个 rank 可以分别借用 GPU0、GPU1 的显存作为 RDMA 落点，随后经 NVLink 把数据送达运行推理的 GPU2、GPU3。中转显存由 B 的 TENT 进程注册和管理。

## TENT 带宽分流

[跨阶段总结](../../policy/results.md)同时列出四口直连、固定 37.5% 与动态中转的对照，并区分最终交付带宽、已发出读取的有效速率和首 token 时延。

[带宽策略](../../policy/bandwidth.md)直接对 TENT 合并后的远端 READ 做字节分配。先跑[双机纯传输](../tent_gpu_relay_policy/results/depth-2026-12-18/README.md)，再冻结传输配置做端到端验证。SGLang 只提供真实读请求和客户端观测，页数与层信息只供核验。历史队列脚本不参与带宽决策。

[双请求配对结果](results/bandwidth-2026-12-19/README.md)包括 18 次重启、129,600 个正式请求。平均 TTFT 从 101.46 降至 98.82 ms，48 条目标远端读的收益最稳定。16、32 条的全量区间包含零。实验固定配对并清设备缓存。

[独立到达与短时高峰](results/bandwidth-open-2026-12-19/README.md)另有 18 次重启、103,680 个正式响应。相同四个端口，六块读取期间有效带宽都提高，块内相对增幅平均 7.93%。平均 TTFT 则从 355.21 增至 623.79 ms，增加量约 99% 来自排队。12 req/s 下两组都很少满足稳定条件。两种到达方式分别报告。

[动态分流与固定 37.5%](results/bandwidth-share-2026-12-19/README.md)用 12 次独立重启比较两种已启用中转的配置。实际分流从 37.37% 增至 44.07%。平均 TTFT 从 615.10 降至 500.28 ms，其中排队减少 111.52 ms。读期间有效速率差 −0.54% [−1.91%, +0.62%]。12 req/s 下两组都经常积压。

[去掉接收端推理的固定页复核](results/bandwidth-ranges-2026-12-20/README.md)共 3,600 次双 rank 会话。C 的单请求加权读时比直连低 14.92%，混合窗口的整段有效吞吐高 22.30%。仅省去代理默认流同步的 R 没有通过预定筛选，代码和 GPU 测试保存在[独立补丁](results/bandwidth-ranges-2026-12-20/relay-copy.diff.gz)。9.4 因此跳过，9.5 使用原构建的 D 和 C。

[9.5 固定平均到达率](results/bandwidth-spacing-2026-12-20/README.md)保留 23,040 个正式响应。8 req/s 下，同时发两个独立请求很少产生合读。平均 TTFT 变化为 +1.58 [−0.18, +3.28] ms，均匀到达时为 +2.44 [+1.48, +3.39] ms。全部请求的读取期间速率提高 6.30%。首次存储故障单列，六块均完整重跑。

[9.6 单独与批量提交](results/bandwidth-batch-2026-12-20/README.md)共 34,560 个输入。同一批量接口内，直连、动态中转与固定 37.5% 的平均 TTFT 为 109.20、100.72、100.40 ms，两种中转六块均提速。相同到达计划下发两个独立请求，动态中转反而慢 3.17 ms。归档包括首帧和全部输出核对。

[独立复核 9.3](results/bandwidth-ranges-repeat-2026-12-20/README.md)在重建的专用段上重做全部 3,600 个会话。C 相对直连的整段吞吐提高 20.21%。R 相对 C 从首轮的 2/6 块更快，变为复测的 6/6 块更快。结果分别保留，接收端继续使用原构建。

[9.7 独立长前缀请求](results/bandwidth-long-2026-12-20/README.md)新建专用 Store，完成 34,560 个输入。每次取 90 或 108 页、每秒 4 条时，D / C / F 的平均 TTFT 分别为 105.80 / 98.50 / 97.71 ms。后两组各六块都快于 D。半长前缀在同请求率和同字节率两种对照下均退化。三种流量合在一起，C 的平均 TTFT 只比 D 低 0.29 ms，区间包含零。长前缀 C 的 P99 比 D 高 24.65 ms。

六项带推理的正式回放共 96 次重启、394,560 个输入，另有两次不加载接收模型的 Store 复核。以下表格从同一套已归档数据生成，随附[汇总步骤](#跨阶段比较)。在本目录、使用本轮 SGLang 的 Python 环境运行 `python3 -m unittest discover -s . -p 'test_bandwidth_*.py'` 可检查驱动和统计逻辑。本轮在远程机上通过 94 个相关测试。

|问题|数据|
|---|---|
|平均与尾部时延、读期间带宽如何变化|[31 组对照](results/bandwidth-comparisons-2026-12-20.csv) · [TTFT 五段时间](results/bandwidth-times-2026-12-20.csv)|
|共用了哪些链路、实际中转多少|[物理流量](results/bandwidth-ports-2026-12-20.csv) · [逐 rank 预测与供体 TX](results/bandwidth-allocation-2026-12-20.csv)|
|结果在不同时间和前缀上是否稳定|[两次 9.3](results/bandwidth-replication-2026-12-20.csv) · [各前缀](results/bandwidth-prefix-effects-2026-12-20.csv) · [镜像窗口](results/bandwidth-repeatability-2026-12-20.csv)|
|输出是否一致|[同输入上下文](results/bandwidth-output-contexts-2026-12-20.csv) · [三种配置均相对独立的交集](results/bandwidth-isolated-2026-12-20.csv)|

### 同一构建复测 TTFT

用 `WITH_STORE=ON`、`USE_TENT=ON`、`USE_CUDA=ON` 构建 store、mooncake_master 和 TENT 运行库。两机的专用 Store 不复用其他作业的 master。启动前分别在推理与存储机挂载 32、112 GiB DRAM 段，配置见下文复现部分，两个段均开放 mlx5_4/5/6/7。运行目录需为私有目录，含本目录的 Python 和 Shell 脚本、原始轨迹和指向新构建的 overlay。A 使用 `RUN_NAME=seed` 启动 four-direct，健康检查通过后再执行预热。B 由脚本逐次启动。

启动首个模型前，按 worker 的包搜索路径检查两级导入。覆盖目录包含 `mooncake/__init__.py`、与当前源码一致的 `mooncake/store/` 子目录，以及指向本轮构建的 `_store` 扩展。只验证 `from mooncake import _store` 会漏掉 SGLang 调用的公开接口。以下检查不启动模型。

```bash
PYTHONPATH="$RELAY_OVERLAY:$SGLANG_SOURCE:$SGLANG_SITE" LD_LIBRARY_PATH="$TENT_LIBS" \
    "$SGLANG_ENV/bin/python" - <<'PY_CHECK'
import os
from pathlib import Path
from mooncake import _store
from mooncake.store import MooncakeDistributedStore

binding = Path(_store.__file__).resolve()
assert binding.parent == (Path(os.environ["TENT_BUILD"]) / "mooncake-integration").resolve()
assert MooncakeDistributedStore is _store.MooncakeDistributedStore
PY_CHECK
```

- `bandwidth-direct` 关闭中转，`bandwidth-shared` 只增加跨进程网卡计数。二者与 `bandwidth-relay` 一起复用[传输端的配置生成器](../tent_gpu_relay_policy/bandwidth_config.py)，使用相同四口、同版 native ranged reads、每 rank 8 个代理线程和 128 个物理暂存块。仅分流组启用带宽模型。共享状态在每次运行的全新目录中创建。
- [回放脚本](bandwidth_replay.sh)按 order.json 给出的块和组顺序，每次还原专用 Store 中的预热页、重启 B、逐字节验证各 rank 的 48 页、发 108 个单请求。随后先串行发送 54 个双请求批次，单独记录为 isolated，再以 12 req/s 连续 600 秒，发出 3,600 对。两种负载分表。每批前调用 flush_cache，首 token 按首个包含生成 token 的 SSE 事件计时。
- [核验程序](bandwidth_replay.py)对比输入摘要、计划到达、两 rank 的 Store 会话和逐层字节、额外 GPU 进程、四口与 NVLink 计数。串行双请求逐批核对页身份。持续回放按全部请求统计，并单列交集内确实按目标读取的批次。同时核验引擎构建、冻结参数和逐层中转准入。

在推理机已配置下文的环境和专用双段、A 已就绪的条件下，示例生成 6 个配对块，三个组的 6 种顺序各用一次。每个组在第一、二、三位各出现两次。D 和中转的先后顺序逐块反转。先把选定的 profile 复制到新建结果目录下。按独立验证设置并导出 `RELAY_DEPTH`，不根据 TTFT 更改。

```bash
cd "$RELAY_ROOT"
export RELAY_KV_PLACEMENT="$RELAY_ROOT/holder/warmed-placement.json"
export RELAY_BANDWIDTH_CONFIG="$REPO/benchmarks/tent_gpu_relay_policy/bandwidth_config.py"
export REPLAY_OUTPUT="$RELAY_ROOT/result"
export RELAY_BANDWIDTH_PROFILE="$REPLAY_OUTPUT/profile.json"
export RELAY_PROFILE_SHA256="$(sha256sum "$RELAY_BANDWIDTH_PROFILE" | cut -d' ' -f1)"
export RELAY_EXPECTED_SHA256="$(sha256sum "$TENT_BUILD"/mooncake-integration/_store.*.so | cut -d' ' -f1)"
curl -fsS "$MASTER_ADMIN/get_segments_detail" >seed/segments.json
"$SGLANG_ENV/bin/python" long_prefix.py warm seed
python3 bandwidth_replay.py order "$REPLAY_OUTPUT"
bash bandwidth_replay.sh
python3 bandwidth_replay.py analyze "$REPLAY_OUTPUT" | cmp - "$REPLAY_OUTPUT/summary.json"
python3 plot_bandwidth_replay.py "$REPLAY_OUTPUT"
```

`summary.json` 同时保留每次重启的结果、所有请求的分布及块内配对差。相对 D 的两个比较用 `relay`、`shared` 标识，中转相对仅共享计数的比较用 `relay_vs_shared`。计划到达至首 token 还包含清缓存及发送前等待。置信区间按完整配对块重采样，持续回放与串行诊断分开计算。

### 独立到达验证

[第二套回放](bandwidth_open.sh)使用相同 TENT 二进制、profile 和深度。在新建私有目录中复用上文导出变量和启动环境，使用新的空 master。先仅挂远端 112 GiB 并启动 A，令 A 正常预填充后，再由脚本挂入本地 32 GiB。保留首次请求、变速期间的积压与排空时间，计时期间不主动清缓存，不合并客户端请求。每次重启 B 都使用相同的完整 600 秒轨迹。输入清单、校验与统计约定见[实验方案](../../policy/experiments.md#91-独立到达自然合批的复核)。

```bash
cd "$RELAY_ROOT"
"$SGLANG_ENV/bin/python" e2e_workload.py conversation_trace.jsonl --output original-plan.json
"$SGLANG_ENV/bin/python" bandwidth_open.py plan plan.json
"$SGLANG_ENV/bin/python" bandwidth_open.py order "$REPLAY_OUTPUT" --blocks 6
bash bandwidth_open.sh warm
bash bandwidth_open.sh replay
"$SGLANG_ENV/bin/python" bandwidth_open.py analyze "$REPLAY_OUTPUT" | cmp - "$REPLAY_OUTPUT/summary.json"
python3 plot_bandwidth_open.py "$REPLAY_OUTPUT"
```

供体只发送原清单的首轮 120 个独立前缀。原 13 窗口在供体和接收端都触发持续积压保护，详见[供体中断](results/bandwidth-open-2026-12-19/pilot-warm/README.md)和[接收端中断](results/bandwidth-open-2026-12-19/pilot-direct/README.md)。正式轨迹保留相同输入顺序及全部 5,760 条请求，以短脉冲代替持续过载。`plan` 校验原文件及新清单的 SHA-256。预热和正式计时分别记录，不复用中断的快照。

`e2e_formal.py` 默认在已到计划时刻但尚未完成的请求连续 10 秒超过 40 条时中止。本次前 3 块及第四块首次运行保留默认设置。第四块 C 触发中断后，从重新执行第四块开始，在回放命令之前设置 `export TENT_REPLAY_BACKLOG_LIMIT=80`，后续各阶段沿用。原来的 40 条仍为容量失败判据，记录首次持续越线时刻和采样峰值。80 条只用作强制退出阈值。遇到请求错误立即终止。修订前后分开汇总，并单列首次中断的公共前缀对照。

[分析脚本](bandwidth_open.py)保留所有请求的计划和发送时间、首 token 及完整响应耗时、缓存统计和输出摘要。快照只保留前缀序号和匿名页编号。根据同一页的两次复用间隔核对实读量所属请求，以便将到达档需求与按完成时刻计的跨窗实际流量分开。

### 固定 37.5% 与传输模型的独立复核

[固定份额对照](bandwidth_share.py)先确认上一步的 18 次重启已完成，直接接续使用供体、两段注册内存和快照。两组均启用中转、共享网卡计数和相同的执行深度。使用[标定文件](../tent_gpu_relay_policy/results/depth-2026-12-18/calibration.json)里的固定线与所选双线。F、C 的 48 页探针在每层分别中转 18 和 21 条。运行前设置 `CALIBRATION` 为该文件的绝对路径。新目录由脚本创建，计时前继续独立重启 B。

```bash
export SHARE_OUTPUT="$RELAY_ROOT/share"
"$SGLANG_ENV/bin/python" bandwidth_share.py prepare "$SHARE_OUTPUT" \
    --source "$REPLAY_OUTPUT" --calibration "$CALIBRATION"
bash bandwidth_share.sh
"$SGLANG_ENV/bin/python" bandwidth_share.py analyze "$SHARE_OUTPUT" | cmp - "$SHARE_OUTPUT/summary.json"
```

按两个 rank 的实际会话成员做辅助分析时，在两份回放各自完成后运行 `python3 bandwidth_sessions.py "$dir" "$dir/sessions.csv"`，其中 `dir` 分别为 `REPLAY_OUTPUT` 和 `SHARE_OUTPUT`。两套配对重启独立统计。该分析仅用于诊断，见[实验约定](../../policy/experiments.md#辅助分析口径)。

### 传输复核与到达间隔对照

时间校验使用本次 SGLang 源码中 `srt/managers/scheduler.py`、`scheduler_components/ipc_channels.py` 和 `srt/observability/req_time_stats.py` 的语义。各 rank 独立记录进入前向的时间，HTTP 元数据经 TP0 发送。按 1 ms 容差将 `forward_entry_s` 与 TP0 首次 Store 调用比较。跨 rank 计算读取跨度时仍取实际最早开始和最晚结束。TP1 可能早于 TP0 的时间戳，不能将其裁剪到 TP0 的起点。见[实际样本与复核](results/bandwidth-share-2026-12-19/README.md#校验与下一步)。

先用 `python3 bandwidth_prefill.py "$dir" "$dir"` 和 `python3 bandwidth_cohorts.py "$dir" "$dir/cohorts.csv"` 对已完整归档的 5,760 请求轨迹做辅助分析。前者读各轮的 `prefill.jsonl.gz`，可在原始接收端用 `python3 bandwidth_prefill.py "$raw" "$dir/$name/prefill.jsonl.gz" --pack` 从一次完整启动的 B.log 提取。归档含 TP0 每个预填充批次的计数，不含日志原文。后者将会话成员相同时的单请求、联合读取与单请求中相对独立的部分分开列出。两侧都没有已运行请求，且到服务结束后 1 ms 仍没有下一批进入的单请求，才记入最后一类。它不能识别每个 GPU 内核的参与者。

按时间窗口检查排队时使用 `python3 bandwidth_backlog.py "$dir" "$dir/backlog.csv"`。对同一窗按计划编号的相邻请求，记录 `forward_entry_s` 的差。合批的同一时间戳按零计，倒序计负并单列。总和是最后与最先请求进入计算的时差。减去计划到达时差后，剩余量可以分成客户端发送时间的偏离、请求进入等待队列前的残差和窗口首尾两请求的排队差。这是端点恒等式，不能给出每项的因果贡献。总体排队另取该窗口全部请求的均值。

运行 `python3 bandwidth_activity.py "$dir" "$dir/activity.csv"` 复算读取期间的有效速率。将两个 rank 的逐层 Store 调用时间区间取并集，去掉重叠时间的重复计数，用最终交付的远端字节除以并集时长。整轮速率则用相同分子除以计划时长与实际排空时长的较大值。读取期间包含软件等待、调用开销和部分空闲，未覆盖两次调用之间的间隔。这个比值不能当作 RDMA 物理线速或可持续请求率。

对每一层的完成时刻运行 `python3 bandwidth_timeline.py "$dir" "$dir/timeline.csv"`。同一块内按请求编号匹配，两组、两个 rank 都恰好读取相同请求集合的全部页时才纳入。每层取两个 rank 中较晚的 Store 返回时刻，记录从 `forward_entry_s` 到该时刻、再到首 token 的时差。合批时每个请求各记一次。主机时间线没有 GPU 内核的开始和完成事件，最后一层读返回到首 token 之间还包含调度、计算和发送等工作。分组统计用于解释全量对照，不能直接估算单层计算耗时。使用 `python3 plot_bandwidth_timeline.py "$dir"` 重绘每层的配对差值图。

按重启核对容量失败时使用 `python3 bandwidth_guard.py "$dir" > "$dir/overload.json"`。在 9.1 的完整归档内保留 [第四块首次中断](results/bandwidth-open-2026-12-19/interrupted-r04/README.md)。复核程序会校验中断前的请求编号、页身份和两侧完整读量，并分别给出首次尝试和重跑在相同到达序列上的结果。未中断的前三块没有保存实时积压峰值，峰值字段留空。

[9.3 的传输检查](../../policy/experiments.md#93-固定页集合单独检验第二跳的提交开销)继续使用 9.2 的供体、Store 和全部快照，B 退出后单独运行。在单独的源码副本中应用[归档补丁](results/bandwidth-ranges-2026-12-20/README.md#环境与处理决定)并构建候选库。指定 `RANGE_BUILD`、`RANGE_OVERLAY` 和 `RANGE_SHA256` 为候选构建目录、指向这个版本的 Python 覆盖目录及其 `_store` 的 SHA-256。原始构建、`RELAY_EXPECTED_SHA256` 和供体保持不动。先确认候选库及原库依赖的其他动态库一致。两个读进程分别绑定 50–69 和 72–91 号 CPU。连接预热后，对全部线程重新设置并核验亲和性，计时结束时再检查一次。计时前后的两次显存探针各覆盖不同的 108 页，计时部分不记录逐条路由。每组会话都必须检查返回长度。若重新测量，使用新的空目录，先检查旧的原始运行目录中仍有 d01 和 r01 的两份接收端配置。

```bash
export RANGE_OUTPUT="$RELAY_ROOT/ranges" RANGE_WORK="$RELAY_ROOT/range-readers"
bash bandwidth_ranges.sh
"$SGLANG_ENV/bin/python" bandwidth_ranges.py "$RANGE_OUTPUT"
```

运行下一阶段前，先检查 `summary.json`、逐轮计时和两台主机上的进程记录。`proceed` 只用于选择复测的实验版本，和运行时按字节决定中转比例的逻辑相互独立。下面的命令按[预先指定的顺序](../../policy/experiments.md#94-和-95-回到-sglang)执行。若 `proceed` 为假，跳过以 copy 为目标的三条命令，直接执行 spacing。此时沿用原构建和 C 组，不需要 `--previous`。运行前确保 `RELAY_BANDWIDTH_CONFIG` 指向原始配置生成器。

```bash
export COPY_OUTPUT="$RELAY_ROOT/copy"
"$SGLANG_ENV/bin/python" bandwidth_copy.py prepare "$COPY_OUTPUT" --study copy \
    --share "$SHARE_OUTPUT" --ranges "$RANGE_OUTPUT"
bash bandwidth_copy.sh

export COPY_OUTPUT="$RELAY_ROOT/spacing"
"$SGLANG_ENV/bin/python" bandwidth_copy.py prepare "$COPY_OUTPUT" --study spacing \
    --share "$SHARE_OUTPUT" --ranges "$RANGE_OUTPUT" --previous "$RELAY_ROOT/copy"
bash bandwidth_copy.sh
```

本轮 9.5 的[第一次运行](results/bandwidth-spacing-2026-12-20/interrupted/README.md)失去远端段。替换时先按 9.1 的步骤重建 Store，在新目录设置相同计划、直连内容参考及 profile，创建新的远端预热记录。对刚执行完 `prepare`、尚未计时的 spacing 目录运行 `python3 bandwidth_snapshot.py "$COPY_OUTPUT" "$RECOVERED_OUTPUT/snapshot"`，路径指向第二次预热输出。运行前在私有目录比较两次 `seed/keys.txt` 和 `seed/page_index.json`，不能将这些原始键放入公开结果。普通首次复现无需这一步。存储机使用 `python3 bandwidth_holder.py "$(cat holder/segment.pid)" holder/resources.csv` 采样，计数为四个端口上所有进程的总量。归档 `holder.csv` 只保留从第一次到最后一次计时之间的采样。

离线复核使用 `python3 bandwidth_copy.py analyze "$COPY_OUTPUT"`。等速率实验每个请求单独建立 HTTP 连接，首 token 由相应流中第一次出现生成 token 的时刻确定。每个窗口时长 60 s，重放同样的 480 个输入。U 组的相邻计划时刻相差 125 ms，P 每 250 ms 同时发两条。按计划时刻归组。脚本逐请求匹配两个 rank 的完整页集合，并额外记录同一会话是否包含相应的两个输入。P 的实际合批率和首 token 是两个独立观测量。

9.5 还需要每次 B 的 TP0 预填充日志，原始日志保留在实验机。下列命令中的第一组只在从实验机提取计数时运行，已归档的复算可以直接从第二组开始。只保留每批的输入数、新 token 数、缓存 token 数和三项队列计数。

```bash
for r in dp0{1..6} xp0{1..6}; do
    python3 bandwidth_spacing.py "$RELAY_ROOT/$r" "$COPY_OUTPUT/$r/prefill.jsonl.gz" --pack
done

python3 bandwidth_pairing.py "$COPY_OUTPUT" "$COPY_OUTPUT/pairing.csv"
python3 bandwidth_spacing.py "$COPY_OUTPUT" "$COPY_OUTPUT"
python3 plot_bandwidth_followup.py "$COPY_OUTPUT"
python3 plot_bandwidth_pairing.py "$COPY_OUTPUT"
```

### 相同到达时刻的两种 HTTP 提交方式

[9.6 方案](../../policy/experiments.md#96-在相同时间提交两个输入区分客户端组织方式与中转份额)接续使用 9.5 的供体、两段、预热键和相同配置。使用 `/generate` 的两种输入方式。在批量调用中按返回的 `index` 记录每个流的第一个 token，逐项核对终止状态和长度。B 表示批量接口，是否共同执行再从会话和预填充日志核对。计时后仍检查 12 个串行输出。此阶段和 9.7 由驱动在每次运行后提取 TP0 计数。

```bash
export BATCH_OUTPUT="$RELAY_ROOT/batch"
"$SGLANG_ENV/bin/python" bandwidth_batch.py prepare "$BATCH_OUTPUT" \
    --previous "$COPY_OUTPUT" --share "$SHARE_OUTPUT"
bash bandwidth_batch.sh
python3 bandwidth_batch.py analyze "$BATCH_OUTPUT" | cmp - "$BATCH_OUTPUT/summary.json"
python3 bandwidth_spacing.py "$BATCH_OUTPUT" "$BATCH_OUTPUT"
python3 bandwidth_frames.py "$BATCH_OUTPUT" "$BATCH_OUTPUT"
python3 plot_bandwidth_followup.py "$BATCH_OUTPUT"
```

本次构建使用非增量 SSE，`stream_interval=1`。首次直连的[中断与复核](results/bandwidth-batch-2026-12-20/interrupted/README.md)说明中间帧的列表可能比声明计数长。客户端逐个输入跟踪响应 ID，用累计计数计时，核验完整列表前缀及结束帧。每条请求的 `frame_counts` 为按到达顺序排列的 [声明计数, 列表长度]。首帧声明数必须为 1，列表长度不得低于声明数，结束时两者均须为 8。`frames.csv` 列出首帧和中间帧超前的次数。`frame-sensitivity.csv` 用同一对照的两侧同时满足条件的输入，分别核对首帧严格一致、每帧逐个一致和成对输入首帧都一致时的 TTFT。

9.5 和 9.6 的每个结果目录另用 `python3 bandwidth_activity.py "$dir" "$dir/activity.csv"`、`python3 bandwidth_timeline.py "$dir" "$dir/timeline.csv"` 与 `python3 plot_bandwidth_timeline.py "$dir"` 复核读取期间带宽和逐层返回时刻。各组的配置和判据见[实验方案](../../policy/experiments.md)。JSON 逐字节对照使用同版本 Python 和相同的文件编码。跨版本复核应按字段比较浮点值并保留原文件。

在 9.5、9.6 和 9.7 中，分别令 `dir` 指向该阶段的归档，执行 `python3 bandwidth_resources.py "$dir" "$dir/holder-windows.csv"`。程序按每次运行的起止时刻从 `holder.csv` 取样，计算存储机 cgroup 的最小内存余量、实验段进程的 RSS 中位数，以及四个端口的 QP 和 MR 总数的中位数。变化量按实际重启次序计算。9.3 复核的单轮耗时短于采样间隔，只报告整个阶段的监控结果。

在 9.6 与 9.7 之间用新专用 Store 检查一次[9.3 的可重复性](../../policy/experiments.md#存储故障后的独立复核)。先按 9.1 重新预热，比较完整的键表、页索引和两份 snapshot 中的 prompts 与 setup。保留 9.1 的 d01、r01 配置，将 9.2 的绝对目录传给 `SHARE_OUTPUT`。使用空的 `RANGE_OUTPUT`、`RANGE_WORK`，按原 9.3 的环境和命令完整运行，复查两次的所有 `config-*.json` 与 `probe-*.json` 中的 references。再释放该专用 Store。

归档中的[独立复核程序](bandwidth_replication.py)还会对照两次的全部读取顺序、配置和 GPU 摘要。下式从两次的计时窗口与存储采样分别计算窗内余量、前后各延伸 11 s 的最少余量。空值表示窗内没有采样。上限用独立复核记录的同一存储机 cgroup 限额。

```bash
python3 bandwidth_replication.py \
  results/bandwidth-ranges-2026-12-20 results/bandwidth-ranges-repeat-2026-12-20 \
  ../tent_gpu_relay_policy/results/depth-2026-12-18/storage-samples.csv.gz \
  /tmp/tent-replication.csv
```

### 一个长前缀与两个半长对照

[9.7 方案](../../policy/experiments.md#97-单个长前缀的独立-http-请求)固定使用新专用 Store。保留上一步 `BATCH_OUTPUT` 的绝对路径和计时结果。停止上一步的 A、两段和 master，在新的私有目录重新设置 `RELAY_ROOT`、`RELAY_KV_PLACEMENT`、`RELAY_OVERLAY` 及端口。保留构建和 TENT 参数。运行 `prepare` 后，在两机启动空 master 和远端 112 GiB 段，按前述方法以 four-direct 启动 A，记录 `seed/A.pid` 并等待健康检查通过。先不挂本地段，`warm` 核对全部副本后会自行挂入 32 GiB。三个速率窗口中每次调用都是独立连接的单个输入。脚本使用原始轨迹，在预热前验证每个完整及半长前缀的摘要。

```bash
cd "$RELAY_ROOT"
export LONG_OUTPUT="$RELAY_ROOT/result" TENT_REPLAY_BACKLOG_LIMIT=80
"$SGLANG_ENV/bin/python" bandwidth_long.py prepare "$LONG_OUTPUT" --previous "$BATCH_OUTPUT"
# 等待新建的专用 Store 和预热实例就绪。
bash bandwidth_long.sh warm
bash bandwidth_long.sh replay
python3 bandwidth_long.py analyze "$LONG_OUTPUT" | cmp - "$LONG_OUTPUT/summary.json"
python3 bandwidth_long_analysis.py "$LONG_OUTPUT" "$LONG_OUTPUT"
python3 plot_bandwidth_followup.py "$LONG_OUTPUT"
python3 plot_bandwidth_timeline.py "$LONG_OUTPUT"
```

`windows.csv` 的完成数按 60 s 左闭右开时间窗统计，远端字节按计划窗口归属，保留跨界积压。每窗去掉第一轮清单的结果只作敏感性检查。分组内带宽按实际 Store 调用的时间并集计算，整程另按 360 s 加最后排空计算。含部分命中或成员无法完整对应的轮次保留在主结果，只略过无法按顺序关联的 TP0 诊断。

另可在本目录执行单前缀分析。

```bash
python3 bandwidth_prefix_effects.py results/bandwidth-long-2026-12-20 \
  /tmp/tent-prefix-effects.csv --mirrors /tmp/tent-repeatability.csv \
  --contexts /tmp/tent-output-contexts.csv --isolated /tmp/tent-isolated.csv
```

脚本核对同位置输入、计划时刻和长度，按前缀输出六块的配对均值差、每次配对的差值中位数、改善块数和输出差异，再确认每块平均值与主报告一致。全部输入均保留。重复的前缀有固定的发送顺序，计数只描述效果覆盖范围。以下辅助检查不改变主结果。

- `--mirrors` 在同一轮内按窗口内时刻和输入配对，报告两个同类窗口的输出差异数、样本数和后一窗减前一窗的平均 TTFT。两窗之前的负载不同。
- `--isolated` 比较三种配置在同一位置均为独立单读的请求。按块给出五段时延、整段响应和输出差异。只用调度记录和时序来筛选，不按输出、是否加速或时延大小剔除。先在块内计算，再取六块等权平均。相对独立是执行后的观测，交集统计只作敏感性分析。
- `--contexts` 按精确输入汇总所有重复执行。完整和半长前缀分别统计，同一半长输入合并两种到达率。`outputs_all`、`outputs_isolated`、`outputs_direct` 是此输入在全部、相对独立、所有直连执行中的输出摘要种数，每行重复，不能相加。其余计数按配置和窗口类型给出。只有相对独立的执行恰有一种输出时才记 `different_from_isolated`，缺失留空。`absent_in_direct` 统计该行中输出从未在相同输入的直连执行中出现的次数。相对独立只检查 Store 成员、运行中请求及下一次预填充的时刻，无法还原逐个解码步骤的合批状态。

### 跨阶段比较

在本目录执行以下命令。只比较同一阶段、同一个重启块内的配置。9.3 没有接收端推理，脚本通过它核对前后阶段的来源，不生成 TTFT 行。独立的 9.3 复核没有参与选参，单独保留。

```bash
python3 bandwidth_comparisons.py \
  results/bandwidth-2026-12-19 results/bandwidth-open-2026-12-19 \
  results/bandwidth-share-2026-12-19 results/bandwidth-ranges-2026-12-20 \
  results/bandwidth-spacing-2026-12-20 results/bandwidth-batch-2026-12-20 \
  results/bandwidth-long-2026-12-20 > /tmp/tent-bandwidth-comparisons.csv
```

`ttft_change_pct` 为两组总体平均 TTFT 的比值变化，`ci_low_ms` 和 `ci_high_ms` 对应块内毫秒差。P95/P99 先汇总每组所有请求再相减。`active_change_pct` 先对每块的读期间有效速率求相对变化，再等权平均。速率以两 rank 返回的远端字节除以 Store 调用区间的并集，9.0 的调用还包含本地读取，其绝对值不能和其他阶段的全远端调用直接比较。只在六个重启块的两组都能确定分组读量和时间时报告分组带宽。固定发流时的墙钟速率和最大可持续请求率另作区分。

以下命令先将重算的比较结果和归档逐字节核对。分段脚本从归档表所在的目录定位各实验，只读取未筛选的 `prefill.csv` 行，先在每次重启内确认各段之和等于 TTFT，再逐块比较。9.5 和 9.6 的总体按两个不相交分组的请求量加权。在 9.0 没有同口径分段，保留空值。若两侧没有六个完整块，保留数量，不报告筛选均值。

```bash
cmp /tmp/tent-bandwidth-comparisons.csv results/bandwidth-comparisons-2026-12-20.csv
python3 bandwidth_times.py results/bandwidth-comparisons-2026-12-20.csv /tmp/tent-times.csv
```

表中先按请求统计。单位 ms，`queue` 为服务端排队，`before` 为发送到两个 rank 最早开始读减去排队，`store` 为两个 rank 累计调用耗时中的较大值，`gap` 为最早开始到最晚返回减去 `store`，`after` 为最晚返回到首 token。另列 `outside_store`，等于四个非 Store 项之和。每一项先取同一重启块内后一个配置减前一个配置，再用六块等权有放回重采样。区间端点不能相加。分段表示事件的时间差，不单独估算 GPU 的忙碌或空闲时间。长短请求或合读等变动会影响同一个分段的含义。

### SGLang 实际用了哪一条分流曲线

从计时窗口保存的每层远端范围总字节反推等长读数。对每一层分别代入 [C 的两条线](../../policy/bandwidth-profile-h100-4nic.json)，按完整的 576 KiB 读取整，正中间取较小者。按进程累加，再与空闲供体相应 GPU 的 NVLink Data TX 增量比较。F 使用自己的固定参数，D 和仅开共享计数的 DS 以零为参照。在本目录运行以下命令。

```bash
python3 bandwidth_allocation.py /tmp/tent-bandwidth-allocation.csv \
  results/bandwidth-2026-12-19 results/bandwidth-open-2026-12-19 \
  results/bandwidth-share-2026-12-19 results/bandwidth-spacing-2026-12-20 \
  results/bandwidth-batch-2026-12-20 results/bandwidth-long-2026-12-20
```

`distinct_splits` 为按两条线取整后中转条数不同的调用次数，`monotone_across_sizes` 表示所有这些差的方向一致。两个误差列都按 NVLink 计数减去计算字节得到。误差较小支持整窗实际份额与该条线相符。NVLink 是 GPU 范围的 KiB 计数，不能把它解释成逐次调用的策略日志。部分在途量可能产生同样的整数分配，混合粒度、同 rank 并发 Store 请求或其他 NVLink 流量需要重新验证。

### 不同时段的物理流量

```bash
python3 bandwidth_ports.py /tmp/tent-ports.csv \
  results/bandwidth-spacing-2026-12-20 results/bandwidth-batch-2026-12-20 \
  results/bandwidth-long-2026-12-20
```

四口 RX 和两张供体 GPU 的 NVLink TX 都是单调计数。依次查询各个设备需要时间。对每个 60 s 窗口，每个边界都取边界前已结束的最后一个采样与边界后开始的第一个采样。结束边界较低数减起始边界较高数得到下界，反过来得到上界。完全落在边界外的计数也只能用来限制边界值。这个范围表示采样时间不精确造成的不确定性。按同一提交方式合计上下界，再分别除以总时长，得到物理 GiB/s 的保守范围。如除以该类计划请求的实际远端字节，得到相对流量范围。跨窗口未排空的请求可能在相邻时段传输，物理端口计数还含协议开销和其他进程，不能解读为逐请求的路由概率或性能置信区间。

### 重启和顺序敏感性

两套回放各自复核完成后，可执行 `python3 bandwidth_sensitivity.py "$REPLAY_OUTPUT" "$REPLAY_OUTPUT/sensitivity.csv"`。各列取 test 减 base。先在每次服务重启内计算所有请求的均值与分位数，再计算块内差和跨块均值。表中分别列出 test 在 base 之前、之后的差值，及每次整块去掉一次时得到的均值范围，用于检查某一次重启或运行顺序的影响。去块范围不充当置信区间。

排队时间用本轮 SGLang 的 `meta_info["queue_time"]` 乘 1,000 得到毫秒数。该值来自 `observability/req_time_stats.py` 的 `queue_duration_s`。用平均 TTFT 减去平均排队时间得到 `outside_queue_ms`，其中仍包含调度、网络、推理和客户端等开销，不能把这一项当作纯传输时间。两 rank 的远端实际读量相加后除以全量请求数，单位 MiB。

### 输出哈希的附加分析

在首轮配对中看到输出差异后，增加了只读归档的探索性对照。命令为 `python3 bandwidth_outputs.py "$REPLAY_OUTPUT" "$REPLAY_OUTPUT/outputs.csv"`。每个重启块内比较 D、DS、C 的相同请求，同时按相同输入与到达位置比较相邻重启的同一配置。相邻重启共享数据，仅用于描述，不能增加独立样本数。对照请求为配对实验计时前的 108 个串行成对请求，或独立到达实验计时后的 12 个单请求。

配对实验中，若两个 rank 都在一批的请求时段内恰好读取 27 层且每层远端字节符合目标，则记作完整批。分别统计两边均完整、仅一边完整、两边均不完整时的输出差异。该条件可能随请求重叠和设备命中改变。另按同一轮中 `forward_entry_s` 完全相同的请求位置集合比较，两组都缺失时间戳时不算匹配。时间戳相同不能证明解码每一步的批组成相同。所有这些附加条件都不用来排除主 TTFT 对照中的请求。

## 历史离线表与排队基线

历史配置 `four-offline` 与 `four-queue` 共享离线表，后者根据在途量或完成时差调整片数。保留[负载生成器](e2e_workload.py)和[容量短测](results/e2e-capacity-2026-12-15/README.md)供复核。当前实验使用上文的带宽分流。

从仓库根目录指定两组共同使用的[冻结表](../../policy/queue-profile.json)。`engine_config.py` 要求 `initial_reads` 覆盖下标 0 至 128，旧的 49 项表会在启动前被拒绝。

```sh
export RELAY_QUEUE_PROFILE="$PWD/policy/queue-profile.json"
export RELAY_QUEUE_PROFILE_SHA256="$(sha256sum "$RELAY_QUEUE_PROFILE" | cut -d' ' -f1)"
```

仅在重新标定时运行以下离线命令（需要 NumPy、SciPy、Matplotlib）。输出目录中的 `queue-profile.json` 来自 `decisions.csv` 的 `relay` 列；`support=extrapolated` 标记超过 48 页的预测档，`supported_k` 和 `strict_k` 只作诊断。

```sh
policy_output=$(mktemp -d -t tent-policy.XXXXXXXX)
python3 benchmarks/tent_sglang_relay/offline_policy.py \
    benchmarks/tent_sglang_relay/results/adaptive-bandwidth-2026-12-15/sustained \
    "$policy_output"
echo "$policy_output/queue-profile.json"
```

## 旧版自适应中转

`four-adaptive` 对 B 的同一批远端 READ 比较全直连与部分中转的预计完成时间。四个 NIC 均可直连，只有已准入的中转才固定使用 `mlx5_4/5`。该组只用于已确认空闲的 donor。中转字节数由合法 READ 前缀的完成时间模型选择，不配置固定比例。校准、正反序复测和持续回放见[自适应中转结果](results/adaptive-2026-12-14/README.md)。

沿用长前缀预热快照，每组使用新的 B。在同一轮中对所有路径设置 `CHECK_PAGES=48`，确保计时外的显存校验跨过准入门槛。自适应组的固定比例参数必须为 `0`。

```sh
export CHECK_PAGES=48 RELAY_ROUTE_LOG=0
bash prefix_arm.sh singles adaptive four-adaptive 0 start
bash prefix_arm.sh pairs adaptive four-adaptive 0 resident
bash receiver.sh stop adaptive
```

直连组将两条 `prefix_arm.sh` 命令中的 `adaptive four-adaptive` 换成 `direct4 four-direct`，并用 `bash receiver.sh stop direct4` 停止。默认余量为 700 µs，复现初始校准时在启动 B 前设置 `RELAY_MARGIN_US=540` 并导出。模型中的中转有效服务率可用 `RELAY_BANDWIDTH_GIBS` 调整，默认值为 12。敏感性实验可在启动 B 前设置 `RELAY_BANDWIDTH_GIBS=16`，其余设置保持不变。每个阶段通过 `prefix_archive.py` 的 `--arms direct4 adaptive` 指定对照，加入固定组时使用 `--arms direct4 relay25 relay50 adaptive`。短请求四网卡回放也可执行 `bash four_nic.sh replay 12 four-adaptive 0 adaptive`，小批量未触发中转时计时窗口的 NVLink TX 可以为零。

三组持续回放见[提高中转比例的同快照对照](results/adaptive-bandwidth-2026-12-15/README.md)。按 `direct4`、`adaptive`、`adaptive16` 顺序运行，提前将已验证的 B 构建摘要导出为 `RELAY_EXPECTED_SHA256`。每组启动 B 前运行 `python3 adaptive_preflight.py "$name" before` 检查双段、副本、输入与构建；完成 `prefix_arm.sh singles` 后、启动计时前运行 `python3 adaptive_preflight.py "$name" timed` 检查实际加载的库、配置、48 页中转次数和单请求读量。仅在两步均通过后运行 600 秒回放。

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
3. 配置 `RELAY_ROOT`、`TENT_BUILD`、`TENT_LIBS`、`SGLANG_ENV`、`SGLANG_SOURCE`、`SGLANG_SITE`、`MODEL_PATH`、`JIT_CACHE`、`INFERENCE_IP`、`STORAGE_IP`、`MASTER_PORT`、`MASTER_ADMIN`、`PORT_A`、`PORT_B`。`MASTER_ADMIN` 是专用 master 的 HTTP 管理地址。`$RELAY_ROOT/overlay/mooncake` 使用匹配的 Python 包以及指向 `$TENT_BUILD/mooncake-integration` 的 `_store` 扩展。`perfquery` 可通过 `PERFQUERY` 指定；若其 `libibmad` 不在系统库路径中，再设置 `PERFQUERY_LD_LIBRARY_PATH`，驱动需提供扩展端口计数器。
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
