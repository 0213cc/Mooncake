# TENT 跨实例 GPU 中转的带宽分流策略

**当前部署读法**　从[第 2.6 节](#26-由传输曲线直接标定分流量)开始看版本 2，应用测量使用[第 2.7 节的冻结参数](#27-h100-四网卡上的冻结值)。第 2.1–2.5 节记录初始成本模型与通用执行机制。后续工作见[推理实验交接](README.md)。

[从硬件对照到 SGLang 的阶段结论](results.md) · [实验协议及各轮修订](experiments.md)

**目标是让远端 READ 的有效字节尽快到达目标 GPU。** 只有一个外部开关 `relay_enabled`。关闭时按普通四网卡直连调度。开启时，TENT 每次只解一个问题，即本次可分配的 $S$ 字节中，有多少字节 $x$ 应改走中转。$x=0$ 和 $x=S$ 都是合法的分配结果。没有独立的开启阈值、空闲检测器或实例授权协议。

本版假设借用的两张 GPU 空闲、使用者已经允许借用。算法不读模型、token、层号、KV 页数、命中率、首层结果或预计计算时间。TTFT 只作应用侧附加观测。策略已接入引擎。[H100 四口标定配置](bandwidth-profile-h100-4nic.json)只用本轮传输数据得到。[初始参数](bandwidth-profile.json)保留用于对照。[双机协议](experiments.md)将执行深度和分流比例分开验证，见[实测记录](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/README.md)。

## 1. 数据路径与优化目标

以接收机 `32424` 的物理 GPU 编号为准。两个读进程均按 `CUDA_VISIBLE_DEVICES=2,3,0,1` 看到设备。数据源为 `30949` 的已注册 DRAM。

| 读进程 | 直连可选网卡 | 中转首跳固定落点 | 第二跳 | TENT 逻辑编号 |
|---|---|---|---|---|
| B0 | `mlx5_4/5/6/7` → GPU2 | `mlx5_4` → GPU0 | GPU0 → GPU2 | `via=2, destination=0` |
| B1 | `mlx5_4/5/6/7` → GPU3 | `mlx5_5` → GPU1 | GPU1 → GPU3 | `via=3, destination=1` |

GPU0/1 邻近 4/5，GPU2/3 邻近 6/7。旧拓扑记录为 PXB，四张 GPU 彼此有 NVLink。直连用 4/5 时，DMA 最终也要写 GPU2/3。改走中转后，同一网络字节先写另一组 GPU，再从 NVLink 进入目的 GPU。若原瓶颈是目的 GPU 的 PCIe 入口、跨交换结构的 DMA 或调度造成的远端口闲置，中转可能释放更多并行服务能力。若源 DRAM、共用网卡、最终显存写入或软件提交已经饱和，增加第二跳可能无益。旧数据不能区分这些机制各自的贡献。

对路径 $p$ 记有效速率 $y_p$，对资源 $j$ 记可用容量 $C_j$、每个有效字节的资源用量 $A_{jp}$。理想稳态问题为

$$
\max_{y\ge0}\;\sum_p y_p,\qquad \sum_p A_{jp}y_p\le C_j.
$$

- 同一端口无论直达还是中转，都消耗一次网络接收。向中转 GPU 落地的流量还要支付该 GPU 的写入和读出，以及 NVLink 传输。
- 同一目标 GPU 的最终有效写入量为直达字节加第二跳字节。聚合吞吐只记成功到达的原始有效载荷，不把两跳相加。
- 端口流量相等并不保证最优。共享瓶颈已满时，允许其他线路有余量。相同有效吞吐下优先少搬一次数据。

本版用两级近似求解。TENT 对一组 READ 决定直达与中转的总量，RDMA 调度器对剩余直达切片选择具体网卡。两级共享网卡待发量和在途量。两个进程无需对齐批次或交换模型状态。这个近似没有求解全局多商品流，也不保证每个端口都能跑到线速。

## 2. 从流水线得到分流比例

### 2.1 决策单位和服务成本

同一次用户提交中，先按 TENT 原规则合并连续请求，再按同一条中转规则分组。每个物理 READ 只计一次。只考虑首次选择 RDMA、跨机、远端 CPU 内存读到本机 CUDA、目标 GPU 匹配的普通 READ。不改变显式传输提示、写入、本机读、需提交后取消的请求、内部 staging 子任务和故障恢复路径。配置生成器不设最小读大小。

下式统一用 MiB 与 µs，$1\,\mathrm{MiB}=2^{20}$ B。实现以整数 B 记账，使用浮点数预测耗时。

| 参数 | 含义 | 首版值 |
|---|---|---:|
| $d$ | 每 MiB 全直连的边际服务时间 | 42.241997 |
| $c$ | 每 MiB 改走中转后，对直连侧仍留下的等效服务成本 | 17.121089 |
| $r$ | 每 MiB 两跳流水线的稳态边际服务时间 | 39.696539 |
| $h$ | 空流水线的额外启动和排空成本，µs | 208.92525 |
| $f$ | 所有路径均受限的公共资源每 MiB 最短服务时间 | 0，未独立测得 |

$d>c\ge0$，$r>0$。从直连挪走 1 MiB，预计只释放 $d-c$ µs。$c$ 吸收共享网卡、源端等残余耦合，不直接等同某个 PCIe 链路的带宽，也不能当成中转字节比例。若实测 $c\ge d$，说明该拓扑下这组模型的卸载假设失效，须报告并改用直连对照。

对 $k$ 个等长流水块，若一块的首跳和第二跳耗时分别为 $a,b$，理想两级流水线耗时为

$$
h_0+a+b+(k-1)\max(a,b).
$$

因此长流的边际速率取决于慢的一跳，首块填充、尾块排空和代理调度会留下固定成本。实际还有代理线程、暂存槽、flush 和不等长块的影响。本版将它们近似为 $h+rx$，不把两跳峰值带宽相加。流水线已有在途中转时先设 $h'=0$，否则 $h'=h$。这是对连续流的近似，须用突发和间歇流验证。

### 2.2 在线队列和竞争

令 $L_D,L_R$ 为当前目标 GPU 的直连在途量和中转 GPU 已准入、尚未退还的中转量。$L_N$ 为固定首跳 NIC 上已由 RDMA 计费的在途量与代理尚未提交的首跳字节之和，含同一 NIC 上的直连。设 $n=2^{20}\cdot10^6/B_N$，$B_N$ 用本进程 RDMA 发送计量器的忙时有效速率估计，单位 B/s，初始为链路速率种子。它与底层选网卡用的完成延迟 EWMA 有不同含义。

$$
Q_D=dL_D,\qquad Q_R=rL_R,\qquad Q_N=nL_N.
$$

同一中转字节可能同时出现在 $L_R$ 和 $L_N$。两个约束取最大，避免把同一段工作串行算两遍。公共约束 $fS$ 只表示当前组已知的容量下界，默认禁用。外部进程、远端 DRAM 和 GPU 硬件队列并不都可观测，所有在途量都是服务需求近似。

### 2.3 闭式解与可执行解

令 $\beta$ 为近期直达与中转完成差的模型残差，正值表示直达比预期慢。取 $\beta_D=\max(\beta,0)$、$\beta_R=\max(-\beta,0)$。对 $x>0$，

$$
\begin{aligned}
D(x)&=Q_D+dS-(d-c)x+\beta_D,\\
R(x)&=h'+\beta_R+\max(Q_R+rx,\;Q_N+nx),\\
T(x)&=\max\{D(x),R(x),fS\}.
\end{aligned}
$$

单独计算 $T(0)=\max(Q_D+dS+\beta_D,fS)$。本组全直连时不必等待旧的中转工作。$D(x)$ 是含共享服务量的约束，$x=S$ 时仍保留 $cS$。比较的是相同字节量的传输完成时间，未计入与分配无关的共同固定成本。

令 $H=Q_D+dS+\beta-h'$。下降的直连约束先碰到哪条上升约束，哪条就限制分配。公共容量已满时选平台的左端。

$$
x_0=\operatorname{clip}_{[0,S]}
\min\left\{\frac{H-Q_R}{d-c+r},
\frac{H-Q_N}{d-c+n},
\frac{Q_D+dS+\beta_D-fS}{d-c}\right\}.
$$

关闭入口估计时去掉第二项。最终比例为 $\rho=x_{\rm chosen}/S$。若两路排空、无反馈、NIC 约束和公共约束均不紧，

$$
\rho_0=\operatorname{clip}_{[0,1]}
\frac{d-h/S}{d-c+r}.
$$

这解释了小传输难以摊薄额外成本、大传输比例逐步上升的现象。直连积压使比例增大，中转或入口积压使比例减小。$S$ 相同也可能选出不同结果。无须维护按模型或页数划分的开启表。

### 2.4 比例离散化、准入和暂存块复用

**主实验不设每个 rank 的中转在途字节或逻辑槽位配额。** 无论是固定比例还是动态求解，都允许从全直连到全中转。$L_D,L_R,L_N$ 仍计入动态模型，固定比例忽略模型建议。提交者控制未完成的批数 $W$，引擎启动时配置每线程执行深度 $p$。两者与分流比例独立，主实验先测 $p$ 再固定它测比例。

[旧自适应配置](../benchmarks/tent_sglang_relay/engine_config.py)和[离线表](../benchmarks/tent_sglang_relay/offline_policy.py)给每个 donor 设了 18 MiB、32 槽。当时每条物理读为 576 KiB，$32\times576\,\mathrm{KiB}=18\,\mathrm{MiB}$。[12 月 15 日的实验](../benchmarks/tent_sglang_relay/results/adaptive-bandwidth-2026-12-15/README.md)固定这两项，改变的是中转服务率参数。48 条读观察到的 22、26 条中转都小于 32，没有证据表明 32 对应链路饱和或吞吐峰值。旧表从 58 片起的比例下降由上限造成。保留旧配置只用于复现和消融。两个 rank 在[原策略配置](../benchmarks/tent_sglang_relay/results/adaptive-bandwidth-2026-12-15/sustained/adaptive/config.json)与[提高服务率后的配置](../benchmarks/tent_sglang_relay/results/adaptive-bandwidth-2026-12-15/sustained/adaptive16/config.json)中均可核对这两个数值。

- **逻辑配额可选。** 一个进程中按中转 GPU 共享计数。已准入但未排空的中转前缀按实际字节记账，长度不超过 4 MiB 记一个逻辑槽，更长记两个。仅在显式提供上限时检查相应余量。槽位描述每条读独占暂存时的需求，不能据此推算已分配显存。
- **每个线程异步推进多条中转读。** 每 rank 一个引擎，固定 8 个代理线程，每个线程从自己的队列按序取任务，最多同时推进 $p$ 条中转 READ。每轮依次检查各条读的首跳、必要的可见性同步、第二跳和可选的直连后缀。完成一条就可以补下一条，无须等同一轮的慢读。普通 staging 仍逐条执行。默认 $p=1$ 保留原执行深度。
- **执行窗口与排队分开。** 每批有 $k$ 条独立等长读中转时，每 rank 活跃读数上限为 $\min(8p,Wk)$。例如 $p=4,W=4,k=48$ 最多执行 32 条，同时可有 192 条已准入。实际活跃数还受供给、分片和轮询影响。一个长 READ 即使拆成多个块也只占一个执行位置。$8p$ 不能视作网卡或 NVLink 同时在做的 DMA 数量。
- **按执行需要预约暂存块。** 每个暂存位置首次使用时注册一个池，默认 64 个 4 MiB 块。带宽模式中，同一线程同一位置有 $u$ 条未结束的中转读，含 $v$ 条中转前缀超过 4 MiB 的长读，预约 $\min(u,p)+\min(v,p)$ 块。出队时从中独占一块，长读独占两块做流水。所有相关子操作结束才能复用。新读排队超过执行窗口不再按条消耗同类块。单个位置只服务这组中转时，纯小读最多需要 $8p$ 块，任意长短混合最多 $16p$ 块。与其他 staging 共享池时还需预留其用量。
- 等长小 READ 对交点两侧的可行整数片数按 $T$ 比较，包含 0，同值取少转。混合长度依次尝试较大的可行 READ 和边界候选，属于启发式组合，不能声称全局最优。单个大 READ 也能分流，超过一个 staging 块时最多把一个物理 READ 拆成对齐的中转前缀和直连后缀，默认分界间隔 64 KiB，尾部可以不对齐。两个区间无重叠、无遗漏。
- 最终按原 owner 索引执行。直连后缀沿原 NIC 掩码提交，中转前缀首跳固定一张网卡。原请求只有一个完成状态。两部分均完成才成功，失败时先排空仍可能写目标地址的子操作。
- 计划只读快照。实际提交前检查 GPU、可达性、注册缓冲区、暂存块和显式配额。准入失败的整条 READ 走原路径。已提交的失败沿用 TENT 失败处理。并发规划可能同看一份空闲量，显式配额由锁保护。固定比例扫描需要核验每个 rank 的计划、准入和完成字节，路由失败或回退都须单列。默认关闭通用 admission queue，启用后在入队前规划、派发时复核，等待期间建议可能变旧。

### 2.5 反馈和共享网卡

只对规划时已排空、确实走了两条路、未受配额截断、全部物理 owner 成功、未发生已知回退的组训练。整条 READ 的两路完成时刻由父批次轮询取得。单个大 READ 分拆时用代理看到的两路子任务完成时间，混合批中的局部拆分不参与反馈。轮询时间会混入调度误差，须单独验证。

令 $z=t_{D,\rm last}-t_{R,\rm last}$，$\hat z$ 为按实际选中 $x$、去掉 $\beta_D,\beta_R$ 后的模型差值。更新

$$
\beta\leftarrow(1-\alpha)\beta+
\alpha\,\operatorname{clip}_{[-M,M]}(z-\hat z).
$$

正残差使后续分给中转的字节增多。初始 $\alpha=0.25$、$M=128$ µs、有效期 10 ms。过期回到零，旧时间戳丢弃。只更新误差，不累加上一次选出的比例。在持续有积压时主要依靠 $Q_D,Q_R,Q_N$，很少获得干净反馈，不能假设 EWMA 在持续自校准。

入口 NIC 一旦准入就增加代理待发字节，每个首跳块交给 RDMA 时扣除，未发部分随任务清理退还。直连选卡时将待发量纳入原有负载打分，不把 `mlx5_4/5` 从直连池删除。代理交接与 RDMA 实际计费有短暂的非原子窗口，计数用于调度估计，不能用作硬配额。

默认只看本进程。若两个 B 进程都指定 `transports/rdma/relay_rail_path`，它们按同一拓扑顺序共享各 NIC 的在途和待发计数，保留本地速率学习。共享文件位于本机，每次运行新建私有目录，路径相同，文件仅属主可读写。校验失败的进程不启用带宽中转，日志必须检查。进程异常退出会留下计数，重启整个组并换新路径。不要让 A、远端 holder 或不同实验臂复用该文件。

### 2.6 由传输曲线直接标定分流量

首版 M 要从端到端观测中分别识别 $d,c,r,h$，而相同的交点可以由多组系数产生。单独测出的两跳峰值也无法解释 P1b 中 25% 与 50% 的深度敏感性为何相反。为此增加候选 C，保留 M 及原参数作为对照。

将 §2.3 排空时的连续解改写成 $x=[aS-b]_+$，其中 $a=d/(d-c+r)$，$b=h/(d-c+r)$。只标定决定分配量的两个组合量，$a$ 表示大批量时的渐近份额，$b$ 为折算成字节的额外成本。选择 $0\le a\le1$，$b\ge0$。这是归一化后的分流模型，拟合的 $a,b$ 不能反推任一物理链路的裸带宽或启动时间。

在单批排空和有持续需求时，分别以实际有效吞吐标定两条直线。一次提交决策只看本组总字节数 $S>0$ 与本地已记录的两路未完成字节量。令

$$
u=\min\{1,(L_D+L_R)/S\},\qquad
x=(1-u)[a_0S-b_0]_++u[a_1S-b_1]_+.
$$

- $u=0$ 表示两路都没有遗留字节。已有一批等量字节或更多时取 $u=1$。部分完成时连续插值。这里的归一化是待验证的近似，无法从字节数精确恢复同时在场的提交数。$W$ 只用于产生测量负载。
- 同一条中转前缀只出现在 $L_R$ 中，拆分后的直达后缀计入 $L_D$。入口会再记录同一批工作，因此不把它加到 $u$ 上。保留跨 rank 共享端口计数和首跳待发预告，直连选卡继续读这些计数。C 不用首跳的瞬时速率作硬上限，也不把两路完成时差反馈到下一批。
- 沿用同一个分配器，按与 $x$ 的字节距离评分，同距优先较少中转。小读不可切分，大读仍可使用对齐前缀。开启后也可分配零字节，配置中没有页数门槛和固定配额。C 的 `direct_us`、`best_us` 不是预测输出，日志中为零。原模型和生成器的 `--fixed-fraction` 选项使用版本 1。SGLang 的[固定 37.5% 对照 F](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/fixed.json)使用版本 2，两条线的斜率均为 0.375，偏置均为零。
- 版本 2 只接受 `version`、`split_alignment`、`isolated`、`pipelined`。后两项各含 `share` 和 `offset_bytes`。两条线重合时为仅看大小的模型，进一步令偏置为零就得到单一固定比例。三种候选以相同的执行器和测量口径比较。

[标定脚本](../benchmarks/tent_gpu_relay_policy/bandwidth_calibrate.py)以固定比例吞吐作为目标，不读取推理结果。具体选择和复核规则见[实验协议](experiments.md#p2b-独立复测标定和模型评价)。这套近似面向空闲供体的同机拓扑，未包含前台干扰、外部 NIC 竞争和异质粒度的在线成本辨识。

### 2.7 H100 四网卡上的冻结值

[实测 1,260 个窗口](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/README.md#p2a-整数分流曲线)后，按预先约定选中两条线。令 $S$ 和 $x$ 单位均为 MiB。

$$
x=(1-u)\max(0,0.5S-1.75)+u\,(23/64)S.
$$

当两路仍有部分工作在途时，$u$ 随观测到的未完成字节连续变化。当两路都已排空时，9、18、27 MiB 的分配量等于 2.75、7.25、11.75 MiB。按 576 KiB 等长读取整为 5、13、21 条。已有至少一批等量在途字节时，同样三组分配 6、11、17 条。验证和应用共用[同一份参数](bandwidth-profile-h100-4nic.json)，没有硬编码上述例子。跨平台、不同粒度和带计算负载的供体需要分别验证。

为什么负载变高时，有时加大中转，有时减小中转？两条线非零部分的交点为 $S=1.75/(0.5-23/64)\approx12.44$ MiB。小于该值时，增加在途量会提高连续解的中转份额，较多在途工作能分摊单批启动开销。大于该值时，增加在途量会降低中转份额，向两路持续并行时能共同维持的速率配比靠近。受到整条读约束，连续解变化不一定改变实转量。交点只说明调整的方向，对应的两条曲线都在使用中转，不能拿来决定何时启用中转。

两种深度在 650 个独立复测窗口中，相对各自训练期固定峰位的六格汇总吞吐比相差小于 1%，按[选择规则](experiments.md#p2b-独立复测标定和模型评价)冻结为每线程 1 条，每个 rank 8 个线程。后续留出、切换和应用对照都使用这个深度，不再按负载选择深度。该值适用于本次台架和负载集合，异步窗口仍可配置。

### 2.8 校准数据支持哪些结论

在空闲供体、两个独立 rank 和同一组四口下，分别看路径、比例、执行深度三个对照。

- **路径。** [固定网卡与最终 GPU](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/README.md#路径拆分与硬件证据)，保留就近直连流，把另两口从跨拓扑直写改成就近 DMA 加 NVLink。四批在途时，连续大读的有效吞吐提高 74.46%，576 KiB 离散读提高 36.21%。每个字节只按到达最终 GPU 计一次，不能相加 RDMA 与第二跳带宽来宣称收益。
- **比例。** [六格独立复测](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/validation.csv)相对原生直连 +36.44%，对训练选定的固定 37.5% 为 +1.00% [−0.08%, 4.11%]。[16 格留出](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/generalization.csv)分别为 +30.40% 和 +0.23% [−0.11%, 1.08%]。[同相和错开切换](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/switch_effects.csv)对直连均超过 +40%，对固定比例分别为 +1.10% 和 +0.52%。在本台架上，大部分收益可以通过使用正确的中转通路和接近峰值的固定份额取得。
- **执行深度。** [256 KiB 读复核](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/read_depth.csv)中，每线程 16 路使全中转时的每 rank 平均活跃数从 7.80 增到 85.22，双 rank 读完成率却下降 8.19%。提高执行深度可以消除数量上限，但也会延长单条读的执行驻留时间。新拓扑应独立复测，不能直接把并发上限当作饱和点。

**粒度限制。** 同为 18 MiB 四批在途，72 条 256 KiB 的 C 比直连低 17.51%。[单条读开销修正](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/README.md#修正效果与外推边界)在未参与拟合的 384、768 KiB 四格合计比 C 高 3.34%，其中 768 KiB 四批退化 2.25%。此项仅用同长度读的启动配置验证，未替换 576 KiB 主配置，不能直接用于混合长度。后续跨形态建模要区分总字节、逻辑读条数、分块次数和在途供给，分别与直连和固定比例作比较。

### 2.9 传输与客户端结果的关系

[固定双请求回放](../benchmarks/tent_sglang_relay/results/bandwidth-2026-12-19/README.md)中，C 的平均 TTFT 低 2.64 ms，每 rank 每层 48 条目标远端读时低 7.08 ms。[独立请求与短时高峰](../benchmarks/tent_sglang_relay/results/bandwidth-open-2026-12-19/README.md)中，C 的逐层读取期间有效带宽高 7.93%，平均 TTFT 却高 268.57 ms，排队增加 266.18 ms。二者有独立的计划和放置。无论是哪一种，TENT 都没有接收模型、层号、请求率和排队信息。有效带宽、固定供给下的墙钟吞吐、客户端时延分别计算。

[相同脉冲下的动态与固定份额](../benchmarks/tent_sglang_relay/results/bandwidth-share-2026-12-19/README.md)重新启动两组各六次。相对固定 37.5%，动态组实际中转占比提高约 6.70 个百分点，读取期间有效速率的配对差为 −0.54% [−1.91%, +0.62%]。平均 TTFT 低 114.82 ms，其中排队低 111.52 ms。不能从排队差反推带宽优势，也不能把不同时段的重启拼成新的直连对照。

[固定页且无接收端推理的 Store 对照](../benchmarks/tent_sglang_relay/results/bandwidth-ranges-2026-12-20/README.md)在两个 rank 都读完后才发下一批。C 相对原生直连的单请求加权会话耗时 −14.92%，混合读窗口吞吐 +22.30%。108 页合并读缩短 16.21 ms，42 页单读缩短 3.43 ms。仅省掉代理线程在第二跳提交前的默认流同步，主对照为 −0.072 [−1.210, +0.970] ms，没有通过 1% 回退界限。当前执行器保留原同步语义。

[固定平均速率的独立连接](../benchmarks/tent_sglang_relay/results/bandwidth-spacing-2026-12-20/README.md)中，C 和 D 每次均完成全部 1,920 个请求，整窗有效速率同为 11.75 GiB/s。C 读取期间的速率高 6.30%，每轮 Store 至少一侧在读的时间少 5.19 秒，平均 TTFT 反而高 2.01 ms。两条请求同时发出时，仅有约 1% 至 2% 真正共同读取。合读和到达时间不能相互替代。

[同一到达时刻的两种提交方式](../benchmarks/tent_sglang_relay/results/bandwidth-batch-2026-12-20/README.md)中，批量接口每次同时给两个输入。三组实际合读率均为 100%，C 相对 D 读期间有效速率高 12.81%，平均 TTFT 低 8.48 ms。两个独立请求的合读率均低于 2%，读期间有效速率提高 6.17%，TTFT 却高 3.17 ms。选择 D、F、C 只用传输信息。SGLang 是否共同读取及能否更早返回首 token 只用来解释效果。

[最后一轮单个长前缀](../benchmarks/tent_sglang_relay/results/bandwidth-long-2026-12-20/README.md)固定每个 HTTP 请求只发一个输入。每秒 4 个、每次 90 或 108 页，C 相比 D 的读期间速率提高 12.66%，TTFT 从 105.80 降至 98.50 ms。F 的速率反而比 C 略高，TTFT 为 97.71 ms。保持每秒远端字节相同，改成每秒 8 个、每次 45 或 54 页，C 仍能提高读期间速率 7.17%，但 TTFT 增加 2.32 ms。比较等长的 60 s 窗口可以观察到相近的物理字节总量，却不能由此预测单次读的节省。这里仍以最终交付的有效吞吐为策略目标，未增加按页数、请求率或模型触发的条件。

### 2.10 逐层同步读能检验哪部分策略

在[本次 SGLang 测量](../benchmarks/tent_sglang_relay/README.md#sglang-实际用了哪一条分流曲线)里，一个 rank 用一个加载线程调用原生分层读。[RealClient](../mooncake-store/src/real_client.cpp#L7171)把本次内存范围合并交给 [BatchTransferReadRanges](../mooncake-store/src/client_service.cpp#L4794)。开启原生接口后，[CompleteScatterRanges](../mooncake-store/src/client_service.cpp#L244)提交整组并调用 `waitUntilTerminal()`。逐层日志也可核对同一进程的调用没有重叠。两个 rank 同时在读不等于同一个 rank 有两批在途。两个 rank 共享端口计数，但[分流模型的输入](../mooncake-transfer-engine/tent/include/tent/runtime/adaptive_relay.h#L147)是本进程的目的端直达字节和供体在途字节。

假设本层开始时上层对应的传输均已排空，按远端范围分别取整。在当前 576 KiB 粒度下，42、48、60 条对应中转 18、21、27 条。一次读 90 和 108 条时分别为 42 和 51 条。两批若分开，42 + 48 条对应 39 条中转，60 + 48 条对应 48 条中转。若合为一次提交，两种情况各增加 3 条。这正是每次提交只扣一次 1.75 MiB 偏置的结果。只要加载者改变提交粒度，TENT 即使完全不知道上层的请求分组，也会得到不同的中转份额。

用[离线复核脚本](../benchmarks/tent_sglang_relay/bandwidth_allocation.py)按每 rank 整窗计算 $u=0$ 和 $u=1$ 两个假设下的预测量，与供体 GPU 的 TX 计数比较。这个办法能检验分流量的量级，不能确定每次 $u$ 的精确值。尤其在取整后分配不变、不同档位误差可能相消时，不能凭总数断言每次提交都没有在途请求。在途项的有效性要靠[传输切换实验](../benchmarks/tent_gpu_relay_policy/results/depth-2026-12-18/README.md#在同一进程内持续切换负载)和持续供给下的独立对照评价。

[实算结果](../benchmarks/tent_sglang_relay/results/bandwidth-allocation-2026-12-20.csv)覆盖六项带推理的实验。C 各组共 6,529,680 个 rank 分层调用，其中 6,523,308 个在两种假设下的整数分配不同。36 次重启的 72 组逐 rank 计数中，无积压曲线与供体 TX 最大绝对差 4 KiB。9.7 的实测比例为 44.853%，无积压、持续供给的预测分别为 44.853% 和 35.557%。因此本次服务侧验证主要支持无积压时按提交量选份额。即便长前缀下平均 TTFT 缩短，也不能把收益归给在线在途量插值。

## 3. 初值与证据边界

[12 月 14 日](../benchmarks/tent_sglang_relay/results/adaptive-2026-12-14/README.md)和[12 月 15 日](../benchmarks/tent_sglang_relay/results/adaptive-bandwidth-2026-12-15/README.md)的四网卡持续回放都让 A 空闲。用各 `sustained/<arm>/monitor-000.jsonl.gz` 首末样本的 `PortRcvData` 差值计算 4/5 占四口接收量的份额。实际中转份额按 donor NVLink TX 增量除以远端读取量。

| 日期和旧实验臂 | 4/5 端口接收份额 | 实际中转份额 |
|---|---:|---:|
| 12-14 直连 → adaptive | 16.94% → 34.79% | 0 → 22.60% |
| 12-15 直连 → adaptive → adaptive16 | 16.96% → 34.71% → 50.63% | 0 → 22.50% → 43.07% |

端口份额反映流量重分布，不能当作线速利用率。12 月 15 日同批匹配的 1,008 个 18 MiB 样本和 1,060 个 27 MiB 样本中，将两 rank 的远端有效字节除以累计 Store 读耗时，分别得到 7.407 → 7.961 GiB/s 和 8.398 → 9.082 → 9.369 GiB/s。这个分母含本地读和软件开销，还累加了两个进程的时间，不能当作系统墙钟带宽。旧数据是混合放置、按顺序执行的 SGLang 回放，没有测到纯传输饱和曲线。

[旧拟合代码](../benchmarks/tent_sglang_relay/offline_policy.py)用前 6 分钟的匹配数据，以直连服务时间拟合固定项、远端和本地字节的边际成本，再由三个实测分配点估计卸载和流水线项。只取其传输部分，$d,c,r$ 分别为 `direct_us, shared_us, first_us` 除以 0.5625 MiB，$h$ 取 `startup_us + second_us`。当时第二跳斜率是人为设定，只有合并截距可用。$f$、反馈参数、对齐粒度和忙时启动成本均待新的 TENT 实测约束。

| 每进程每次提交 | 连续目标 | 等长 576 KiB READ 的可执行预测 | 旧数据实测过的中转片数 |
|---|---:|---:|---|
| 4.5 MiB | 0 | 0/8 | 非拟合点 |
| 9 MiB | 2.64 MiB | 5/16 | 0，非零预测待证 |
| 18 MiB | 8.51 MiB | 15/32 | 0、16 |
| 27 MiB | 14.37 MiB | 25/48 | 0、22、26 |
| 36 MiB | 20.24 MiB | 36/64 | 外推 |
| 54 MiB | 31.97 MiB | 57/96 | 外推 |

旧数据来自每线程一次推进一条读的执行器。表中均为沿用这组参数、冷启动、无其他瓶颈和无策略配额的计算示例。调整 $p$ 会改变排队、两跳重叠及有效服务率，旧参数不能据此推断新执行器的带宽或最佳比例。[双机方案](experiments.md)先测全中转的带宽平台，再在冻结深度上扫描固定比例。当前只标定分流函数，单独拟合 $h,r,c$ 等参数仍是可选的扩展。比如 27 MiB 的单条 READ 会按 64 KiB 对齐拆分，结果不必等于 25 个整片。[旧离线表](queue-profile.json)仅用于基线复核，没有参与新策略求解。

## 4. 配置、观测与代码入口

[生成器](../benchmarks/tent_gpu_relay_policy/bandwidth_config.py)只输出 JSON，不启动任务。以下示例用占位主机名，执行真实实验时替换为接收机地址。共享路径的父目录应在运行前创建。要采用本轮标定的 C，在两个 rank 的生成命令中都传入 `--profile policy/bandwidth-profile-h100-4nic.json --relay-enabled`，使用相同的执行深度与共享计数路径。版本 1 保持为默认参数文件，便于复现初始模型。

```sh
cfg=benchmarks/tent_gpu_relay_policy/bandwidth_config.py
python3 "$cfg" READER_HOST 0
# 本轮 C，每次双 rank 启动新建一份共享计数文件。
rail_dir=$(mktemp -d /dev/shm/tent-rails.XXXXXXXX) || exit 1
for rank in 0 1; do
    python3 "$cfg" READER_HOST "$rank" --relay-enabled \
        --profile policy/bandwidth-profile-h100-4nic.json \
        --relay-depth 1 --staging-chunks 128 \
        --rail-path "$rail_dir/rails" > "calibrated-$rank.json"
done
# P1a 的一个诊断点。正式吞吐窗口去掉 --relay-metrics。
for rank in 0 1; do
    python3 "$cfg" READER_HOST "$rank" --relay-enabled --fixed-fraction 1 \
        --no-feedback --relay-depth 4 --staging-chunks 128 --relay-metrics \
        --rail-path /dev/shm/RUN_ID/rails > "rank-$rank.json"
done
```

- 开关为 `policy[].gpu_read_relay.relay_enabled`，由配置加载。带宽模式要求显式为 `true`、合法的 `destination/via/ingress_nic` 和 `adaptive.bandwidth`。关闭时保留四卡直连。旧的无开关手动中转、旧参数和 `queue_profile` 仍可单独使用。新分支不和地址散列 `remote_read_percent` 混用。
- `--relay-depth` 对应 `staging.relay_depth`，是每个代理线程可同时推进的中转 READ 数，默认 1。`--staging-chunks` 对应 `staging.chunk_count`，是每个位置的 4 MiB 块数，默认 64。两项均为启动时的正整数，块数小于 $8p$ 拒绝启动。混合长读按 $16p$ 预留，主测 $p=1,2,4,8$ 各臂统一 128 块。扩大深度时按相同最大需求为对照各臂配置池大小。这里的 4 只是生成配置的示例。双深度曲线另用 1 和 16，后者的 128 个暂存块对应 128 条单块读，未假设能为 128 条长读都提供双缓冲。
- `--relay-metrics` 开启 `staging.relay_metrics`，默认关闭。以上三个设置对整个引擎生效。已有手工中转及旧自适应模式继续按任务独占暂存块，按执行窗口复用暂存块只用于带宽模式。
- 默认省略 `adaptive.max_inflight_bytes` 和 `adaptive.max_inflight_slots`。只设其中一个时，另一个维度不限。显式值必须是正整数，0 无效。加 `--max-inflight-bytes 18874368 --max-inflight-slots 32` 可以在新执行器上复现旧预算。旧的非带宽自适应配置仍要求两个上限。
- `--fixed-fraction 0.5` 按字节目标就近分配，沿用同样的掩码、槽位、分割规则和代理路径。它不按模型纠正比例。`--no-feedback`、`--no-backlog`、`--no-ingress` 分别去掉残差、队列时间、入口约束与待发预告。实际 RDMA 在途统计仍由底层调度器维护。
- 用 `TransferEngine::getRelayStats()` 读每条带宽规则的组数、候选字节、计划字节、准入字节、成功和失败字节、不可用组、受限组和反馈样本数。没有启用规则时返回空列表。停发并排空后取差分。`completed_bytes` 只统计代理成功的中转前缀，不能替代应用最终完成字节。`getNicLoadStats()` 仍返回本进程已分配在途量。`GLOG_v=1` 的逐组日志仅供短诊断。
- `getRelayStats()` 同时返回 `proxy_workers`、`relay_depth`、`staging_chunks` 和 `relay_metrics`。开启诊断后，`queued_reads` 和 `active_reads` 是当前等待和执行读数，`peak_active_reads` 是含预热的历史峰值。`started_reads`、`queue_wait_ns`、`active_ns`、`first_hop_ns`、`second_hop_ns` 分别累计开始执行的读数、排队时间、执行时间与两跳分块时间。前后都排空的窗口可用执行时间增量除以窗口时长估计平均执行读数，详见[指标口径](experiments.md#8-指标统计与判断标准)。正式吞吐组关闭诊断计时。
- [配置与路由](../mooncake-transfer-engine/tent/src/runtime/transport_selector.cpp) → [物理请求分组](../mooncake-transfer-engine/tent/src/runtime/transfer_engine_impl.cpp) → [求解](../mooncake-transfer-engine/tent/src/runtime/bandwidth_relay.cpp) → [两跳代理](../mooncake-transfer-engine/tent/src/runtime/proxy_manager.cpp) → [网卡调度](../mooncake-transfer-engine/tent/src/transport/rdma/quota.cpp)。新增源文件通过 CMake glob 纳入，须重新配置构建目录、重建 TENT 和使用改动后接口的调用方。
