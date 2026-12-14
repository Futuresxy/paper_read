# Joule is FLOP: Optimizing Tensor-Core Kernels Beyond Latency Hiding at the GPU Power Wall 原文翻译

> 依据用户提供的 [arXiv:2611.32440v1](https://arxiv.org/abs/2611.32440v1)（2026-11-24）整理。当前 Codex/GPT 直接翻译与解读，PDF 在本地解析；未调用 GLM 或其他外部文本生成 API。实验数字为论文作者报告。

[全文翻译](translation_notes.md) · [技术总结](paper_notes.md) · [通俗讲解](ELI5_notes.md) · [图表说明](figs_notes.md)

# Joule is FLOP：GPU 功耗墙下超越延迟隐藏的 Tensor Core 内核优化

Taowen Liu、Zhiwen Mo、Hongxiang Fan、Aaron Zhao

Imperial College London（帝国理工学院）；前两位作者贡献相同。

联系邮箱：`{tony.liu20, zhiwen.mo25, hongxiang.fan, a.zhao}@imperial.ac.uk`

> 版本：[arXiv:2611.32440v1](https://arxiv.org/abs/2611.32440v1)，2026 年 11 月 24 日。以下为用户提供的 14 页预印本的中文翻译；公式与图表编号沿用原文，参考文献保留原文。tile 译作“计算块”，首次出现后也保留 tile；die 指芯粒。文中的“我们”指论文作者。

## 摘要

对于平均板卡功率接近 GPU 功率上限的 Tensor Core 内核，运行时间近似等于每次调用消耗的能量除以该功率上限。即使数据搬运的延迟已被计算隐藏，它仍会消耗能量；减少这类流量能够提高持续运行频率、缩短执行时间，即便执行周期数没有减少。

我们提出 Joule：一个在 Tensor Core 内核设计与调度中考虑这种能耗—频率耦合的框架。其成本模型利用硬件事件计数、物理数据路径的能量成本，以及各电压域中的非线性电压缩放，求解功率限制下的持续频率和运行时间。将该模型与跨存储层级、跨芯粒的数据搬运下界结合，可以得到功率感知的性能极限（power-aware speed of light，PSoL），并量化结构性差距与实现差距。

这一分析指导我们设计宽计算块内核：在 B200 上使用全部张量存储器（Tensor Memory，TMEM）容量，借助细粒度异步轮转，将累加器读出与 Tensor Core 计算重叠。它也指导功率感知的空间和时间调度，在读取共享、局部性、负载均衡之间权衡。

给定实测事件计数，模型在 B200 上的平均能耗预测误差为 0.69%。在 60 种稠密层矩阵形状上，相比逐形状穷举选出的 cuBLAS 算法，我们的 GEMM 在 B200、H100 NVL、RTX PRO 6000 上分别取得 4.94%、6.64%、2.12% 的几何平均加速。对于八块 B200 上的融合 Mega-MoE，相比采用芯粒本地专家权重的上游 DeepGEMM 基线，所得优化将性能提高 2.60%–5.17%。我们将在论文发表时开源 Joule。

**关键词：**GPU 内核，功耗墙，Tensor Core，功率感知内核优化，DVFS。

## 1 引言

Tensor Core 内核主导了大语言模型训练和预填充阶段的计算 [24, 32, 61]。内核优化通过让存储访问与计算重叠，保持 Tensor Core 忙碌；在大规模 GEMM 中，其利用率已达到约 95%。这些内核也经常触及 GPU 的板卡功率上限，即功耗墙 [69, 70, 96]。动态电压频率调整（DVFS）随后降低时钟，使功率保持在上限 $P_{\mathrm{cap}}$ 内 [36]。既然 GPU 的功率上限已处于最大设置，进一步提速就需要更高效地使用这一功率预算。

达到功耗墙时，运行时间满足近似关系 $t\approx E/P_{\mathrm{cap}}$，其中 $E$ 是内核消耗的能量。即使计算已经完全隐藏访存延迟，数据搬运仍会耗能：在 B200 上，PyTorch 默认 cuBLAS 内核中，延迟已被隐藏的数据搬运占总能耗的 17.9%（图 2）。减少这类流量会降低能耗、提高持续运行频率 [50]。因此，在固定功率上限下，吞吐量与能效相关（图 1b），与 SM 周期数的相关性却很弱（图 1c）。对于 B200 上的 $8192^3$ MXFP8 [26] GEMM，我们的内核比 cuBLAS best [63] 多执行 0.6% 的周期（图 1c），却通过降低数据搬运能耗（图 2），使每次调用少消耗 5.6% 的能量，并快 5.19%（图 1b）。

![图 1：功率 Roofline、能效与周期数](images/joule-figure-01.png)

**图 1：**B200 上的 $8192^3$ MXFP8 GEMM。(a) 带有 PSoL* 前沿的 Power Roofline（第 3.2 节）；(b) 吞吐量与能效相关；(c) 仅用 SM 周期数无法反映这种相关性。

这一现象揭示了超越延迟隐藏的功耗墙感知优化空间。即使计算完全隐藏数据访问延迟，tile 大小和组播方式仍会影响数据搬运能耗。调度与实现还决定了冗余流量、同步和负载不均衡带来的能量损失与周期损失。在 $P_{\mathrm{cap}}$ 下，这些成本会影响持续时钟，因此周期数相近的配置也可能有不同的运行时间（图 1b）。在新一代硬件（例如 Blackwell GPU）上，现有内核无法充分利用片上资源。现有自动调优器 [4, 84, 87, 97] 只能搜索内核实现所暴露的配置；即使穷举，也受限于该实现能够表达的调度方式。

利用这一空间，必须预测机制变化如何影响能耗和频率。性能模型估计周期数 [43, 55]，GPU 功耗模型则估计给定时钟下的功率 [47, 56, 86]。然而，功耗墙感知内核的时钟，取决于其数据路径及路径上非线性、依赖电压的能量成本。开发者还需要一个性能上限，将内核结构造成的损失与可避免的调度开销区分开来。经典 I/O 下界 [39, 46, 76] 能量化最低流量，但要将它转化为功率受限下的速度，还必须计算每条物理路径的能量成本（第 2.2 节）。


内核还必须让节能调度在实现上可行。更宽的 tile 减少输入流量，却使累加器缓冲空间变少，可能暴露流水线停顿。跨 SM 共享读取可以节能，却会增加同步、限制 tile 对齐方式。芯粒速度不同，又使局部性与负载均衡更复杂：提前完成的 SM 仍会消耗空闲功率。选择调度时必须综合评估这些相互竞争的影响（第 2.2 节）。

我们提出 Joule，一个面向功耗墙的 Tensor Core 内核设计与调度框架。它通过以下四项贡献，将能耗分析与扩展后的设计空间联系起来。

- **能耗—频率成本模型。**模型描述硬件事件以及物理数据路径上每字节的能量成本，考虑不同电压域的非线性电压缩放，并求解 $P_{\mathrm{cap}}$ 所允许的频率与运行时间。校准结合微基准和真实内核测量。给定实测事件计数，B200 上平均能耗误差为 0.69%（第 3.1、5.2 节）。
- **功率感知的性能上限与诊断。**推导考虑双芯粒流量的多层次 GEMM I/O 下界，并与成本模型结合得到 PSoL，形成图 1a 中的 PSoL* 前沿。由此分离结构性损失与实现损失，指导内核重新设计（第 3.2、4.1.1 节）。
- **宽计算块异步内核。**在 Blackwell GPU 上，引入将全部 TMEM 分配给单个宽 tile 的结构。细粒度异步轮转在不使用双缓冲的情况下，让累加器读出与计算重叠，减少输入流量，同时在稠密 GEMM 和融合 Mega-MoE 中维持 Tensor Core 利用率（第 4.1.2、4.2 节）。
- **功率感知的时空调度。**tile 调度器通过整数规划，联合设置可变 tile 宽度、芯粒分配、共享读取和缓存驻留次序，在多层级的能耗与周期成本之间权衡（第 4.1.3、4.2 节）。

在来自五个 Qwen3 模型 [92] 的 60 种稠密层形状上，Joule 的 GEMM 优于对每个形状穷举搜索 cuBLAS 13.1 得到的最佳算法：在 B200、H100 NVL、RTX PRO 6000 上，几何平均加速分别为 4.94%、6.64%、2.12%（第 5.3 节）。在八块 B200 上，相比采用芯粒本地专家权重的上游 DeepGEMM，融合 Mega-MoE 提速 2.60%–5.17%（第 5.4 节）。这些收益说明，扩展设计空间可以超过在已有实现内部进行穷举调优的效果。

我们计划开源 Joule，帮助研究社区分析功耗墙瓶颈、开发能耗感知内核调度，并继续拓展这一设计空间。

![图 2：能耗构成](images/joule-figure-02.png)

**图 2：**1000 W 上限下，B200 上一次 $8192^3$ MXFP8 GEMM 的能耗分解。相比 PyTorch 默认实现，我们的内核使总能耗减少 5.5%，其中数据搬运占比由 17.9% 降至 12.6%。图中 SM Receive 表示 SM 接收数据，L2 Read 表示 L2 读取，Cross-Die 表示跨芯粒传输，DRAM Read 表示外存读取；不同颜色对应 SM、L2 与 HBM 电压域。

## 2 背景与动机

### 2.1 背景

#### 2.1.1 Tensor Core 内核执行、调度与自动调优

稠密 GEMM、MoE 分组 GEMM、注意力等 Tensor Core 内核，占据 LLM 训练和预填充的大部分执行时间与能耗，因此即使适度提速也很有价值。这些内核以 tile 为单位计算输出矩阵 [34, 85, 88]：输入从 HBM 经 L2 分级送入片上存储 [11]，MMA 指令将部分和累加到 warp 寄存器（H100 NVL），或专用 TMEM（B200）[16, 57]。通常保留两个累加器缓冲区，即乒乓缓冲 [65, 71]，使 epilogue 读出与计算重叠。

为了最大化数据复用、隐藏延迟，内核结合两类方法：(1) **片上共享**，经 GPC 请求合并器 [66, 68] 或 SM 集群组播，使跨 SM 的重复 L2 读取合并；(2) **tile 调度**，安排 tile 的执行顺序（L2 swizzling），使共享操作数留在 L2 中，并将异步存储搬运与 MMA 周期流水化。由于分块、共享、调度选择与矩阵形状相互影响，cuBLAS、CUTLASS、ThunderKittens、DeepGEMM 等先进库 [28, 63, 65, 78] 依靠启发式或黑盒自动调优 [18, 31, 62, 75, 84, 87, 89]，在硬件上测量候选内核，逐形状选择最快配置；对大 GEMM，它们已能让 Tensor Core 约 95% 的周期保持忙碌。

#### 2.1.2 多芯粒存储 GPU

现代数据中心 GPU 越来越多采用多芯粒封装 [5, 30]。例如，NVIDIA B200 将两个计算芯粒通过高带宽跨芯粒链路连接，每个芯粒有独立的 SM、63 MiB 的 L2 分片和本地 HBM。送达 SM 的数据可能来自本地 L2（独立请求，或由 GPC 合并器／集群组播合并），也可能跨链路来自远端 L2，或者来自 HBM [30, 51]。

默认情况下，物理页交错分布在两个芯粒上；跨芯粒访问会在本地 L2 中形成重复缓存行 [59]，使共享数据的有效 L2 容量减半。不过，也能通过 CUDA locality domains，将张量显式放置在指定芯粒上 [64]。

#### 2.1.3 功率受限内核与 DVFS

Tensor Core 内核经常触及板卡功率上限 $P_{\mathrm{cap}}$：B200 约 1000 W，H100 NVL 约 400 W。固件随后利用 DVFS，限制各受控域（例如 SM 和 L2）的频率 $f_d$ 与供电电压 $v_d(f_d)$，直至功率等于 $P_{\mathrm{cap}}$。因此，内核的持续频率取决于每周期能量，运行时间由总能量支配：$t\approx E/P_{\mathrm{cap}}$。


### 2.2 动机：功耗墙下的不足与挑战

#### 2.2.1 被延迟隐藏的数据搬运的隐性能耗

传统内核优化主要用执行周期推理：只要访存被 Tensor Core 计算隐藏、没有阻塞流水线，关键路径之外的操作便被视为没有成本。但在功耗墙下，隐藏延迟的操作仍然耗能，并直接压低时钟频率（图 1、2）。即使在 PyTorch 默认的 B200 $8192^3$ GEMM cuBLAS 内核中，已有 17.9% 的能量用于被计算隐藏的数据搬运：SM 接收字节占 3.0%，L2 读取占 8.0%，跨芯粒传输占 3.1%，DRAM 读取占 3.8%。回收这部分隐藏能耗，能让 DVFS 提高时钟、提前结束执行。不过，所得加速是非线性的：当某个电压域的频率 $f_d$ 上升时，其供电电压 $v_d(f_d)$ 会沿非线性曲线陡增，使该域内剩余事件的能量成本提高，部分抵消节省下来的能量。

#### 2.2.2 现有工具的不足

已有性能与功耗工具无法充分指导功率限制下的内核优化。

- **硬件计数器与分析器。**Nsight Compute [66]（ncu）等工具报告周期级指标和硬件事件计数，却不能将板卡级功率归因到物理数据路径上的单独事件。更糟的是，为保证多次回放之间计数可重复，ncu 默认将 GPU 时钟锁定在固定基准频率，从而消除了 DVFS 限频效应；对那些稍多执行一些周期、却以更低能耗获得更高功率受限速度的设计，这会造成错误判断。
- **性能分析模型。**性能模型与模拟器 [7, 40, 43, 48, 53, 55, 60, 82] 估计给定时钟下的执行情况。Roofline [90] 等经典上界采用固定计算上限，但在功率受限的 DVFS 下，这个上限可能无法达到。Power Roofline [49] 将性能与能效联系起来，却尚未解决细粒度能耗归因问题。经典 I/O 下界 [2, 8, 39, 46, 67, 76] 能量化最低流量，但转化为功率受限性能上限还需要逐路径能量成本。因此，开发者仍缺少能区分 tile 大小、共享配置所造成损失与冗余流量、流水线停顿所造成损失的上限。
- **GPU 功耗模型。**事件驱动模型 [6, 47, 56, 86] 求解的是逆向问题：预测给定频率下的功率，而非求解 $P_{\mathrm{cap}}$ 所允许的稳态频率和运行时间。它们还缺少对新 GPU 微架构和多个电压域非线性缩放的描述，导致 7%–36% 的误差，无法指导内核设计。
- **选择启发式与自动调优。**库函数选择和经验自动调优 [63, 73, 87] 可以通过测量捕获能耗引起的速度差异，但仍受现有实现所暴露配置的限制。即使穷举，也无法恢复那些必须改变内核结构才能获得的收益。

#### 2.2.3 功耗墙感知内核优化的挑战

即使能精确核算能量并获得理论上限，在功耗墙下重新设计、调度内核，仍面临三种矛盾。

- **能量与周期的权衡。**减少数据搬运的硬件机制，往往会增加等待或同步周期。例如，较大的组播集群通过跨 SM 共享减少 L2 读取，却让更多 SM 在同步屏障处互相等待，并加剧尾波负载不均衡。
- **不同优化层级相互制约。**某一级存储的节能选择经常限制另一级优化。例如，为尽量减少 SM 接收字节而选用很宽的 tile，会限制哪些 tile 能划分并对齐以进行 L2 共享。
- **计算单元之间的速度不对称。**传统调度假设所有计算单元速度一致，将工作平均分配。然而在功耗墙下，不同芯粒（其可用 SM 数目可能不相等）以及不同 GPU 的稳态频率并不相同。

## 3 Joule 框架

图 3 展示 Joule 的工作流程：通过硬件事件向量 $\vec n$ 连接三个组成部分。**能耗—频率成本模型**（第 3.1 节）为每块 GPU 校准一次，将任意事件计数向量转化为 $P_{\mathrm{cap}}$ 下的稳态时钟频率和运行时间。**功率感知性能极限及差距分解**（第 3.2 节）把每条物理路径上最低必需事件计数 $\vec n^{\min}(\sigma)$ 输入模型，求出功率受限时的性能上限，并与实测计数比较、定位瓶颈。**内核设计与 tile 调度**（第 3.3 节）修改内核，消除诊断出的瓶颈，并查询成本模型，解决调度选择之间的冲突。

### 3.1 面向功耗墙的能耗—频率成本模型

Joule 的成本模型基于两项设计。第一，按照数据实际经过的物理路径，为传输赋予能量成本。第二，依据各时钟域实测的非线性电压曲线缩放事件能量，将 $P_{\mathrm{cap}}$ 下的工作频率视为未知量，从事件计数直接求解运行时间。

#### 3.1.1 能量建模与频率求解

**多电压域非线性能量模型。**GPU 包含多个独立电压域，例如 SM、L2 和 HBM 域；每个域内的单元共享供电电压和时钟频率。当内核触及 $P_{\mathrm{cap}}$ 时，DVFS 会降低受控域的频率和电压，从而降低这些域内的单事件能量。

背景能量 $\bar P t$ 来自恒定背景功率 $\bar P$，只依赖执行时间 $t$。动态能量来自硬件事件，包括 Tensor Core 运算、CUDA Core 指令，以及沿每条物理路径搬运的字节。对电压域 $d$ 中的事件 $u$，其单事件能量按相对电压的平方缩放，具体公式见下文。


![图 3：Joule 工作流](images/joule-figure-03.png)

**图 3：**Joule 概览。能耗—频率成本模型接收硬件事件计数 $\vec n$，预测功率受限的运行时间，推导 PSoL 性能上限，并指导内核设计与调度。输入包括内核、GPU、功率上限与微基准；输出包括性能上限、差距诊断与逐形状优化的内核。图中 3000／2800／2600 TFLOPS 是流程示意值。

相对电压 [14] 记为 $v_d(f_d)$，并在最高频率处归一化为 1。总能量为

$$
E=\bar P t+\sum_d v_d(f_d)^2\sum_{u\in d} e_u n_u. \tag{1}
$$

其中，$f_d$ 是电压域 $d$ 的工作频率，$n_u$ 是事件 $u$ 的计数，$e_u$ 是最高频率下该事件的基准能量成本。现代 GPU 的电压曲线 $v_d(f_d)$ 在低频段较平坦、接近峰值频率时陡增。在 $P_{\mathrm{cap}}$ 下，供电电压的下降幅度远小于时钟频率的下降幅度。因此，假设事件能量恒定，或电压与频率线性缩放，都会产生较大的预测误差。

**面向具体架构的物理路径建模。**我们通过微基准识别各 GPU 架构上，实质影响能量的物理数据路径与电压域行为。对双芯粒 B200（图 4a），模型在 GPC 请求合并器处，将从 L2 到 SM 的传输拆成 L2 读取项和逐接收 SM 的接收项，从而捕获共享读取所节省的能量。同时，模型按来源将本地 L2 未命中拆成跨芯粒传输与 HBM DRAM 读取，以描述双芯粒数据放置的影响；再按 $P_{\mathrm{cap}}$ 下的 DVFS 行为缩放能量。同样的原则也用于 H100 NVL 的两个 L2 半分片，以及 RTX PRO 6000；在后者中，L2 缓存与 SM 共享同一电压域。

![图 4：路径、成本与频率求解](images/joule-figure-04.png)

**图 4：**B200 上的 Joule 成本模型。(a) 物理路径；(b) 电压域能量缩放 $v_d^2$，阴影标出内核在 1000 W 附近运行的频率区域；(c) 对 1000 W 下 $8192^3$ GEMM 求解稳态时钟。路径示意中的参考成本为：DRAM 62 pJ/B、L2 读取 15 pJ/B、每个 SM 接收者 4 pJ/B、跨芯粒 65 pJ/B，以及 Tensor Core 0.32 pJ/FLOP；这些是图示架构和参考状态的模型参数。

**在 $P_{\mathrm{cap}}$ 下求解频率。**我们观察到，L2 时钟 $f_{\mathrm{L2}}$ 与固定的 DRAM 时钟 $f_{\mathrm{DRAM}}$ 都可以表示为 SM 时钟 $f_{\mathrm{SM}}$ 的函数。当 DVFS 将不同电压域的时钟关联起来后，式 (1) 的能量便成为 $f_{\mathrm{SM}}$ 的一元函数 $E(f_{\mathrm{SM}})$。若内核执行 $C$ 个 SM 周期，则运行时间为 $t(f_{\mathrm{SM}})=C/f_{\mathrm{SM}}$，平均功率为 $P(f_{\mathrm{SM}})=E(f_{\mathrm{SM}})/(C/f_{\mathrm{SM}})$。在功率上限下，我们求解平均功率恰好达到上限的稳态频率：

$$
\frac{E(f_{\mathrm{SM}})}{C/f_{\mathrm{SM}}}=P_{\mathrm{cap}}. \tag{2}
$$

由于每秒执行的周期数和供电电压都会随时钟上升，板卡功率随 $f_{\mathrm{SM}}$ 严格单调增加（图 4c），因此式 (2) 具有唯一根。我们用 Brent 方法 [12] 求出 $f_{\mathrm{SM}}$，从而直接由事件计数得到运行时间 $C/f_{\mathrm{SM}}$ 和能量 $E(f_{\mathrm{SM}})$。

这一表述也量化了第 2.2 节所述的非线性抵消效应：减少硬件事件会降低 $E(f_{\mathrm{SM}})$、提高允许的时钟，但随之升高的 $v_d(f_d)^2$ 又会部分抵消所节省的能量。

#### 3.1.2 模型校准

只依靠真实内核或只依靠微基准，来校准能量成本 $e_u$ 与电压曲线 $v_d(f_d)$，都不准确。在真实内核中，硬件事件高度共线。例如，各调用中 L2 读取字节与 SM 接收字节的变化彼此关联，普通最小二乘无法分离其单独能量成本 [38]。微基准每次隔离一个事件以破除共线性，但其测量来自未限频的高频时钟；若直接拿来当模型系数，会带入系统性偏差。

为解决这些问题，我们在真实内核上拟合最小二乘，并使用 Theil 混合估计 [83]：将独立微基准测量作为带权先验，约束共线项。式 (1) 对能量成本 $e_u$ 是线性的，对电压曲线 $v_d(f_d)$ 则是非线性的。


我们用变量投影法（Variable Projection，VarPro）[33] 求解这个混合最小二乘问题。给定电压曲线参数后，VarPro 通过线性最小二乘求出 $e_u$ [52, 79]；外层非线性优化器只需搜索少数电压曲线控制点。最后，由于启用硬件性能计数器会改变功耗，我们在关闭计数器的条件下测量稳态功率和频率 [13, 93]，再在单独的一轮执行中收集事件计数。

### 3.2 功率感知性能极限（PSoL）与差距分解

成本模型只需要事件计数作为输入，因此既能评估现有内核，也能计算任何内核在 $P_{\mathrm{cap}}$ 下可达到的最高速度，以及实测内核在哪些环节损失了性能。

**多层存储与双芯粒流量下界。**对于 Tensor Core 内核，算法确定总 FLOP 数与输入大小。给定硬件容量限制，以及包含 tile 大小、组播集群宽度、操作数芯粒本地放置方式的静态内核结构 $\sigma$，tile 复用决定各存储层最低事件计数 $\vec n^{\min}(\sigma)$。

- **SM 接收字节。**采用能装入片上累加器及缓冲区的最大 tile，最大化输入复用，最小化 SM 接收字节。
- **L2 读取。**假设集群内完全组播、集群之间理想 GPC 请求合并，即可确定最低 L2 读取字节。
- **DRAM 读取。**经典缓存感知 I/O 下界 [39, 76] 给出读取冷输入所需的最低 HBM 访问，以及操作数超过 L2 容量时不可避免的重读。
- **跨芯粒读取。**在双芯粒 GPU 上（图 4a），并行通信下界 [46] 给出芯粒本地放置时最低跨芯粒流量；若采用默认页交错放置，则无论工作如何拆分，跨芯粒流量比例都是固定的。

**结构性差距与实现差距。**对于静态内核结构 $\sigma$，将最低事件计数 $\vec n^{\min}(\sigma)$ 输入第 3.1 节的成本模型，并在 $P_{\mathrm{cap}}$ 下求解式 (2)，得到条件性能极限 $\operatorname{PSoL}(\sigma)$。遍历所有有效结构，最大化该值，得到 GPU 的绝对 PSoL，记为 PSoL*：

$$
\operatorname{PSoL}^{*}=\max_{\sigma}\operatorname{PSoL}(\sigma). \tag{3}
$$

把内核实测速度 $S_{\mathrm{meas}}$ 与两个上限比较，可将到 PSoL* 的总差距分解为两部分：

$$
\begin{aligned}
\operatorname{PSoL}^{*}-S_{\mathrm{meas}}
={}&\underbrace{\operatorname{PSoL}^{*}-\operatorname{PSoL}(\sigma)}_{\text{结构性差距}}\\
&+\underbrace{\operatorname{PSoL}(\sigma)-S_{\mathrm{meas}}}_{\text{实现差距}}.
\end{aligned}\tag{4}
$$

**结构性差距** $\operatorname{PSoL}^{*}-\operatorname{PSoL}(\sigma)$，由选择的静态结构决定，例如较小的 tile、次优集群宽度或交错芯粒放置；这些损失无法仅靠改变调度顺序恢复。

**实现差距** $\operatorname{PSoL}(\sigma)-S_{\mathrm{meas}}$，来自不完善的 GPC 请求合并、次优 L2 遍历造成的额外 DRAM／跨芯粒重读，以及额外流水线或屏障周期。集群宽度在启动时固定，属于结构性差距；GPC 合并则取决于哪些 tile 在同一 GPC 中并发执行，属于实现差距。

### 3.3 PSoL 指导的内核设计

接近 PSoL*，需要同时缩小两种差距。为缩小结构性差距，内核必须使用足够宽的 tile 填满累加器，在 SM 之间共享 L2 读取，并把操作数放在芯粒本地存储中。为缩小实现差距，还必须规划 tile 调度、芯粒与 GPC 分配及执行次序，减少缓存重读，让所有 SM 同时结束。由于这些选择可能冲突——例如更大的组播集群减少 L2 读取，却增加屏障等待——Joule 用成本模型评估取舍，选择 $P_{\mathrm{cap}}$ 下运行时间最短的调度。第 4 节将方法用于静态形状 GEMM 和动态路由 Mega-MoE；第 5.5.1 节量化两种差距。

## 4 Joule 驱动的内核设计与调度

Tensor Core 利用率较低的内核很少触及 $P_{\mathrm{cap}}$。因此，我们将 Joule 用于持续触及功耗墙的两种高 Tensor Core 利用率负载：MXFP8／FP8 的静态形状稠密矩阵乘（第 4.1 节），以及 Mega-MoE 的动态路由融合专家混合计算（第 4.2 节）。

### 4.1 稠密 GEMM

我们主要研究 B200 GEMM。所得内核机制与 tile 调度器也适用于 H100 NVL、RTX PRO 6000 GEMM，以及 B200 上的融合 Mega-MoE（第 4.2 节）。

#### 4.1.1 结构性差距诊断与条件 PSoL

首先诊断 B200 GEMM 的性能限制（图 13，详见第 5.5.1 节）。$256\times W$ tile 的条件上限 $\operatorname{PSoL}(\sigma)$ 随宽度 $W$ 增大而上升，因为更宽的 tile 使每个 FLOP 需要 SM 接收的字节更少。采用 cuBLAS best 的组播配置时，其 $256\times256$ 结构仅使用一半 TMEM，条件上限的几何平均值为 PSoL* 的 94.1%，实际达到 86.3%；而 $256\times480$ MXFP8 tile 允许达到 PSoL* 的 96.2%–97.2%。

我们通过全 TMEM 宽 tile 和细粒度异步轮转（第 4.1.2 节），在保留 epilogue 重叠的同时缩小结构性差距；再用功率感知调度，减少未合并的 L2 读取、DRAM／跨芯粒重读与额外周期，缩小剩余实现差距（第 4.1.3 节）。

#### 4.1.2 内核机制：全 TMEM 宽 tile 与细粒度异步轮转

**双面板宽 tile。**在 B200 上，一对 SM 协作处理一个 256 行的输出带；每条 `tcgen05` MMA 指令在 512 列片上 TMEM 中累加乘积，如图 5 左侧所示。完成某个 tile 的所有 $K$ 块后，epilogue 必须先将 TMEM 中的结果读出，下一个 tile 才能覆盖这些列。因此，传统内核将 TMEM 划成两个各 256 列的缓冲区 $X$ 和 $Y$，交替处理 $256\times256$ tile：一个缓冲区读出，另一个累加（图 5a）。由于任一时刻只有一半 TMEM 在累加，图 5 中 1024 个输出列需要四个 tile，操作数 $A$ 被加载四次。受到协同调度的启发，我们改为同时累加 TMEM 的两半，把它们视为同一宽 tile 的左右累加器 $X$、$Y$。

注 1：图 5 画的是 BF16，可将 512 列 TMEM 全用于一个 $256\times512$ tile，左右各 256 列。本内核也支持 MXFP8；其块缩放因子需占用 32 列 TMEM，因此最大 tile 为 $256\times480$，$X$、$Y$ 分别最多 256、224 列。


![图 5：全 TMEM 宽 tile 与轮转](images/joule-figure-05.png)

**图 5：**B200 的全 TMEM 宽 tile 执行过程。图中以 BF16 为例，$256\times512$ tile 覆盖全部 512 列 TMEM；MXFP8 则预留 32 列存放缩放因子，形成 $256\times480$ tile。(c) 提前释放 TMEM，并将 $K$ 块轮转 $L$ 个位置，消除了 (b) 中的读出停顿，达到 (a) 乒乓缓冲相同的 MMA 执行时间，同时将 $A$ 的加载次数减半。图例分别标出单个累加器运算、两个累加器共同运算、持有累加器的读出阶段、epilogue，以及 Tensor Core 空闲。

在图 5b 的每一个 $K$ 步骤中，两个累加器复用同一次读取的 $A$ 块，再分别与各自的 $B$ 列块相乘。每个宽 tile 在每个 $K$ 块完成两倍工作，因此两个宽 tile 在相同的总 MMA 时间内完成 1024 列，而 $A$ 只需加载两次。但将全部 TMEM 用于一个 tile 后，就没有可用于隐藏读出的备用缓冲区。当两个面板同时完成最后一个 $K$ 块时，下一 tile 必须等结果读出 TMEM 才能开始，导致 Tensor Core 停顿。

**通过细粒度异步轮转隐藏 epilogue。**我们用两种机制消除这种停顿（图 5c）。首先，epilogue 将已完成面板从 TMEM 复制到 warp 寄存器后，立即释放其 TMEM 列；较慢的 HBM 写回在释放后的灰色区域中异步进行。其次，将 $X$ 的 $K$ 块次序由 $0,1,2,3,4,5$ 改为 $2,3,4,5,0,1$，称为轮转（图 5c 中 $L=2$）。$Y$ 提前 $L$ 个块开始，单独执行 0、1，随后两个累加器一起执行 2、3、4、5，共享一次 $A$ 加载。最后，$Y$ 提前 $L$ 个块完成，并在 $X$ 执行剩余 0、1 块时读出结果。

这种轮转只要求将前 $L$ 个 $A$ 块加载两次，两个累加器各一次；剩下 $K-L$ 个块只加载一次并共享。$L$ 是内核设计空间中的一个参数。

**细粒度 tile 宽度。**此外，每对 SM 从内存读取静态调度列表，列表指定各 tile 的输出坐标，以及 $X$、$Y$ 的精确宽度。支持细粒度宽度，可以在矩阵维度不能整除时避免浪费的越界计算，并将逐 tile 宽度、跨芯粒划分、SM 到 GPC 的分配及执行顺序，暴露给调度器（第 4.1.3 节）。

#### 4.1.3 功率感知 tile 调度器

我们的内核暴露了一个新的功率感知 tile 调度设计空间。传统调度往往跨芯粒、跨 GPC 分散放置 tile（图 6a），造成跨芯粒流量，并使 CTA 集群之外的 SM 错过 GPC 请求合并器提供的共享机会；它们还会使更快的芯粒在内核末尾空闲（图 7，上）。给定内核配置后，调度器以四个步骤解析地求解 tile 调度。

第一，为避免跨芯粒流量并匹配芯粒速度，根据实测的各芯粒吞吐量 [9] 按比例划分输出工作量（图 6c），并把各芯粒负责的输入分区固定到本地存储 [64]。

第二，在各芯粒工作量确定后，使用整数规划 [44]，将输出维度分解为可变 tile 宽度，尽量减少越界的无效工作，并给速度较快芯粒上的 SM 对分配更宽 tile，使两个芯粒同时完成（图 7，下）。

第三，为最大化 GPC 读取共享（图 6b），把两个组播集群都保持在同一 GPC 内，通过集群组播与 GPC 请求合并器合并 L2 读取；不能组成完整组播集群的剩余 SM，也尽可能紧凑安排在同一 GPC 中。

第四，为最大化 L2 复用（图 6c），将连续 tile 分组，直到接近单芯粒 L2 容量，再按蛇形波次遍历，使共享操作数在不同波次之间留驻 L2。

#### 4.1.4 内核选择

内核配置会产生大量组合，我们使用启发式剪枝。为了不运行 GPU 就评估配置，CPU 模型根据合成的 tile 调度预测各候选的硬件事件向量 $\vec n$；Joule 成本模型（第 3.1 节）再预测功率受限运行时间。我们既可以直接选用 CPU 排名最高的候选、完全不运行 GPU 调优，也可以挑选少量排名靠前的候选，在设备上验证稳态性能。

#### 4.1.5 跨架构适配：H100 NVL 与 RTX PRO 6000

在 H100 NVL 与 RTX PRO 6000 上，warp 寄存器累加器将 tile 限制在 $256\times128$；因此，收益来自适配功率感知调度器和成本模型指导的选择（第 5.3 节）。

**H100 NVL：**内核采用 $256\times128$ tile 和双向组播。利用 tile 调度器与 H100 NVL 成本模型，选择集群模式、L2 半分片分组方式和遍历顺序。

**RTX PRO 6000：**这一单芯粒 GPU 不具备此处所用的集群组播或跨 SM 合并。我们使用 tile 调度器和 RTX PRO 6000 成本模型，在 $256\times128$ 与更窄 tile 之间权衡尾波均衡，并选择使 DRAM 重读最少的 L2 swizzle 次序。


![图 6：空间和时间调度](images/joule-figure-06.png)

**图 6：**B200 上 $8192\times8192\times16384$ GEMM 的 tile 调度。制造良率造成的屏蔽（floorsweeping）使各 GPC 的可用 SM 数目不等，而且不一定是 CTA 集群大小的整数倍：GPC 1、2 有 18 个 SM，GPC 3、4 有 20 个 SM。相比 (a) 的传统调度，(b) 我们使用 $256\times448$ 宽 tile，让八 SM 集群保持在同一芯粒和同一 GPC 内，并将剩余 SM 安排到相同 GPC，获得请求合并。(c) 输出行在两个芯粒之间的划分，以及不同波次的执行顺序。绿色 $A$ 留在 L2，黄色 $B$ 从 HBM 流式读取。

![图 7：按速度分配工作](images/joule-figure-07.png)

**图 7：**按照速度比例在 B200 两个芯粒间分配工作。每个芯粒的功率预算相近，因此 SM 更多的芯粒，每个 SM 可用的功率预算更少，运行频率也更低。图中慢芯粒有 76 个 SM，快芯粒有 72 个 SM、速度为前者的 1.04 倍。为每对 SM 分配相同工作会使快芯粒提前空闲；调度器通过改变 tile 宽度使工作量与速度匹配。

### 4.2 Mega-MoE

我们的功耗墙感知内核调优方法与宽 tile 机制，不仅适用于独立 GEMM，也适用于其他功率受限的 Tensor Core 负载。这里以 DeepSeek-V4-Pro [29] 的专家并行 MoE 层为目标。

用 Joule 分析基线内核的事件计数表明，其相对 PSoL* 的不足，一部分是较窄的有效 tile 和未共享的权重读取造成的结构性差距，另一部分是填充余数块和 TMEM 释放停顿造成的实现差距。我们引入四项运行时改进，并保持输出严格的批次不变性。

**宽有效 tile 与轮转。**沿用宽 tile GEMM 设计（第 4.1.2 节），每个 SM 针对一次读取的 token tile，计算两个权重子块。一个 token tile 被使用两次，效果相当于对 SM 读取做组播，使每个输出需要的 token 字节减半，降低 $\vec n^{\min}(\sigma)$、缩小结构性差距。由于一个 SM 中的两个子块需要两个累加器，我们对其执行轮转，隐藏 epilogue 读出而不扩大实现差距。

**更深的权重流水线。**一次处理两个子块会消耗两个权重阶段，因此六级权重流水线不再能隐藏加载延迟，会扩大实现差距。我们将其加深到八级；为腾出共享存储空间，把 token 流水线缩短，每次只取半个 token tile。

**内核内部选择 tile 大小。**路由过程直到运行时才确定各专家的 token 数，所以内核在运行时选择 tile 大小：将各专家的 token 均匀拆分成高度为 16 的整数倍的 tile，消除基线的填充余数 tile 及其浪费的 MMA 周期。去掉填充 tile，既减少无效 Tensor Core 能量，也减少额外周期，在动态路由下直接缩小实现差距。

**权重共享。**一个四 SM 集群的两对 SM，领取同一专家、同一权重列上的相邻 token tile；从 L2 读取的一块权重组播给两对 SM。此集群组播使 $\vec n^{\min}(\sigma)$ 中最低 L2 权重字节减半，进一步缩小相对 PSoL* 的结构性差距。

与上游内核相同，每个芯粒从本地存储访问每个权重块的一半。轮转为每个投影固定了沿 $K$ 维的累加顺序，因此输出仍具备批次不变性；与上游内核的差别仅在这一累加顺序。路由与 tile 调度的联合设计留待后续工作。

## 5 评估

我们围绕四个问题评估 Joule。第一，对于未见过的内核，成本模型能多准确地预测功率受限能耗、运行时间及相对加速（第 5.2 节）？第二，Joule 调优的稠密 GEMM 相比不同 GPU 架构上的先进库表现如何，内核选择相比现有自动调优器和通用调优器有何差异（第 5.3 节）？第三，同样的设计原则能否推广到动态路由、多 GPU 的融合 Mega-MoE（第 5.4 节）？第四，各机制分别缩小了多少 PSoL* 差距，其贡献多大（第 5.5 节）？


![图 8：模型准确度](images/joule-figure-08.png)

**图 8：**三个 GPU 上 Joule 成本模型的准确度。单个内核在域内及分布外（OOD）的误差约为 1%，成对速度排序优于周期数比值。(a) 能耗／运行时间的域内与 OOD 平均误差；(b) 预测相对加速与实测相对加速的比较，蓝色为 Joule，灰色为只用周期数的预测。

### 5.1 评估设置

在 NVIDIA B200（1000 W）、H100 NVL（400 W）、RTX PRO 6000（600 W）上进行评估，使用 CUDA 13.4 与 cuBLAS 13.1。测试 B200 与 RTX PRO 6000 上的 MXFP8 GEMM、H100 NVL 上采用 $1\times128$ 缩放的 FP8 GEMM [58]，以及 B200、H100 NVL 上的 BF16 GEMM。

测试覆盖来自五个 Qwen3 模型 [3, 92] 的全部 60 种稠密层形状，$M\in\{2K,4K,8K,16K\}$；另包括 DeepSeek-V4-Pro [29] 的融合 Mega-MoE（第 5.4 节）。报告相对 PyTorch 默认 cuBLAS 启发式、逐形状穷举搜索的 cuBLAS best，以及 DeepGEMM [28] 的几何平均加速。

使用正态分布输入 [35, 37] 并刷新 L2。每个数据点是在降温至 45°C 后，进行三轮、每轮 3 秒 CUDA Graph 执行所得测量的中位数；丢弃最初 1 秒，测量 DVFS 稳态。第 5.3.1 节另外评估最初的 boost 时间窗口。

### 5.2 能耗—频率模型评估

本节用实测硬件事件计数 $\vec n$ 评估 Joule 成本模型；第 5.3.2 节再将其与解析事件计数估计结合，评估内核选择。每块 GPU 只需校准一次，所有结果均来自留出数据。

**能耗与运行时间准确度。**图 8a 展示三种 GPU 上的能耗及功率受限运行时间预测误差，采用两种数据划分。域内划分对真实内核测量点使用十折交叉验证；分布外划分则在训练时完全排除一整个内核家族，例如 DeepGEMM、宽 tile GEMM、融合 Mega-MoE 或 FlashAttention [95]。在两种划分、三种 GPU 上，平均能耗及运行时间误差都在约 1% 的量级。

RTX PRO 6000 的误差稍高，因为卡的温度变化会使其在两条电压曲线之间切换；短微基准无法进入重负载内核的电压区间，静态项与存储路径项主要靠先验约束。

**成对加速排序。**图 8b 对每块 GPU 的 100 对留出候选，比较 Joule 成本模型与仅用周期数比值的预测。在 B200 与 H100 NVL 上，Joule 识别更快内核的准确程度远高于周期数比值。在 RTX PRO 6000 上，Joule 将均方根误差从 2.40 个百分点降到 0.84 个百分点，并在速度差超过 1 个百分点的 49 对内核中，正确判断 48 对。

![表 1：模型对比原表](images/joule-table-01.png)

**表 1：**B200 模型对比与结构消融。底部每行向上一行增加一项功能。Joule 的能耗误差采用图 8a 的“留出整个家族”协议，其余行留出一个内核。成对加速 RMS 的单位是百分点。

| 模型 | 能耗平均误差 % | 能耗最大误差 % | 成对加速 RMS（百分点） | 排序命中 |
|---|---:|---:|---:|---:|
| 每 FLOP 固定能量 | 5.89 | 25.14 | — | — |
| 每周期固定能量 | 3.68 | 13.52 | 4.01 | 61/100 |
| Wattchmen [86] | 21.27 | 30.42 | 2.70 | 74/100 |
| AccelWattch [47] | 7.23 | 23.02 | 2.66 | 78/100 |
| 不含 $v(f)^2$ 的基础模型 | 2.32 | 10.49 | 2.25 | 78/100 |
| 加入 V–f 曲线 | 0.95 | 3.97 | 1.97 | 83/100 |
| 再加入 GPC 合并器 | 0.82 | 4.49 | 1.42 | 87/100 |
| 再感知局部性（Joule） | **0.69** | **2.39** | **0.61** | **93/100** |

表 1 将 Joule 与启发式基线、已有 B200 功耗模型比较，并对第 3.1.1、3.1.2 节的组件进行消融。Wattchmen [86] 仅依靠 boost 时钟下的微基准校准，对功率受限能耗高估 21.27%。即使按我们的校准流程重新拟合，AccelWattch [47] 由于假设电压—频率线性关系，在 B200 上仍有 7.23% 误差，在 H100 NVL 上达 36%。

对 Wattchmen 的固定能量表述使用 Theil 混合校准，即“不含 $v(f)^2$ 的基础模型”，可将误差降至 2.32%，因为功率受限内核在很窄的时钟区间内运行。若不使用微基准先验，最差 OOD 误差由 2.70% 上升到 3.57%。加入实测非线性 $v_d(f_d)^2$ 曲线（+ V–f curves），使单次调用能耗误差大幅降至 0.95%；进一步描述 GPC 请求合并器与双芯粒局部性（+ GPC Coalescer、+ Locality aware），改善成对排序，将 RMS 误差降至 0.61 个百分点，能耗误差降至 0.69%。

### 5.3 GEMM 评估

#### 5.3.1 GEMM 结果

**主要结果。**图 9、10a 表明，我们的 GEMM 在三种 GPU 上都持续优于各基线。**B200：**相比 cuBLAS best、PyTorch、DeepGEMM，几何平均加速分别为 4.94%、6.26%、8.64%，其中 60 个形状中有 59 个胜过 cuBLAS best。**H100 NVL：**对应加速为 6.64%、17.40%、5.12%，全部 60 个形状胜过 cuBLAS best。**RTX PRO 6000：**相比 cuBLAS best 和 PyTorch 分别加速 2.12%、11.44%，60 个形状中赢得 59 个。大 $K$ 形状上的收益最高；少量退步只出现在 $M=2048$ 的情况，此时每对 SM 大致只处理一个 tile，无法摊薄启动开销。


![图 9：逐形状速度提升](images/joule-figure-09.png)

**图 9：**我们的 GEMM 相对 cuBLAS best 的逐形状加速百分比。在 300 个“架构／数据格式—形状”组合中，有 294 个超过先进基线。列分别对应 B200、H100 NVL、RTX PRO 6000 的 MXFP8／FP8，以及 B200、H100 NVL 的 BF16；每组再按 token 数 $M=2K,4K,8K,16K$ 分列。红框标出少量退步，绿色表示加速。

![图 10：几何平均性能及功率状态](images/joule-figure-10.png)

**图 10：**相对 PyTorch 归一化的几何平均速度。(a) 图 9 中形状的汇总；(b) B200 在 boost 窗口、1000 W、800 W、600 W 下的表现。对于 (b)，cuBLAS 算法与我们的调度都针对各功率上限分别选择。

![图 11：设计空间和调优轨迹](images/joule-figure-11.png)

**图 11：**B200 上 15 个 $M=8192$ 形状的 MXFP8 GEMM 几何平均速度，相对 PyTorch 归一化。(a) 各调优器在各自设计空间中的表现；(b) 在我们的设计空间中的调优轨迹。包括 cuBLAS 搜索、CUTLASS 启发式与 OpenTuner、DeepGEMM 启发式、Triton 自动调优，以及我们的内核选择；下图比较 Joule、最佳内核配置和通用搜索。

**芯粒本地存储放置的影响。**cuBLAS 并不按第 4.1.3 节的方式将操作数放置到芯粒本地物理存储，因此，我们同时评估有、无调用方芯粒放置的 B200 GEMM。即使保持默认页交错分配、不做放置，内核也能在 60 个形状中的 58 个胜过 cuBLAS best，几何平均提速 4.25%。启用芯粒本地放置后，消除了被划分操作数的跨芯粒流量，平均加速升至 4.94%，实现了理论双芯粒上限收益的约 49%。

**Boost 与功率受限情况。**从空闲切换至满载后的前几百毫秒，B200 允许瞬时功率升至约 1100 W，使各内核比稳态快 13%–21%。测量显示，这一 boost 窗口中的运行频率约为 1393 MHz。此时内核处在更高的有效功率上限之下，运行时间仍由能量支配。

在图 10b 所有功率上限下，我们的内核仍最快：对 30 个形状的几何平均值，相比 cuBLAS best 提速 4.4%–6.4%，相比 PyTorch 提速 5.5%–7.8%，相比 DeepGEMM 提速 9.3%–13.2%。

#### 5.3.2 设计空间、调度器和内核选择评估


**设计空间评估。**图 11a 表明，调优器的性能受限于其内核所暴露的设计空间。现有库和编译器只搜索内核配置；固定映射中的跨芯粒流量、L2 重读、尾波不均衡仍未解决。因此，即使 cuBLAS 或 CUTLASS 在设备上穷举搜索 13–63 分钟，性能也停留在比 PyTorch 默认实现高 1.2% 的水平。

将逐 tile 宽度、SM 对映射、执行顺序暴露在我们的设计空间中后，上限可提升到 +6.1%；而仅依靠 CPU 预测的内核选择，就能达到 +5.0%。

**调度器及内核选择与通用调优器的比较。**图 11b 表明，没有解析调度，仅扩展设计空间仍然不够。若限制为传统 tile 调度，OpenTuner 与遗传算法（GA）等通用调优器只搜索内核配置，最终停在 +0.2%。若直接搜索原始 tile 调度，则两者都面临数以千计的逐 tile 变量：不协调的分配会破坏 L2 局部性与跨芯粒均衡；即使经过 20 分钟 GPU 测量，仍分别落后 PyTorch 20.5% 与 17.1%。此外，设备上的短时测量会把稳态功率受限性能排错，而完整稳态测量每个候选需要数秒。

**调度开销与选择质量。**对一个配置，解析调度在单个 CPU 线程上耗时 0.03–0.42 秒。在 1 秒内即可达到本内核配置空间最佳性能的 97.3%；在 2 分钟内达到 99.3%。

### 5.4 Mega-MoE 评估

在 DeepSeek-V4-Pro 的专家并行设置中，评估第 4.2 节的融合 Mega-MoE 内核，采用图 12 中四种路由分布：混合语料、C4 [72] 和 AIME 提示词的真实轨迹，以及均衡的均匀路由。

在八块 B200 GPU 上，相比使用芯粒本地专家权重的上游 DeepGEMM 基线，我们的内核最高提速 5.17%。加速几乎完全来自更低能耗支撑的更高功率受限时钟。每个 rank 8192 个 token、真实路由条件下，周期数只变化 −0.5% 至 +0.2%，而 SM 频率提高 2.5%–4.6%。

![图 12：八 GPU Mega-MoE](images/joule-figure-12.png)

**图 12：**八块 B200 上 DeepSeek-V4-Pro 的 Mega-MoE 速度，相对上游 Mega-MoE 归一化。比较默认实现、采用芯粒放置的 Mega-MoE，以及我们的实现；分别使用每 rank 8192、4096 个 token，包含 Uniform、C4、Mix、AIME 四种路由。

### 5.5 PSoL* 差距分析与消融研究

#### 5.5.1 PSoL* 差距分析

图 13 将各内核相对 PSoL* 的运行时间差距分成结构性与实现性损失，表 2 汇总底层周期数、流量和能耗变化。

![图 13：距离 PSoL* 的差距](images/joule-figure-13.png)

**图 13：**各 GPU 的 60 个形状几何平均值，以及 B200 三种代表性形状距离 PSoL* 的差距。我们的 GEMM 在不同架构与不同瓶颈下，都缩小了结构性损失和实现损失。结构项包括 tile 大小、集群、放置；实现项包括未合并 L2 读取、DRAM 重读、跨芯粒流量、额外周期及其他。

![表 2：周期、流量和能耗原表](images/joule-table-02.png)

**表 2：**我们的 GEMM 相对各基线，在 60 个形状上的几何平均变化百分比。Receive 指 SM 接收字节；Bytes 是总流量列，后面各列是不同层级的流量指标，不能当作彼此独立项目重复相加。

| GPU 与比较基线 | SM 周期 | 总字节 | SM 接收 | L2 | 跨芯粒 | DRAM | 能耗 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B200，cuBLAS best | −1.1% | −19.4% | −18.7% | −16.0% | −63.2% | −22.7% | −4.9% |
| H100 NVL，cuBLAS best | −10.1% | −20.4% | −24.6% | −9.2% | — | −1.2% | −6.1% |
| H100 NVL，DeepGEMM | +0.7% | −15.0% | −0.5% | −39.8% | — | −11.8% | −5.1% |
| RTX PRO 6000，cuBLAS best | −1.7% | −3.5% | −3.5% | −3.6% | — | +3.1% | −2.1% |

**B200 GEMM。**宽 tile 和芯粒本地放置，使结构性差距从 cuBLAS best 的 4.7% 降到 0.9%；tile 调度器又将实现差距从 11.3% 降到 9.5%，使达到 PSoL* 的比例从 86.3% 提升至 90.5%。如表 2，SM 周期数仅减少 1.1%，但总数据搬运减少 19.4%，能量减少 4.9%。在三种代表性形状中，主要损失来源由小形状的未合并 L2 读取、额外周期，转向长 $K$ 形状中的 DRAM 与跨芯粒重读；我们的设计对两种情况都有改善。

**H100 NVL GEMM。**我们的内核和 DeepGEMM 都使用 $256\times128$ tile，相对 cuBLAS best 的 $128\times128$ tile 缩小结构性差距；同时，在周期数几乎相同的条件下，相比 DeepGEMM，我们的调度器将 L2 读取减少 39.8%、DRAM 读取减少 11.8%。剩余实现差距来自大 $K$ 操作数超过一个 L2 半分片，以及无法同时对两个操作数进行 GPC 合并。

**RTX PRO 6000 GEMM。**该架构没有 TMEM 和跨 SM 共享，两种内核都使用寄存器容量所限的 $256\times128$ tile，结构性差距低于 1%，因此周期开销是主要不足。对于不可整除的形状选择更窄 tile，并在工作集超过 L2 容量时调整遍历顺序，可将达到 PSoL* 的比例从 90.0% 提高到 91.9%。


![表 3：消融实验原表](images/joule-table-03.png)

**表 3：**相对 cuBLAS best 的 Joule 机制消融，负载为 B200 上的 $8192^3$ MXFP8 GEMM。

| 配置 | 相对 cuBLAS best 加速 | 能量（mJ） | 周期（百万） |
|---|---:|---:|---:|
| 完整设计 | +5.19% | 381.0 | 0.485 |
| 去掉轮转 | +4.20% | 385.3 | 0.493 |
| 去掉 GPC 分组 | +4.38% | 384.3 | 0.484 |
| 去掉 $A$ 的 L2 驻留 | +3.68% | 386.2 | 0.483 |
| 去掉 $A$ 的芯粒本地放置 | +2.26% | 392.9 | 0.483 |
| 均匀 tile 分配（见译注） | +1.75% | 391.7 | 0.514 |
| 去掉跨芯粒输出划分 | +1.48% | 396.2 | 0.475 |
| cuBLAS best | — | 403.4 | 0.482 |

译注：原表对应行写作“− Uniform tile assignment”。结合图 7 和本节正文，其含义是消融整数规划负载均衡、退回均匀 tile 分配。此处保留原表图供核对，避免将该行误解为完整设计采用均匀分配。

**B200 Mega-MoE。**八级权重流水线与 16 对齐的内核内 tile 大小，通过将每 rank 4096 token 时、步骤间的空闲时间由 19% 降至 12%，缩小实现差距。在单块 B200、均匀路由下，内核达到 PSoL* 的比例：每 rank 8192 token 时由 81.3% 提升至 86.1%；4096 token 时由 80.9% 提升至 84.7%。

#### 5.5.2 消融研究

为隔离各机制，表 3 对 B200 $8192^3$ MXFP8 GEMM 的完整设计进行消融。所有组件都对 5.19% 加速有所贡献，其中跨芯粒输出划分、$A$ 的芯粒本地放置、整数规划负载均衡的收益最大。

除了均匀 tile 分配，其余消融版本的周期数变化都在 3.7% 以内；周期数最少的变体为 0.475 百万周期，却在 $P_{\mathrm{cap}}$ 下最慢，因为其能耗最高。各机制单独移除时的损失相加会超过 5.19%，因为宽 tile 依赖轮转隐藏 epilogue 停顿，也依赖整数规划均衡来避免尾波空闲功耗，机制之间存在相互作用。

## 6 局限性

**功率受限适用范围。**Joule 只有在内核运行于 $P_{\mathrm{cap}}$、且数据搬运占能耗相当比例时才有加速作用。低于 $P_{\mathrm{cap}}$ 的内核，无法从减少已隐藏延迟的流量中获得时钟提升；已接近数据搬运下界的内核，收益同样很小。

**逐 GPU 校准。**校准能耗—频率模型，需要对每种 GPU 架构运行一次微基准套件和实测内核，以测量电压曲线、拟合物理路径的能量成本。将模型用于同型号的另一块 GPU，仍需要重新拟合逐设备系数。

**输入数据分布。**由于内核功率依赖操作数数值 [35, 37]，模型必须按目标输入分布校准。

## 7 相关工作

**GPU 性能与功耗建模。**解析性能模型 [40, 43, 53, 55, 60] 和周期级模拟器 [7, 48, 82]，在固定时钟下预测执行周期，忽略 $P_{\mathrm{cap}}$ 下的工作频率取决于内核能耗。事件驱动 GPU 功耗模型 [6, 41, 47, 54, 56, 81, 86]、DVFS 感知模型 [36] 及能量 Roofline [20, 45]，估计给定频率下的功率。然而，它们遗漏 GPC 请求合并和双芯粒互连等现代物理路径，忽略多电压域非线性电压缩放，也不求解功率上限所允许的稳态时钟。

系统级功率限制框架 [21, 23, 69, 70, 80, 94] 调整批大小、功率上限或任务放置；Kuruppu 等 [50] 观察到，减少流量能提高 H100 NVL 时钟，但这些工作都将内核实现视为固定。相比之下，Joule 对物理路径上的逐字节能量成本与非线性电压曲线建模，直接求解功率受限运行时间，实现约 1% 的能耗误差，并建立理论性能上限 PSoL* 与 $\operatorname{PSoL}(\sigma)$，指导内核设计（第 5.2 节）。

**GPU Tensor Core 库与多芯粒局部性。**现代 Tensor Core 库和 DSL，包括 cuBLAS、CUTLASS、QuACK、ThunderKittens、DeepGEMM [25, 28, 63, 65, 78]，以及 FlashAttention [24, 74, 95]、持久化 megakernel [15, 19, 77]，通过优化 tile 大小、集群组播与软件流水线，在 MMA 周期间隐藏访存延迟。由于将隐藏延迟的流量视作没有成本，这些设计使 B200 的一半 TMEM 在 $256\times256$ 乒乓缓冲中闲置，并在功率上限下仍存在冗余 L2、DRAM 读取。

多芯粒和 NUMA 感知 GPU 研究 [5, 22, 42, 59] 通过页放置、tile 映射减少远端流量，却没有考虑跨芯粒速度不对称和功率受限的频率下降。Joule 通过全 TMEM 宽 tile、细粒度异步轮转、按速度比例的双芯粒划分，填补这些不足，在稠密 GEMM 与融合 Mega-MoE 上超越先进库（第 5.3、5.4 节）。

**内核自动调优与调度搜索。**经验自动调优器 [4, 62, 73, 84, 87, 89]、张量编译器 [17, 75, 91, 97]、黑盒优化器 [1, 10, 27]，通过硬件计时或周期成本模型，搜索预定义的内核配置。然而，它们的搜索空间没有细粒度 tile 驻留顺序、可变宽度负载均衡、双芯粒放置；即使穷举，也限制了可达到的性能（第 5.3.2 节）。

此外，设备上的短时测量在 boost 时钟下运行，偏好那些在触及 $P_{\mathrm{cap}}$ 后会变慢的调度；稳态硬件计时则需要每个候选数秒。Joule 将内核配置与 tile 调度一同作为参数化设计空间，配合通过整数规划合成调度的 CPU 侧调度器，以及用功耗墙成本模型给候选排序的内核选择步骤，无需 GPU 调优运行即可获得更高速度。

## 8 结论

达到功耗墙时，内核运行时间由能耗支配。我们提出 Joule，通过能耗—频率建模与功率感知性能上限，指导超越延迟隐藏的宽 tile 异步内核及功率感知调度。在 60 个稠密层形状上，相比穷举选择的 cuBLAS 算法，我们的设计在 B200、H100 NVL、RTX PRO 6000 上分别取得 4.94%、6.64%、2.12% 的几何平均加速。同样的原则也使八块 B200 上的融合 Mega-MoE，相比采用芯粒本地专家权重的上游内核，加速 2.60%–5.17%。

我们计划开源 Joule，支持研究社区，并推动功耗墙感知内核设计与调度。

## 致谢

生成式 AI 工具被用于辅助写作和图像准备。作者审阅了全部内容，并对其承担完全责任。


## References

[1] Takuya Akiba, Shotaro Sano, Toshihiko Yanase, Takeru Ohta, and Masanori

Koyama. 2019. Optuna: A Next-Generation Hyperparameter Optimization Frame-
work. In Proceedings of the 25th ACM SIGKDD International Conference on Knowl-
edge Discovery & Data Mining (KDD). 2623–2631. doi:10.1145/3292500.3330701
[2] Hussam Al Daas, Grey Ballard, Laura Grigori, Suraj Kumar, and Kathryn Rouse.

2022. Brief Announcement: Tight Memory-Independent Parallel Matrix Mul-
tiplication Communication Lower Bounds. In Proceedings of the 34th ACM
Symposium on Parallelism in Algorithms and Architectures (SPAA). 445–448.
doi:10.1145/3490148.3538552
[3] Alibaba Group. 2026. Alibaba Unveils Qwen3.8-Max: Its Largest and Most

Capable Flagship Model to Date. https://www.alibabagroup.com/document-
2021044032125272064.
[4] Jason Ansel, Shoaib Kamil, Kalyan Veeramachaneni, Jonathan Ragan-Kelley,

Jeffrey Bosboom, Una-May O’Reilly, and Saman Amarasinghe. 2014. OpenTuner:
An Extensible Framework for Program Autotuning. In Proceedings of the 23rd
International Conference on Parallel Architectures and Compilation (PACT). 303–
316. doi:10.1145/2628071.2628092
[5] Akhil Arunkumar, Evgeny Bolotin, Benjamin Cho, Ugljesa Milic, Eiman Ebrahimi,

Oreste Villa, Aamer Jaleel, Carole-Jean Wu, and David Nellans. 2017. MCM-GPU:
Multi-Chip-Module GPUs for Continued Performance Scalability. In Proceedings
of the 44th Annual International Symposium on Computer Architecture (ISCA).
[6] Akhil Arunkumar, Evgeny Bolotin, David Nellans, and Carole-Jean Wu. 2019.

Understanding the Future of Energy Efficiency in Multi-Module GPUs. In IEEE
International Symposium on High Performance Computer Architecture (HPCA).
[7] Ali Bakhoda, George L. Yuan, Wilson W. L. Fung, Henry Wong, and Tor M.

Aamodt. 2009. Analyzing CUDA Workloads Using a Detailed GPU Simulator. In
IEEE International Symposium on Performance Analysis of Systems and Software
(ISPASS). 163–174. doi:10.1109/ISPASS.2009.4919648
[8] Grey Ballard, James Demmel, Olga Holtz, and Oded Schwartz. 2011. Minimizing

Communication in Numerical Linear Algebra. SIAM J. Matrix Anal. Appl. 32, 3
(2011), 866–901. doi:10.1137/090769156
[9] Olivier Beaumont, Vincent Boudet, Fabrice Rastello, and Yves Robert. 2002.

Partitioning a Square into Rectangles: NP-Completeness and Approximation
Algorithms. Algorithmica 34, 3 (2002), 217–239.
[10] James Bergstra, Rémi Bardenet, Yoshua Bengio, and Balázs Kégl. 2011. Algorithms

for Hyper-Parameter Optimization. In Advances in Neural Information Processing
Systems (NeurIPS), Vol. 24.
[11] Christin David Bose, Cesar Avalos Baddouh, Junrui Pan, and Timothy G.

Rogers. 2026.
When and Why to Use TMA: A Workload-Grounded Char-
acterization of Tensor Memory Acceleration on NVIDIA Hopper GPUs. In
IEEE International Symposium on Workload Characterization (IISWC). 351–362.
doi:10.1109/IISWC71020.2026.00039
[12] Richard P. Brent. 1973. Algorithms for Minimization without Derivatives. Prentice-

Hall, Englewood Cliffs, NJ.
[13] Martin Burtscher, Ivan Zecena, and Ziliang Zong. 2014. Measuring GPU Power

with the K20 Built-in Sensor. In Proceedings of the Workshop on General Purpose
Processing Using GPUs (GPGPU). 28–36. doi:10.1145/2576779.2576783
[14] Anantha P. Chandrakasan, Samuel Sheng, and Robert W. Brodersen. 1992. Low-

Power CMOS Digital Design. IEEE Journal of Solid-State Circuits 27, 4 (1992),
473–484. doi:10.1109/4.126534
[15] Li-Wen Chang, Wenlei Bao, Qi Hou, Chengquan Jiang, Ningxin Zheng, Yinmin

Zhong, Xuanrun Zhang, Zuquan Song, Chengji Yao, Ziheng Jiang, Haibin Lin,
Xin Jin, and Xin Liu. 2024. FLUX: Fast Software-based Communication Overlap
On GPUs Through Kernel Fusion. arXiv:2406.06858.
[16] Kimbo Chen and Dylan Patel. 2026. Dissecting Nvidia Blackwell – Tensor Cores,

PTX Instructions, SASS, Floorsweep, Yield. SemiAnalysis, https://newsletter.
semianalysis.com/p/dissecting-nvidia-blackwell-tensor.
[17] Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Haichen

Shen, Meghan Cowan, Leyuan Wang, Yuwei Hu, Luis Ceze, Carlos Guestrin,
and Arvind Krishnamurthy. 2018. TVM: An Automated End-to-End Optimizing
Compiler for Deep Learning. In 13th USENIX Symposium on Operating Systems
Design and Implementation (OSDI). 578–594.
[18] Tianqi Chen, Lianmin Zheng, Eddie Yan, Ziheng Jiang, Thierry Moreau, Luis

Ceze, Carlos Guestrin, and Arvind Krishnamurthy. 2018. Learning to Optimize

Tensor Programs. In Advances in Neural Information Processing Systems (NeurIPS),
Vol. 31.
[19] Xinhao Cheng, Zhihao Zhang, Yu Zhou, Jianan Ji, Jinchen Jiang, Zepeng Zhao,

Ziruo Xiao, Zihao Ye, Yingyi Huang, Ruihang Lai, Hongyi Jin, Bohan Hou, Mengdi
Wu, Yixin Dong, Anthony Yip, Zihao Ye, Songting Wang, Wenqin Yang, Xupeng
Miao, Tianqi Chen, and Zhihao Jia. 2026. MPK: A Compiler and Runtime for
Mega-Kernelizing Tensor Programs. In 20th USENIX Symposium on Operating
Systems Design and Implementation (OSDI). 1909–1926. arXiv:2512.22219.
[20] Jee Whan Choi, Daniel Bedard, Robert Fowler, and Richard Vuduc. 2013. A

Roofline Model of Energy. In IEEE International Symposium on Parallel and
Distributed Processing (IPDPS). 661–672. doi:10.1109/IPDPS.2013.77
[21] Sangjin Choi, Inhoe Koo, Jeongseob Ahn, Myeongjae Jeon, and Youngjin Kwon.

2023. EnvPipe: Performance-Preserving DNN Training Framework for Saving
Energy. In USENIX Annual Technical Conference (ATC).
[22] Euijun Chung and Hyesoon Kim. 2026. A Fast Locality Simulator for GEMM

Design-Space Exploration on Multi-Chiplet GPUs. arXiv:2606.11716.
[23] Jae-Won Chung, Yile Gu, Insu Jang, Luoxi Meng, Nikhil Bansal, and Mosharaf

Chowdhury. 2024. Reducing Energy Bloat in Large Model Training. In Proceedings
of the ACM SIGOPS 30th Symposium on Operating Systems Principles (SOSP). 144–
159. doi:10.1145/3694715.3695970
[24] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022.

FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.
In Advances in Neural Information Processing Systems (NeurIPS), Vol. 35. 16344–
16359.
[25] Dao-AILab. 2026. QuACK: A Quirky Assortment of CuTe Kernels. https://github.

com/Dao-AILab/quack.
[26] Bita Darvish Rouhani, Ritchie Zhao, Ankit More, Mathew Hall, Alireza Kho-

damoradi, Summer Deng, Dhruv Choudhary, Marius Cornea, Eric Dellinger,
Kristof Denolf, Dusan Stosic, Venmugil Elango, Maximilian Golub, Alexander
Heinecke, Phil James-Roxby, Dharmesh Jani, Gaurav Kolhe, Martin Langhammer,
Ada Li, Levi Melnick, Maral Mesmakhosroshahi, Andres Rodriguez, Michael
Schulte, Rasoul Shafipour, Lei Shao, Michael Siu, Pradeep Dubey, Paulius Mi-
cikevicius, Maxim Naumov, Colin Verrilli, Ralph Wittig, Doug Burger, and Eric
Chung. 2023. Microscaling Data Formats for Deep Learning. arXiv:2310.10537.
[27] Kalyanmoy Deb, Amrit Pratap, Sameer Agarwal, and T. Meyarivan. 2002. A Fast

and Elitist Multiobjective Genetic Algorithm: NSGA-II. IEEE Transactions on
Evolutionary Computation 6, 2 (2002), 182–197. doi:10.1109/4235.996017
[28] DeepSeek-AI. 2025. DeepGEMM: Clean and Efficient FP8 GEMM Kernels with

Fine-Grained Scaling. https://github.com/deepseek-ai/DeepGEMM.
[29] DeepSeek-AI. 2026. DeepSeek-V4: Towards Highly Efficient Million-Token Con-

text Intelligence. arXiv:2606.19348.
[30] Xiaoze Fan, Jianhao Wang, Weihao Cui, Han Zhao, Zhuobin Huang, Yangjie Zhou,

Yuxian Qiu, Shixuan Sun, Bingsheng He, Quan Chen, and Minyi Guo. 2026. Dis-
secting How Die Scaling Breaks GPU Fine-grained Scheduling. arXiv:2609.24270.
[31] Matteo Frigo and Steven G. Johnson. 2005. The Design and Implementation of

FFTW3. Proc. IEEE 93, 2 (2005), 216–231. doi:10.1109/JPROC.2004.840301
[32] Trevor Gale, Deepak Narayanan, Cliff Young, and Matei Zaharia. 2023.

MegaBlocks: Efficient Sparse Training with Mixture-of-Experts. In Proceedings
of Machine Learning and Systems (MLSys), Vol. 5. 288–304.
[33] G. H. Golub and V. Pereyra. 1973. The Differentiation of Pseudo-Inverses and

Nonlinear Least Squares Problems Whose Variables Separate. SIAM J. Numer.
Anal. 10, 2 (1973), 413–432.
[34] Kazushige Goto and Robert A. van de Geijn. 2008. Anatomy of High-Performance

Matrix Multiplication. ACM Trans. Math. Software 34, 3 (2008), 1–25. doi:10.1145/
1356052.1356053
[35] Theo Gregersen, Pratyush Patel, and Esha Choukse. 2024. Input-Dependent

Power Usage in GPUs. In SC24-W: Workshops of the International Conference
for High Performance Computing, Networking, Storage and Analysis (Sustainable
Supercomputing).
[36] João Guerreiro, Aleksandar Ilic, Nuno Roma, and Pedro Tomás. 2019. Modeling

and Decoupling the GPU Power Consumption for Cross-Domain DVFS. IEEE
Transactions on Parallel and Distributed Systems 30, 11 (2019).
[37] Horace He. 2024.
Strangely, Matrix Multiplications on GPUs Run Faster
When Given “Predictable” Data! https://www.thonking.ai/p/strangely-matrix-
multiplications.
[38] Arthur E. Hoerl and Robert W. Kennard. 1970.
Ridge Regression: Biased
Estimation for Nonorthogonal Problems. Technometrics 12, 1 (1970), 55–67.
doi:10.1080/00401706.1970.10488634
[39] Jia-Wei Hong and H. T. Kung. 1981. I/O Complexity: The Red-Blue Pebble Game.

In Proceedings of the 13th Annual ACM Symposium on Theory of Computing
(STOC). 326–333.
[40] Sunpyo Hong and Hyesoon Kim. 2009. An Analytical Model for a GPU Architec-

ture with Memory-level and Thread-level Parallelism Awareness. In Proceedings
of the 36th Annual International Symposium on Computer Architecture (ISCA).
[41] Sunpyo Hong and Hyesoon Kim. 2010. An Integrated GPU Power and Perfor-

mance Model. In Proceedings of the 37th Annual International Symposium on
Computer Architecture (ISCA).

[42] William Hu, Drew Wadsworth, Sean Siddens, Stanley Winata, Daniel Y. Fu,

Ryann Swann, Muhammad Osama, Christopher Ré, and Simran Arora. 2025.
HipKittens: Fast and Furious AMD Kernels. arXiv:2511.08083.
[43] Jen-Cheng Huang, Joo Hwan Lee, Hyesoon Kim, and Hsien-Hsin S. Lee. 2014.

GPUMech: GPU Performance Modeling Technique Based on Interval Analysis. In
Proceedings of the 47th IEEE/ACM International Symposium on Microarchitecture
(MICRO).
[44] Q. Huangfu and J. A. J. Hall. 2018. Parallelizing the Dual Revised Simplex

Method. Mathematical Programming Computation 10, 1 (2018), 119–142. doi:10.
1007/s12532-017-0130-5
[45] Aleksandar Ilic, Frederico Pratas, and Leonel Sousa. 2017. Beyond the Roofline:

Cache-Aware Power and Energy-Efficiency Modeling for Multi-Cores. IEEE
Trans. Comput. 66, 1 (2017), 52–58.
[46] Dror Irony, Sivan Toledo, and Alexander Tiskin. 2004. Communication Lower

Bounds for Distributed-Memory Matrix Multiplication. J. Parallel and Distrib.
Comput. 64, 9 (2004), 1017–1026.
[47] Vijay Kandiah, Scott Peverelle, Mahmoud Khairy, Junrui Pan, Amogh Manjunath,

Timothy G. Rogers, Tor M. Aamodt, and Nikos Hardavellas. 2021. AccelWattch:
A Power Modeling Framework for Modern GPUs. In Proceedings of the 54th
IEEE/ACM International Symposium on Microarchitecture (MICRO).
[48] Mahmoud Khairy, Zhesheng Shen, Tor M. Aamodt, and Timothy G. Rogers. 2020.

Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling. In
Proceedings of the 47th Annual International Symposium on Computer Architecture
(ISCA).
[49] Michael Jaemin Kim, DoeHyun Yoon, Jovan Stojkovic, Gefei Zuo, JongBin Lim,

Harsha Jagannati, Zhan Shu, and Shobhit Kanaujia. 2026. Power Roofline. https:
//jovans2.github.io/files/Power_Roofline_MICRO.pdf.
[50] Supun Kuruppu, Pranav Dangi, Wei Li, Zhenyu Bai, and Tulika Mitra. 2026.

Demystifying the Impact of Physical Non-Idealities on Kernel Performance.
arXiv:2610.37466.
[51] Chester Lam. 2025.
Nvidia’s B200: Keeping the CUDA Juggernaut Rolling.
Chips and Cheese, https://chipsandcheese.com/p/nvidias-b200-keeping-the-
cuda-juggernaut.
[52] Charles L. Lawson and Richard J. Hanson. 1995. Solving Least Squares Problems.

Classics in Applied Mathematics, Vol. 15. Society for Industrial and Applied
Mathematics. doi:10.1137/1.9781611971217
[53] Jounghoo Lee, Yeonan Ha, Suhyun Lee, Jinyoung Woo, Jinho Lee, Hanhwi

Jang, and Youngsok Kim. 2022.
GCoM: A Detailed GPU Core Model for
Accurate Analytical Modeling of Modern GPUs. In Proceedings of the 49th
Annual International Symposium on Computer Architecture (ISCA). 424–436.
doi:10.1145/3470496.3527384
[54] Kyungmi Lee, Zhiye Song, Eun Kyung Lee, Xin Zhang, Tamar Eilam, and Anan-

tha P. Chandrakasan. 2026. EnergAIzer: Fast and Accurate GPU Power Estimation
Framework for AI Workloads. In IEEE International Symposium on Performance
Analysis of Systems and Software (ISPASS). 435–447. doi:10.1109/ISPASS69572.
2026.00049
[55] Seonho Lee, Amar Phanishayee, and Divya Mahajan. 2025. Forecasting GPU

Performance for Deep Learning Training and Inference. In Proceedings of the
30th ACM International Conference on Architectural Support for Programming Lan-
guages and Operating Systems (ASPLOS). 493–508. doi:10.1145/3669940.3707265
[56] Jingwen Leng, Tayler Hetherington, Ahmed ElTantawy, Syed Gilani, Nam Sung

Kim, Tor M. Aamodt, and Vijay Janapa Reddi. 2013. GPUWattch: Enabling
Energy Optimizations in GPGPUs. In Proceedings of the 40th Annual International
Symposium on Computer Architecture (ISCA).
[57] Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Hongyuan Liu, Qiang Wang, and

Xiaowen Chu. 2026. Dissecting the NVIDIA Hopper Architecture through Mi-
crobenchmarking and Multiple Level Analysis. ACM Transactions on Computer
Systems (2026). doi:10.1145/3856813
[58] Paulius Micikevicius, Dusan Stosic, Neil Burgess, Marius Cornea, Pradeep Dubey,

Richard Grisenthwaite, Sangwon Ha, Alexander Heinecke, Patrick Judd, John
Kamalu, Naveen Mellempudi, Stuart Oberman, Mohammad Shoeybi, Michael
Siu, and Hao Wu. 2022. FP8 Formats for Deep Learning. arXiv:2209.05433.
[59] Ugljesa Milic, Oreste Villa, Evgeny Bolotin, Akhil Arunkumar, Eiman Ebrahimi,

Aamer Jaleel, Alex Ramirez, and David Nellans. 2017. Beyond the Socket: NUMA-
Aware GPUs. In Proceedings of the 50th Annual IEEE/ACM International Sympo-

sium on Microarchitecture (MICRO). 123–135. doi:10.1145/3123939.3124534
[60] Zhiwen Mo, Yu Cheng, Lei Wang, Zhengju Tang, Lei Xu, Guoyu Li, Yuqi Dong,

Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, Luo Mai, Zhi Yang, Wayne Luk,
and Hongxiang Fan. 2026. TileSight: A First-Principles Tile-Centric Analytical
GPU Performance Model from Cores to Clusters. arXiv:2607.22432.
[61] Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley,

Mostofa Patwary, Vijay Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti, Julie
Bernauer, Bryan Catanzaro, Amar Phanishayee, and Matei Zaharia. 2021. Efficient
Large-Scale Language Model Training on GPU Clusters Using Megatron-LM.
In Proceedings of the International Conference for High Performance Computing,
Networking, Storage and Analysis (SC). 1–15. doi:10.1145/3458817.3476209
[62] Cedric Nugteren and Valeriu Codreanu. 2015.
CLTune: A Generic Auto-
Tuner for OpenCL Kernels. In IEEE 9th International Symposium on Embedded

Multicore/Many-core Systems-on-Chip (MCSoC). 195–202. doi:10.1109/MCSoC.
2015.10
[63] NVIDIA. 2026. cuBLAS Library Documentation. https://docs.nvidia.com/cuda/

cublas/.
[64] NVIDIA. 2026. CUDA Programming Guide: Locality Domains. https://docs.nvidia.

com/cuda/cuda-programming-guide/04-special-topics/locality-domains.html.
[65] NVIDIA. 2026.
CUTLASS: CUDA Templates and Python DSLs for High-
Performance Linear Algebra. https://github.com/NVIDIA/cutlass.
[66] NVIDIA. 2026. Nsight Compute Profiling Guide. https://docs.nvidia.com/nsight-

compute/ProfilingGuide/index.html.
[67] Auguste Olivry, Julien Langou, Louis-Noël Pouchet, P. Sadayappan, and Fabrice

Rastello. 2020. Automated Derivation of Parametric Data Movement Lower
Bounds for Affine Programs. In Proceedings of the 41st ACM SIGPLAN Conference
on Programming Language Design and Implementation (PLDI). 808–822. doi:10.
1145/3385412.3385989
[68] Junrui Pan, Weili An, Cesar Avalos Baddouh, Christin David Bose, Ni Kang,

Aaron Barnes, Ahmad Alawneh, Fangjia Shen, Yechen Liu, Anusuya Nallathambi,
Atthin Chandrashekar, and Timothy G. Rogers. 2026. Architecting the Next
Generation of Asynchronous, Distributed GPUs for the AI Era. arXiv:2608.22602.
[69] Pratyush Patel, Esha Choukse, Chaojie Zhang, Íñigo Goiri, Brijesh Warrier,

Nithish Mahalingam, and Ricardo Bianchini. 2024. Characterizing Power Man-
agement Opportunities for LLMs in the Cloud. In Proceedings of the 29th ACM
International Conference on Architectural Support for Programming Languages
and Operating Systems (ASPLOS). 207–222. doi:10.1145/3620666.3651329
[70] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed

Maleki, and Ricardo Bianchini. 2024. Splitwise: Efficient Generative LLM In-
ference Using Phase Splitting. In Proceedings of the 51st Annual International
Symposium on Computer Architecture (ISCA).
[71] PyTorch. 2024. Deep Dive on CUTLASS Ping-Pong GEMM Kernel. PyTorch

Blog, https://pytorch.org/blog/cutlass-ping-pong-gemm-kernel/.
[72] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang,

Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. 2020. Exploring the
Limits of Transfer Learning with a Unified Text-to-Text Transformer. Journal of
Machine Learning Research 21, 140 (2020), 1–67.
[73] Richard Schoonhoven, Bram Veenboer, Ben van Werkhoven, and K. Joost Baten-

burg. 2022. Going Green: Optimizing GPUs for Energy Efficiency through
Model-Steered Auto-Tuning. In IEEE/ACM International Workshop on Perfor-
mance Modeling, Benchmarking and Simulation of High Performance Computer
Systems (PMBS).
[74] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri

Dao. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and
Low-precision. In Advances in Neural Information Processing Systems (NeurIPS).
[75] Junru Shao, Xiyou Zhou, Siyuan Feng, Bohan Hou, Ruihang Lai, Hongyi Jin,

Wuwei Lin, Masahiro Masuda, Cody Hao Yu, and Tianqi Chen. 2022. Tensor
Program Optimization with Probabilistic Programs. In Advances in Neural Infor-
mation Processing Systems (NeurIPS), Vol. 35. 35783–35796.
[76] Tyler Michael Smith, Bradley Lowery, Julien Langou, and Robert A. van de Geijn.

2017. A Tight I/O Lower Bound for Matrix Multiplication. arXiv:1702.02017.
[77] Benjamin Spector, Jordan Juravsky, Stuart Sul, Owen Dugan, Dylan Lim, Dan

Fu, Simran Arora, and Chris Ré. 2025. Look Ma, No Bubbles! Designing a Low-
Latency Megakernel for Llama-1B. Hazy Research blog, https://hazyresearch.
stanford.edu/blog/2025-05-27-no-bubbles.
[78] Benjamin F. Spector, Simran Arora, Aaryan Singhal, Arjun Parthasarathy,

Daniel Y. Fu, and Christopher Ré. 2025. ThunderKittens: Simple, Fast, and
Adorable Kernels. In International Conference on Learning Representations (ICLR).
2097–2130.
[79] Philip B. Stark and Robert L. Parker. 1995. Bounded-Variable Least-Squares: An

Algorithm and Applications. Computational Statistics 10 (1995), 129–141.
[80] Jovan Stojkovic, Chaojie Zhang, Íñigo Goiri, Josep Torrellas, and Esha Choukse.

2025. DynamoLLM: Designing LLM Inference Clusters for Performance and En-
ergy Efficiency. In IEEE International Symposium on High Performance Computer
Architecture (HPCA). 1348–1362. doi:10.1109/HPCA61900.2025.00102
[81] Bo Su, Junli Gu, Li Shen, Wei Huang, Joseph L. Greathouse, and Zhiying Wang.

2014. PPEP: Online Performance, Power, and Energy Prediction Framework
and DVFS Space Exploration. In Proceedings of the 47th IEEE/ACM International
Symposium on Microarchitecture (MICRO). 445–457.
[82] Yifan Sun, Trinayan Baruah, Saiful A. Mojumder, Shi Dong, Xiang Gong,

Shane Treadway, Yuhui Bao, Spencer Hance, Carter McCardwell, Vincent
Zhao, Harrison Barclay, Amir Kavyan Ziabari, Zhongliang Chen, Rafael Ubal,
José L. Abellán, John Kim, Ajay Joshi, and David Kaeli. 2019. MGPUSim: En-
abling Multi-GPU Performance Modeling and Optimization. In Proceedings of
the 46th International Symposium on Computer Architecture (ISCA). 197–209.
doi:10.1145/3307650.3322230
[83] H. Theil and A. S. Goldberger. 1961. On Pure and Mixed Statistical Estimation in

Economics. International Economic Review 2, 1 (1961), 65–78.
[84] Philippe Tillet, H. T. Kung, and David Cox. 2019. Triton: An Intermediate Lan-

guage and Compiler for Tiled Neural Network Computations. In Proceedings of

the 3rd ACM SIGPLAN International Workshop on Machine Learning and Program-
ming Languages (MAPL). 10–19. doi:10.1145/3315508.3329973
[85] Stanimire Tomov, Jack Dongarra, and Marc Baboulin. 2010. Towards Dense

Linear Algebra for Hybrid GPU Accelerated Manycore Systems. Parallel Comput.
36, 5–6 (2010), 232–240. doi:10.1016/j.parco.2009.12.005
[86] Brandon Tran, Matthias Maiterth, Woong Shin, Matthew D. Sinclair, and Shiv-

aram Venkataraman. 2026. Wattchmen: Watching the Wattchers – High Fidelity,
Flexible GPU Energy Modeling. In Proceedings of the 40th ACM International
Conference on Supercomputing (ICS). 145–160. doi:10.1145/3797905.3800514
[87] Ben van Werkhoven. 2019. Kernel Tuner: A Search-Optimizing GPU Code Auto-

Tuner. Future Generation Computer Systems 90 (2019), 347–358. doi:10.1016/j.

future.2018.08.004
[88] Field G. Van Zee and Robert A. van de Geijn. 2015. BLIS: A Framework for

Rapidly Instantiating BLAS Functionality. ACM Trans. Math. Software 41, 3
(2015), 1–33. doi:10.1145/2764454
[89] R. Clint Whaley, Antoine Petitet, and Jack J. Dongarra. 2001. Automated Empirical

Optimizations of Software and the ATLAS Project. Parallel Comput. 27, 1–2 (2001),
3–35. doi:10.1016/S0167-8191(00)00087-9
[90] Samuel Williams, Andrew Waterman, and David Patterson. 2009. Roofline: An

Insightful Visual Performance Model for Multicore Architectures. Commun.
ACM 52, 4 (2009), 65–76.
[91] Mengdi Wu, Xinhao Cheng, Shengyu Liu, Chunan Shi, Jianan Ji, Man Kit Ao,

Praveen Velliengiri, Xupeng Miao, Oded Padon, and Zhihao Jia. 2025. Mirage: A
Multi-Level Superoptimizer for Tensor Programs. In 19th USENIX Symposium on
Operating Systems Design and Implementation (OSDI). 21–38.
[92] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng,

Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng
Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong
Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou,
Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao
Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui
Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin,
Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su,
Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui,
Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. 2025. Qwen3 Technical Report.
arXiv:2505.09388.
[93] Zeyu Yang, Karel Adamek, and Wesley Armour. 2024. Accurate and Convenient

Energy Measurements for GPUs: A Detailed Study of NVIDIA GPU’s Built-In
Power Sensor. In Proceedings of the International Conference for High Performance
Computing, Networking, Storage and Analysis (SC). 1–17. doi:10.1109/SC41406.
2024.00028
[94] Jie You, Jae-Won Chung, and Mosharaf Chowdhury. 2023. Zeus: Understand-

ing and Optimizing GPU Energy Consumption of DNN Training. In USENIX
Symposium on Networked Systems Design and Implementation (NSDI).
[95] Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, and

Tri Dao. 2026. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for
Asymmetric Hardware Scaling. arXiv:2603.05451.
[96] Dan Zhao, Siddharth Samsi, Joseph McDonald, Baolin Li, David Bestor, Michael

Jones, Devesh Tiwari, and Vijay Gadepally. 2023. Sustainable Supercomputing for
AI: GPU Power Capping at HPC Scale. In Proceedings of the 2023 ACM Symposium
on Cloud Computing (SoCC). 588–596. doi:10.1145/3620678.3624793
[97] Lianmin Zheng, Chengfan Jia, Minmin Sun, Zhao Wu, Cody Hao Yu, Ameer

Haj-Ali, Yida Wang, Jun Yang, Danyang Zhuo, Koushik Sen, Joseph E. Gonzalez,
and Ion Stoica. 2020. Ansor: Generating High-Performance Tensor Programs
for Deep Learning. In 14th USENIX Symposium on Operating Systems Design and
Implementation (OSDI). 863–879.
