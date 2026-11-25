# Ten-Four: An Open-Source Fused Dot Product Unit for Mixed-Precision GPGPU Tensor Cores — arXiv v4 原文翻译

# Ten-Four：面向混合精度 GPGPU Tensor Core 的开源融合点积单元

Nikhil Rout 加利福尼亚大学洛杉矶分校 美国加利福尼亚州洛杉矶 nikhilrout97@ucla.edu

Blaise Tine 加利福尼亚大学洛杉矶分校 美国加利福尼亚州洛杉矶 blaisetine@cs.ucla.edu

## 摘要

高效的混合精度 MMA 运算对于加速 GPGPU 上的深度学习工作负载至关重要。然而，现有开源 GPGPU Tensor Core 依赖分立的算术单元，导致延迟高、舍入误差累积以及资源利用率低。为应对这些挑战，我们提出了 Ten-Four，这是一种可配置的混合精度融合点积（FEDP）单元微架构，作为开源 RISC-V Vortex GPGPU 的 Tensor Core Unit 扩展的一部分实现。它支持 TF32、FP16、BF16、FP8、BF8、INT8 和 INT4 低精度乘法以及 FP32/INT32 累加，原生支持 OCP 微缩放（MX），并通过稀疏通道时钟门控降低动态功耗，同时达到与 NVIDIA Tensor Core 一致的数值精度。Ten-Four 在 AMD Alveo U55C FPGA 上以 300 MHz 运行时实现了 4 个周期的延迟，相较于 Berkeley HardFloat 和 FPnew，实现了 2.7×–7.9× 的加速，面积开销则不到其 60%。我们进一步通过构建 LNSF4 原型展示了其格式可扩展性；LNSF4 是一种 NVFP4 变体，在达到与 NVFP4 相当的困惑度的同时，LUT 用量减少了 6.7%，动态功耗降低了 11.1%。

## CCS 概念

• 计算机系统组成 → 并行体系结构；• 硬件 → 算术与数据通路电路；可重构逻辑与 FPGA。

## 关键词

融合点积, GPGPU 微架构, 微缩放, 混合精度, 稀疏性, Tensor Core

## 1 引言

随着深度学习工作负载的规模持续扩大、应用日益普及，通用矩阵乘法（GEMM）因其在模型执行中的主导地位，已成为 GPU 设计者重点加速的对象。例如，对 NVIDIA B200 GPU 上 Llama 3.1 8B 的性能剖析表明，超过 80% 的运行时间用于执行某种形式的 GEMM [79]。为缓解这一瓶颈，GPU 厂商引入了专注于吞吐量的专用矩阵引擎，例如 NVIDIA Tensor Core [59] 和 AMD Matrix Core [7]，分别用于执行专门的 Warp-Matrix-Multiply-Accumulate（WMMA）和 Matrix-Fused-Multiply-Add（MFMA）指令。

针对这些指令的微基准测试揭示了底层硬件的关键微架构细节 [1, 34–36, 47, 48, 70, 78]。Tensor Core 直接从 SIMT 子核的寄存器堆接收输入子矩阵 A、B 和 C，执行一次 MxNxK MMA，并将结果子矩阵 D 写回寄存器堆，其工作方式与并置的整数 ALU、FPU 和 LSU SIMD 通道非常相似。为在保持数值稳定性的同时最大限度地提高吞吐量，乘数 A 和 B 使用较低精度的格式（例如

![](images/87bb23567e944bdd19c5fc87967be61a945dfe178d82107bb7b5434c1008e70a.jpg)  
图 1：配备基于 Ten-Four FEDP 微架构的 Tensor Core 单元扩展的 Vortex GPGPU SIMT 子核

FP16/INT8），而加数 C 和结果 D 则采用更高精度的格式（FP32/INT32）。这些 MMA 运算通过避免存储中间结果，显著降低了功耗和内存流量。这使得在相同芯片面积内实现更高的计算密度成为可能，并改善了数据中心 GPU 中日益关键的吞吐量/mm<sup>2</sup> 和吞吐量/瓦指标。

尽管近年来商用 GPU 中的 Tensor Core 取得了显著进展（NVIDIA FP16 Tensor Core 的 FLOPS 从 Volta 代到 Hopper 代增长了八倍 [63]），开源 GPGPU 设计领域却仍然落后，其原型设计不够优化，所提供的吞吐量有限。随着 Ampere 代开始引入 2:4 结构化稀疏性 [54, 61]，以及 NVIDIA Blackwell [64] 和 AMD CDNA 4 [9] 架构开始原生支持 OCP Microscaling（MX）格式的硬件加速 [66, 72]，这一差距进一步扩大。这主要是因为开源设计依赖独立的浮点运算单元库，导致延迟较高、舍入误差累积以及资源利用率低下。例如，Ventus GPGPU Tensor Core [42, 43] 和 Virgo 集群级脉动阵列矩阵单元 [40] 均使用 Berkeley HardFloat [30] 库中的独立算术模块构建。

为解决开源 GPGPU 设计领域缺乏高性能 Tensor Core 实现的问题，我们提出了 Ten-Four，这是一种新型可配置混合精度融合点积（FEDP）单元微架构，作为 RISC-V Vortex GPGPU [81] 的 Tensor Core 单元（TCU）扩展的一部分开发。Vortex 在多个粒度层级（核心、发射宽度、warp、线程）上的可配置性及其成熟的运行时生态，使其成为构建和评估我们设计的理想平台。图 1 展示了在每个 warp 包含 32 个线程的配置下，我们如何采用一个由 FEDP 单元组成的 [8x4] 网格，在 Vortex GPGPU SIMT 子核内构成一个 TCU。

表 1：现有浮点运算库与融合点积设计的比较

<table><tr><td rowspan="2">设计</td><td rowspan="2">开源</td><td colspan="6">支持的输入格式</td><td rowspan="2">可配置</td><td rowspan="2">融合整数数据通路</td><td rowspan="2">Microscaling</td><td rowspan="2">稀疏通道时钟门控</td></tr><tr><td>TF32</td><td>FP16</td><td>BF16</td><td>FP8</td><td>BF8</td><td>FP4</td></tr><tr><td>Berkeley HardFloat [30]</td><td>✓</td><td>✕</td><td>✓</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td><td>✓</td><td>✕</td><td>✕</td><td>✕</td></tr><tr><td>FPnew [51]</td><td>✓</td><td>✕</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✕</td><td>✓</td><td>✕</td><td>✕</td><td>✓</td></tr><tr><td>FloPoCo [23]</td><td>✓</td><td>✕</td><td>✓</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td></tr><tr><td>ExSdotp [12]</td><td>✓</td><td>✕</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✕</td><td>✓</td><td>✕</td><td>✕</td><td>✕</td></tr><tr><td>MXDOTP [33]</td><td>✓</td><td>✕</td><td>✕</td><td>✕</td><td>✓</td><td>✓</td><td>✕</td><td>✕</td><td>✕</td><td>✓</td><td>✕</td></tr><tr><td>Desrentes 等人 [25]</td><td>✓</td><td>✕</td><td>✕</td><td>✕</td><td>✓</td><td>✓</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td></tr><tr><td>Lutz 等人 [49, 50]</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td><td>✓</td><td>✓</td><td>✕</td><td>✕</td><td>✕</td><td>✓</td><td>✕</td></tr><tr><td>Cuyckens 等人 [19]</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td><td>✓</td><td>✓</td><td>✓</td><td>✕</td><td>✓</td><td>✓</td><td>✕</td></tr><tr><td>Ten-Four（本工作）</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td></tr></table>

据我们所知，这是首项弥合专用融合点积实现与 SoftGPU Tensor Core 原型之间差距的重要开源工作。我们的主要贡献可概括如下：

• 我们提出了一种可配置的 4 周期融合点积（FEDP）流水线，作为 Vortex TCU 的组成部分，支持 FP16、BF16、TF32、FP8(E4M3)、BF8(E5M2) 和 FP4 低精度乘法，并采用更高精度的 FP32 累加。

• 我们通过一种新颖的加数拆分策略融合整数与浮点数据通路，并引入稀疏通道时钟门控，以降低动态功耗，同时仅引入极小的开销并最大限度地复用资源。

• 我们集成了对 OCP Microscaling（MX）格式的支持，同时通过逐通道缩放因子补偿方案保留了加数的提前累加。

• 我们在 AMD Alveo U55C FPGA 上展示了相较于等效的基于 Berkeley HardFloat 和 FPnew 的实现，达到 2.7×-7.9× 的加速比，而面积开销不到其 60%。

• 使用 ASAP7 7nm PDK 进行的 ASIC 综合，在 1.5 GHz $F_{max}$ 下实现了最高 33.8 TFLOPS/mm<sup>2</sup> 的 MXFP8 计算密度。

• 我们实现了 LNSF4 原型，这是一种采用 LNS8 缩放因子的定制 NVFP4 变体，在达到与 NVFP4 相当的困惑度的同时，LUT 数量减少了 6.7%，动态功耗降低了 11.1%。

## 2 背景与动机

## 2.1 Tensor Core 中的 FEDP 计算

Tensor Core WMMA 指令作用于 warp 寄存器，由一个 warp 的全部 32 个线程协同加载和存储子矩阵操作数。可以将其理解为一个 32 位寄存器（例如 R0）在全部 32 个线程中各有一份，总共提供 32 × 32 = 1024 位的操作数容量。由于每个 32 位寄存器可以打包两个 16 位、四个 8 位或八个 4 位元素，因此，假设输入为 FP16，单个 warp 寄存器便可容纳 1024/16=64 个元素，从而形成矩阵 A 的一个 MxK=8x8 分块。然而，由于 FP32 累加将矩阵 C 限制为 1024/32=32 个元素，我们必须设置 N=4，最终得到 8x4x8 的 FP16/FP32 MMA 形状。类似地，对于 FP8 输入，打包密度翻倍使归约维度得以扩展，从而得到 8x4x16 的 FP8/FP32 形状。

因此，Tensor Core 可以实现为一个 MxN 网格，其中每个实例都是一个包含 K 个元素的 FEDP 单元：

$$
D _ {m, n} ^ {F P 3 2} = \sum_ {i = 0} ^ {K - 1} \left(A _ {m, i} ^ {F P 1 6} \times B _ {i, n} ^ {F P 1 6}\right) + C _ {m, n} ^ {F P 3 2}\tag{1}
$$

受 Vortex 的 RISC-V ISA 限制，每个线程最多可以拥有 32 个寄存器。将其分配给 A(8)、B(8) 和 C/D(8) 后，每个 warp 可加载/存储的最大分块为 √︁(8 × 32)=16x16x16。因此，SIMT 子核发射阶段中的微操作定序器必须在 M(2x)、N(4x) 和 K(2x) 维度上迭代使用物理上的 8x4x8 Tensor Core，才能完成一次 WMMA 计算。

## 2.2 现有技术的局限性

2.2.1 浮点库。Berkeley HardFloat [30] 是一个符合 IEEE 754 标准的 HDL 模块库，采用重编码中间表示，支持配置指数和有效数位宽。它已被 Gemmini [28]、Virgo [40]、Ventus [42] 和 Chipyard SoC Framework [10] 等开源加速器项目广泛采用。FPnew [51] 是另一款面向 RISC-V F 扩展支持的参数化可变精度 FPU，支持可配置的格式、流水线深度以及能耗成比例的执行。它已应用于 PULP Platform [71]、Vortex FPU 通道 [81]，以及 Nada 等人的 Tensor Core 原型 [56]。相比之下，FloPoCo [23] 通过可参数化的 VHDL 算子和自动流水线化，专门面向 FPGA 算术电路生成。

2.2.2 专用融合点积设计。多项奠基性工作 [12, 27, 37, 39, 75, 76, 89] 针对由独立算术单元组合而成的点积电路在延迟、舍入和资源利用效率方面的问题展开研究，并引入了共享整数数据通路 [14, 77]、Posit 格式支持 [25, 44]、Microscaling [17, 19, 33, 49] 等特性，以及将这些设计集成到计算集群中的方案 [18, 31, 41, 58, 86]。然而，这些工作仍局限于特定格式或指令集架构。Ten-Four 借鉴这些融合微架构，并将其推广到更广泛、可配置的混合精度 GPGPU Tensor Core 场景中，从而弥补这一不足，其作用类似于相关库之于双操作数 FPU，如表 1 所总结。

2.2.3 FPGA 上的 SoftGPU Tensor Core。与此同时，此前 FPGA 上关于低精度 AI 算术的研究主要局限于面向 minifloat 和 MX 格式的定制 MAC 单元 [4, 13, 21, 24, 55, 67, 74, 84, 88]，以及面向独立数据流加速器的脉动阵列矩阵引擎 [2, 11, 80, 83]。然而，如果不进行重大修改，这些设计就难以直接接入当前迅速发展的 FPGA 开源 SoftGPU 生态系统 [32, 40, 42, 43, 52, 57, 81]。为解决这一问题，Ten-Four 提出了一种基于 FEDP 的可配置 Tensor Core 引擎，提供可调参数，以选择基于 LUT 或 DSP 的 Wallace 树乘法器、参数化流水线深度，并优化 FPGA 逻辑结构上的布线效率。

## 3 Ten-Four 微架构

Ten-Four 是一个使用 SystemVerilog 编写的高性能开源融合点积硬件 IP <sup>1</sup>，用于开发功能丰富的混合精度 GPGPU Tensor Core。

## 3.1 关键算术子模块

混合精度融合内积数据通路需要进行多次多操作数加法。进位保留加法器（CSA）特别适合这一任务，因为它们能够有效地将 N 个 W 位操作数归约为 $\left( \mathrm { W } + \mathrm { l o g } _ { 2 } \mathrm { N } \right)$ 位的和与进位，且不存在进位传播依赖。我们采用递归级联的 4:2 压缩器构建了标准 CSA，并在操作数个数为奇数时按需使用 3:2 压缩器；此外，我们还开发了采用 MOD-4 操作数分组的 CSA，以在需要累加七个或更多操作数时进一步缩短关键路径。最终求和由 Kogge-Stone 加法器（KSA）完成，它通过并行前缀树结构，以牺牲面积效率为代价降低各级扇出，从而获得优于超前进位设计的性能。我们还实现了 Wallace 树乘法器（WTMUL），利用 CSA 高效归约其部分积。我们决定不在设计中引入 Radix-4 Booth 重编码，因为在我们所针对的 4-11 位宽范围内，位对编码带来的开销超过了部分积数量减半所带来的收益。

## 3.2 Ten-Four 混合精度浮点数据通路

根据 SIMT 子核心的配置，Ten-Four 在每个 warp 包含 4/8 或 16/32 个线程时，分别执行四元素或八元素 FEDP。它还可以在编译时配置为选择性地实例化所支持输入格式的任意子集或全部格式，从而根据应用需求减少面积并提高效率。例如，仅使用 FP16、BF16 或 TF32 格式的 LLM 训练工作负载可以通过完全省去低精度格式逻辑而受益。另一方面，边缘设备可能只希望实例化 4 位和 8 位数据类型的电路。Ten-Four 支持在运行时通过源格式信号动态选择输入数据类型。如图 2 所示，完整的 Ten-Four 数据通路包含 4 个流水线阶段：

3.2.1 阶段 1：共享乘法器、差值矩阵与异常处理。Ten-Four 对尾数位宽相近的格式采用分类共享乘法器方案，在格式专用乘法器的短关键路径与 Zhang 等人 [89] 和 Ferrere 等人 [27] 提出的统一子字部分积阵列的面积效率之间取得均衡折中。例如，FP16、BF16 和 TF32 这三种格式的尾数乘法均在一个 11×11 位 WTMUL 中执行。因此，BF16 尾数在进入共享乘法器之前需要在前端进行零扩展，以保持相同的输入操作数位宽。请注意，由于输入在每个 32 位寄存器中以 FP16/BF16 二元组或 FP8/BF8 四元组的形式打包，对于给定的 K 元素点积，我们并行实例化 2×K 条乘法器通道。由于采用这种方式时，每个 32 位寄存器只能打包一个 TF32 操作数，因此对于该输入类型，只有每隔一条的通道有效。相比之下，由于四个 FP8/BF8 元素可以打包在一起，因此它们需要在每条通道内进行一次额外的归约，以保持流水线后续阶段操作数数量的一致性。因此，FP8 (E4M3) 和 BF8 (E5M2) 共用两个

![](images/e71b90d6ac8e6fe7d4434efee56c2ddacd96154b999eb7a019d3c5a8a54a5966.jpg)  
图 2：Ten-Four 融合点积微架构

4×4 位 WTMUL，其乘积随后通过一个 24 位 KSA 求和。通过这种方式，所有格式都统一为原始 E8M25 中间表示，以在后续流水线阶段保持一致性并实现高效的资源利用。

类似地，输入操作数 A 和 B 的指数和，以及各自格式对应的 FP32 偏置转换，按以下公式计算：

$$
C O N V _ {F P 1 6 / F P 3 2} = B I A S _ {F P 3 2} - (2 \times B I A S _ {F P 1 6}) + 1\tag{2}
$$

$$
E X P _ {F P 3 2} = E X P _ {A} + E X P _ {B} + C O N V _ {F P 1 6 / F P 3 2}\tag{3}
$$

这些指数和被送入最大指数识别电路的第一部分，该电路扩展了 Sohn 等人基于减法器的比较器架构 [76]，以支持任意数量的 $N$ 个操作数。首先，并行计算所有 $\left( N - 1 \right) \times \left( N - 1 \right)$ 个成对指数差值，形成差值矩阵。每个减法器结果的符号位表示其操作数对的相对大小。为降低面积开销，我们利用对称性，仅计算上三角部分，并通过对符号位取反来推导下三角部分。随后，通过归约 AND 和 NOR 逻辑从符号矩阵中提取最大指数的索引，并将其作为独热编码掩码传递到下一阶段。

此外，符合 IEEE-754 标准的异常处理与指数和尾数处理并行执行。对于每个乘积，我们检测 NaN 输入以及无穷大乘以零的情况，以识别乘法异常。加法异常则通过识别点积元素和加数中符号相反的无穷大来检测。这样，在第一个阶段就提前生成了最终结果的符号、NaN 和无穷大标志。

3.2.2 阶段 2：最大指数、移位量与有效数对齐。本阶段通过对上一阶段的独热编码掩码执行归约 OR，完成最大指数识别。随后，通过复用差值矩阵并在必要时对数值取负来推导移位量；与传统的归约树比较器相比，这种方式以 $O ( N ^ { 2 } )$ 的面积开销实现了接近 $O(1)$ 的关键路径复杂度（实际中，在较大的 $N$ 下受到扇出的限制）。最后，使用计算出的移位量对齐有效数乘积，并保留两个额外的对齐位，以及由移出位生成的每通道粘滞位，以保持精度。

3.2.3 阶段 3：累加。朴素的点积实现在完成点积求和之后，才单独累加加数“C”，这需要额外的双操作数对齐、规格化和舍入操作，从而同时增加舍入误差与关键路径延迟。相比之下，我们的设计从第一个流水线阶段就将加数处理集成其中，使 C 的指数参与最大指数查找，并使其有效数与各乘积项一同进行对齐。

在此，对齐后的有效数和加数首先进行符号扩展，扩展至 $2 5 + \log _ { 2 } ( 2 K )$ 位，以正确处理有符号运算。接下来，我们并不在多操作数 CSA 之前对每个负数项分别进行朴素的二进制补码转换，而是仅对负有效数逐位取反，并将 +1 修正推迟到 CSA 中，作为一个额外操作数统一处理。该值就是累加中负数项的总数，可以通过对各通道的符号位执行简单的 popcount 来计算。根据操作数总数——每个 warp 包含 4/8 个线程时为六个（$K$ 个乘积、一个加数和一个修正项），每个 warp 包含 16/32 个线程时为十个——在编译时选择标准 CSA 树或采用 MOD-4 操作数分组的 CSA。同时，对各通道的粘滞位执行归约 OR，生成单个粘滞位，用于最终 FEDP 结果的舍入。

3.2.4 阶段 4：规格化与舍入。最后一个流水线阶段从有符号累加结果中提取绝对值，并利用预测式前导零计数器（LZAC）确定规格化移位量。通过从最大指数中减去计算出的移位量来调整指数，同时通过将有效数左移来对尾数进行规格化。利用 LSB、Guard、Round 以及先前提取的 Sticky 位，执行标准的舍入到最近偶数（RNE）操作，以生成最终的 FP32 点积结果。如果发生异常，则使用符合 IEEE-754 标准的规范 NaN 或无穷大表示覆盖该结果。

## 3.3 融合整数数据通路

整数点积运算需要用到浮点数据通路中已有的多个算术组件 [14, 19]。融合这两条流水线后，就无需仲裁器，也无需调度两个独立的 Tensor Core 执行单元。因此，Ten-Four 也致力于实现这一点：仅增加极少的多路复用开销，便在现有浮点数据通路内支持 INT8、UINT8、INT4 和 UINT4 乘法以及 INT32 累加。虽然整数格式使用各自按类别共享的乘法器，并直接通过第 2 级，但开销显著更大的第 3 级累加器也被复用于整数格式。

然而，融合 32 位整数加数 C 的加法存在一个挑战，因为它超出了累加器的 25+log (2K) 位宽。我们采用一种新颖的拆分策略来解决这一限制。C 的低 25 位在第 3 级 CSA 中与乘积项一起累加，而只有高 7 位（在图 2 中记为 C\_HI）沿流水线传递，从而显著降低中间流水线寄存器的开销。在最后一级，将累加器中经过符号扩展的溢出部分与 C\_HI 相加，以构造整数结果的高 7 位，该过程与浮点规格化并行进行。随后，只需将其与低 25 位累加结果拼接，即可生成完整的 INT32 输出。

## 3.4 将点积长度加倍（FEDP-2K）

每个 FEDP 的点积长度 $K$ 最初受限于 GPU 寄存器文件能够暂存的操作数数据量。随着 GEMM 的规模不断增大，并在深度学习内核运行时间中占据越来越大的比例，GPU 设计者开始直接从共享内存（SMEM）加载 Tensor Core 输入，完全绕过寄存器文件，以缓解本已极为严重的寄存器压力 [63]。从 SMEM 获取操作数消除了对 $K$ 的这一限制，使我们能够为每个 FEDP 再提供一块扩展的计算任务。我们将这一设计称为 FEDP-2K，因为它将点积长度加倍至 $2K$，并将序列发生器需要生成的 $K$ 维微操作迭代次数减半，如图 3 所示。

3.4.1 与 WMMA 的向后兼容性。即使启用了 FEDP-2K，旧版 WMMA 指令仍必须正确执行，尽管它们无法从寄存器文件中获取操作数的上半部分。为解决这一问题，我们只需在这种情况下输入零值，从而保持现有 WMMA 微操作的语义不变。我们推测 NVIDIA 在其 Hopper 架构 [63] 中采用了类似方法，因为该架构上的旧版 WMMA 平均只能达到理论峰值吞吐量的 62.9% [47]。此外，由于启用 2:4 结构化稀疏同样会将 $K$ 维微操作数量减半，因此当这两项特性同时启用时，$K$ 维迭代次数的下限为一次，而同样的零值硬连线机制可确保 FEDP 的所有输入均得到填充。

![](images/8679ec27d791953250ee62bdc6e82aada3ed5d2b964422b1654b3a17991d9f70.jpg)  
(a) FEDP-K 与 FEDP-2K 完成一次 32 线程 WMMA 16x16x16 分块计算所需的 Tensor Core 分块与微操作迭代

![](images/c77c8a231dea4197ae7050d66680e20956bb047938663158b1d9e88b338f41d9.jpg)  
(b) FEDP-K 与 FEDP-2K 的点积长度扩展  
图 3：FEDP-2K 微架构扩展

3.4.2 流水线延迟权衡。将 FEDP 宽度加倍会增加两个阶段的关键路径延迟。MULTIPLY 阶段中共享操作数的扇出更高，而 ACCUMULATE 阶段必须归约两倍数量的乘积，即使采用基于 4:2 压缩器的 CSA 树，也需要额外增加一层中间归约。然而，即使采用更深的 FEDP 流水线（例如，8 周期延迟），FEDP-2K 仍能带来净吞吐量收益，因为 WMMA/WGMMA 微操作本身已经高度流水线化，可以轻松填满新增的流水级而不发生停顿，尤其是在较大的 SGEMM 内核中。

3.4.3 那么为什么不进一步扩展到 4K 或 8K 宽度？我们止步于 2K，原因有三。首先，每个 FEDP 的开销会大幅增加，因为数据通路中的扇出和中间流水线寄存器缓冲区的规模都会急剧增长。其次，更宽的单元在执行 WMMA 和 WMMA + 2:4 SPARSE 指令时，利用率会严重不足。第三，额外收益十分有限，而且只有在 SGEMM 维度非常大时才会出现。进一步加宽还会削弱更细粒度的 Tensor Core 相较于 GPU 中大型刚性脉动阵列所能提供的根本可编程性。正是这种可编程性，使它们能够有效处理不规则、任意维度和稀疏工作负载。

## 3.5 稀疏通道掩码与时钟门控

现代深度学习工作负载，包括经过剪枝的 LLM、推荐系统和图神经网络，其权重和动态激活值中都天然存在大量稀疏性。尽管利用这种双侧稀疏性能够显著降低内存占用和带宽需求，但由于内积计算原语本身存在根本性的通道闲置限制，如图 4 所示，当前的 NVIDIA Sparse Tensor Core [61–64] 仅支持权重矩阵上的 2:4 结构化稀疏。

![](images/c253596211b35103656645850046c879295530ab6d1b89c7069405e3fbf72662.jpg)  
图 4：内积原语在利用双侧非结构化稀疏性方面的局限

Wang 等人提出了双侧稀疏 Tensor Core（DSTC）[85]，通过用外积单元替代内积单元来规避这一限制。外积通过计算列向量与行向量对之间的交叉乘积，自然地避免了内连接问题，从而能够在乘法运算前将稀疏输入压紧为稠密向量。然而，外积需要在开销高昂的累加缓冲区中跨 K 个归约步骤存储完整的 M×N 中间部分和矩阵，这会带来显著的面积开销，并降低给定芯片面积下的计算密度。

Ten-Four 采用了一种务实的折中方案：保留面积高效的内积 FEDP 设计，同时至少通过选择性通道时钟门控来利用稀疏性降低功耗。如图 2 所示，根据源操作数格式和零值检测逻辑生成的输入有效掩码控制 FEDP 通道的时钟门控。当某个通道的输入被识别为零时，其流水线寄存器从最开始就被施加时钟门控，从而消除乘法和对齐阶段中的开关活动，因为在这两个阶段，各通道的计算相互独立。然而，在进入执行多通道归约的累加器阶段之前，第三级流水线寄存器的输出会与通道有效掩码进行与门运算，以确保被禁用的通道向 CSA 提供零值，而不是寄存器中残留的旧值。这种方法无需引入外积设计的微架构复杂性或面积开销，就能降低动态功耗，因此成为面向双侧稀疏工作负载的 Tensor Core 的一种实用方案。值得注意的是，该方案与 2:4 结构化稀疏正交（后者的加速和功耗节省来自将 $K$ 维 WMMA 微操作数量减半），因此可以与其同时使用。

## 3.6 微缩放（MX）格式支持

块浮点格式旨在保留低精度算术在存储和吞吐量方面优势的同时，相比逐张量量化保持更高的模型精度 [22, 72]。值得注意的是，OCP MX 规范 [66] 将点积的内部精度和运算顺序留给具体实现决定，从而为微架构提供了极大的灵活性。

设计 Microscaling FEDP 数据通路的传统方法，是将两个 E8M0 缩放因子 $X ^ { ( A ) }$ 和 $\bar { \boldsymbol X } ^ { ( B ) }$ 相加，消除 FP32 偏置（−254），并在最终累加之前将其应用于乘积之和（SoP）：

$$
D = \left[ X ^ {(A)} X ^ {(B)} \sum_ {i = 1} ^ {k} (A _ {i} \times B _ {i}) \right] + C\tag{4}
$$

然而，这种延迟缩放方式与 Ten-Four 的流水线不兼容，因为加数 $C$ 从第 1 阶段起就与 SoP 同步处理。Ten-Four 通过简单地重新安排缩放因子的分解形式来解决这一问题：

$$
D = \sum_ {i = 1} ^ {k} \left[ X ^ {(A)} X ^ {(B)} (A _ {i} \times B _ {i}) \right] + C\tag{5}
$$

这种逐通道缩放因子补偿方案与现有的低精度指数和偏置电路相结合，使 Ten-Four 仅需极少修改即可支持 MXFP8、MXBF8、MXFP4、NVFP4 和 MXINT8，如图 2 所示。

## 4 评估

## 4.1 浮点库比较

我们在 AMD Alveo U55C FPGA [8] 上，以 300 MHz 为目标工作时钟频率，在一系列每 warp 线程数配置（NT = 4, 8, 16, 32）下，将 Ten-Four 与基于 Xilinx DSP IP、Berkeley HardFloat [30] 和 FPnew [51] 的等效分立式 TCU 实现进行比较。

![](images/c0c42034563b875d34778f88aa0fabaa8eb4d929424cf04aeb4e16278bb0dc88.jpg)  
图 5：FEDP 后端性能扩展（FP16/BF16）

图 5 表明，Ten-Four 的单周期吞吐率<sup>2</sup>扩展表现（2.446–32.592 GFLOPS）显著优于 Berkeley HardFloat（0.922–11.903 GFLOPS，∼2.7×）、Xilinx DSP（0.367–4.824 GFLOPS，∼6.7×）和 FPnew（0.304–4.244 GFLOPS，∼7.9×）。这一提升主要源于我们的 4 周期延迟和 MOD-4 分组 CSA。

![](images/760b53732e60b7dbf6f01746a125d427cb4095d35ab5dce2adb2d5e6e5012202.jpg)  
图 6：FEDP 后端实现后面积利用情况（FP16/BF16）

此外，如图 6 所示，尽管 Ten-Four 在基于 LUT 的 WTMUL 配置中完全不使用 DSP 块，其 LUT 用量相比 HardFloat 仍减少了 37–38%，相比 Xilinx DSP 减少了 24–25%，相比 FPnew 减少了 75–76%。触发器用量相比 HardFloat 也减少了 52–66%，相比 Xilinx DSP 减少了 75–83%，相比 FPnew 减少了 90–93%。

## 4.2 按类别共享的 WTMUL 与格式专用 WTMUL 的比较

如表 2 所示，我们提出的按类别共享乘法器方案相比格式专用变体，将 LUT 用量减少了 ∼39–40%。我们还使用 U55C DSP 块替代基于 LUT 的 WTMUL，对该设计进行了原型实现，以改善实例化完整 Vortex GPGPU 核心时的 FPGA 资源利用情况，并观察到 LUT 数量进一步下降了 ∼32–37%，代价是每个通道额外增加 21 个 DSP 块。

表 2：分立式格式专用乘法器方案与按类别共享乘法器方案的比较

<table><tr><td>后端</td><td>N</td><td>SF</td><td>共享方式</td><td>LUT</td><td>FF</td><td>DSP</td><td>动态功耗 (mW)</td></tr><tr><td rowspan="4">Wallace</td><td rowspan="2">4</td><td rowspan="2">1</td><td>分立式</td><td>10560</td><td>415</td><td>0</td><td>127</td></tr><tr><td>按类别共享</td><td>6452</td><td>474</td><td>0</td><td>216</td></tr><tr><td rowspan="2">8</td><td rowspan="2">2</td><td>分立式</td><td>21578</td><td>719</td><td>0</td><td>263</td></tr><tr><td>按类别共享</td><td>13053</td><td>715</td><td>0</td><td>446</td></tr><tr><td rowspan="4">DSP</td><td rowspan="2">4</td><td rowspan="2">1</td><td>分立式</td><td>5106</td><td>404</td><td>84</td><td>131</td></tr><tr><td>按类别共享</td><td>4391</td><td>404</td><td>42</td><td>197</td></tr><tr><td rowspan="2">8</td><td rowspan="2">2</td><td>分立式</td><td>9723</td><td>715</td><td>168</td><td>249</td></tr><tr><td>按类别共享</td><td>8286</td><td>715</td><td>84</td><td>373</td></tr></table>

## 4.3 双侧稀疏通道掩码功耗分析

接下来，我们在 64x64x64 SGEMM 内核上，针对所有支持的格式，将双侧稀疏度从 0–100% 按 10% 的步长扫描，并在 U55C FPGA 上使用实现后基于 SAIF 的功耗估算，评估稀疏通道掩码时钟门控方案。所有格式和稀疏度水平下的静态功耗几乎保持不变（∼3.30–3.39 W），而 FP16 的动态功耗最高（∼5.2 W）；TF32 和 BF16 的功耗略低，分别是因为前者采用仅隔一个通道激活一个通道的方案，而后者的尾数位宽较小。FP8/BF8 和整数格式由于乘法器逻辑更精简，功耗始终最低。不过，值得注意的是，在稀疏度超过 70% 后，INT4 的动态功耗可能超过 INT8，因为随着计算活动减少，其更细粒度的通道掩码所引入的时钟门控控制逻辑开销占比更高。

![](images/6d23f11f98f7d2d1ebac1f2e1af24ac9633af325cd71ee4d031d89466a9bb702.jpg)  
图 7：不同双侧稀疏度水平下相对于稠密基线的动态功耗节省

图 7 展示了相对于稠密基线的相应动态功耗节省。当双侧稀疏度超过 70% 时，稀疏通道掩码的优势愈发明显：功耗节省从稀疏度为 70% 时的 4.7–10.8%，提高到稀疏度为 90% 时的 34.9–47.6%，以及稀疏度为 100% 时的 68.1–70.5%。这些结果表明，稀疏通道时钟门控是一种有效机制，能够与现有的 2:4 结构化稀疏方案相结合，以极小的开销降低双侧稀疏工作负载的动态功耗。

![](images/81a0a2870f890762c4e6edb049ca469970e85b232cf84e73e28ac9cf8d8c561a.jpg)  
图 8：不同低精度格式组位宽下的稀疏通道掩码时钟门控控制逻辑开销百分比

如图 8 所示，由于我们在 32 位寄存器中采用低精度操作数打包方案，随着数据类型位宽减小，时钟门控控制逻辑的 LUT 和 FF 开销近乎呈指数增长。16 位数据类型组的开销最低，因为 Ten-Four 是按 16 位通道处理粒度设计的。因此，由于 TF32 仅隔一个通道激活一个通道，其额外的索引控制逻辑会带来略高的开销。另一种选择是采用 32 位通道粒度，这会使 TF32 成为开销最低的格式，但需要为 16 位格式额外增加一次第一级通道归约，并使 4 位和 8 位格式的归约次数翻倍，从而对乘法器阶段的关键路径产生不利影响。

## 4.4 数值精度验证

为验证 Ten-Four 的 FEDP 计算，我们开发了一个验证框架，使用基于 PyTorch 的 CUDA 内核生成方法，生成面向特定格式的 WMMA 和 PTX 例程，并以采用 NVIDIA Ada 架构 [62] 的 RTX 4090 和采用 Blackwell 架构 [64] 的 RTX 5080 GPU 作为硬件参考。我们的验证测试框架系统地覆盖了六类不同特性中的边界情况：规格化数、次正规数、零、无穷大、NaN 和灾难性消去场景。对于所有支持的浮点格式（TF32、FP16、BF16、FP8、BF8、MXFP8、MXBF8、MXFP4 和 NVFP4）以及整数格式（INT8 和 INT4），在全部 1,000,000+ 个随机测试向量上，Ten-Four 均产生了与 NVIDIA Ada 和 Blackwell Tensor Core 输出逐位精确一致的结果。

我们还通过 Vortex WMMA C++ API 移植了 FTTN 基准测试 [45, 82]，以验证符合 IEEE 标准的次正规数处理和舍入行为，并将 Ten-Four 的精度特性与多款商用 GPU 的数值精度解析模型 [26, 38] 进行了比较，结果汇总于表 3(a)。

## 4.5 FPGA 布局与布线

图 9a 展示了一个经 Ten-Four 扩展的双核 Vortex GPGPU 实例在 AMD Alveo U55C FPGA [8] 上的布局，而图 9b 则细分了各单元在单个核心中的面积占比。U55C 由三个堆叠的裸片组成，称为超级逻辑区域（SLR）[3]。跨 SLR 的信号通过数量有限的超长线传输，与裸片内布线相比，这会引入显著的延迟和时钟偏斜。因此，每个核心中紧密耦合的数据通路，例如向执行单元提供操作数的操作数收集器，以及将数据从全局内存搬移至共享内存的 DMA 引擎，都应保持在同一裸片上。我们使用布局块，将每个核心及其私有 L1 缓存和 DMA 引擎限制在单个 SLR 内。因此，只有经过寄存的内存侧接口跨越裸片边界。如果没有这一约束，布局布线流程会将核心分散到多个裸片上，导致数千条网络无法完成布线，并且只能在低得多的时钟频率下实现时序收敛。我们将核心放置在 SLR0 和 SLR1，而不是 SLR1 和 SLR2，因为 HBM 控制器位于 SLR0 的底部边缘。这样可以使两个核心访问全局内存时都最多只需跨越一次裸片边界，而位于 SLR2 的核心则需要跨越两次才能访问 HBM。最后，表 3(b) 列出了 TCU 随所支持的 NVIDIA 代际演进而变化的 FPGA 资源利用情况。

表 3：Ten-Four 随其支持的格式和特性（2:4 结构化稀疏性、FEDP-2K 和微缩放）跨 NVIDIA Tensor Core 代际扩展时的 (a) 数值行为和 (b) FPGA 资源利用情况，不包括 FP64 和 INT1

<table><tr><td rowspan="2">代际</td><td rowspan="2">启用的格式</td><td rowspan="2">设计</td><td colspan="5">(a) 数值精度</td><td colspan="6">(b) FPGA 综合</td></tr><tr><td>次正规数输入 / 输出</td><td>乘积对齐位数</td><td>累加器位宽</td><td> <span class="math-inline">N_{FMA}</span> 宽度</td><td>舍入模式</td><td> <span class="math-inline">F_{max}</span> (MHz)</td><td>LUT(K)</td><td>LUTRAM</td><td>FF(K)</td><td>DSP</td><td>功耗(W)</td></tr><tr><td rowspan="3">Volta [59]</td><td rowspan="3">FP16</td><td>V100</td><td>√</td><td>(2, 23)</td><td>28</td><td>4</td><td>截断</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Ten-Four</td><td>√</td><td>(2, 25)</td><td>30</td><td>8</td><td>RTN-TE</td><td>302.6</td><td>53.9</td><td>336</td><td>21.8</td><td>128</td><td>1.37</td></tr><tr><td>(FEDP-2K)</td><td>√</td><td>(2, 25)</td><td>31</td><td>16</td><td>RTN-TE</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan="3">Turing [60]</td><td rowspan="3">FP16, INT8, INT4</td><td>T4</td><td>√</td><td>(2, 24)</td><td>29</td><td>4</td><td>截断</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Ten-Four</td><td>√</td><td>(2, 25)</td><td>30</td><td>8</td><td>RTN-TE</td><td>300.7</td><td>142.3</td><td>336</td><td>69.2</td><td>1280</td><td>5.88</td></tr><tr><td>(FEDP-2K)</td><td>√</td><td>(2, 25)</td><td>31</td><td>16</td><td>RTN-TE</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan="3">Ampere [61]</td><td rowspan="3">FP16, BF16, TF32, INT8, INT4</td><td>A100</td><td>√</td><td>(2, 24)</td><td>29/30</td><td>4/8</td><td>截断</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Ten-Four</td><td>√</td><td>(2, 25)</td><td>30</td><td>4/8</td><td>RTN-TE</td><td>297.4</td><td>154.1</td><td>636</td><td>69.4</td><td>1280</td><td>5.85</td></tr><tr><td>(FEDP-2K)</td><td>√</td><td>(2, 25)</td><td>31</td><td>8/16</td><td>RTN-TE</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan="3">Hopper [63] Ada [62]</td><td rowspan="3">FP16, BF16, TF32, FP8, BF8, INT8, INT4</td><td>H100</td><td>√</td><td>(2, 25)/(2, 25)/(2, 13)</td><td>31/32/21</td><td>8/16/32</td><td>截断</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Ten-Four</td><td>√</td><td>(2, 25)</td><td>30</td><td>4/8/16</td><td>RTN-TE</td><td>242.4</td><td>394.0</td><td>636</td><td>82.2</td><td>3072</td><td>7.63</td></tr><tr><td>(FEDP-2K)</td><td>√</td><td>(2, 25)</td><td>31</td><td>8/16/32</td><td>RTN-TE</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan="3">Blackwell [64]</td><td rowspan="3">FP16, BF16, TF32, FP8, BF8, INT8, MXFP8, MXBF8, MXFP4, NVFP4</td><td>B200</td><td>√</td><td>(2, 25)</td><td>31/32/33/34</td><td>8/16/32/64</td><td>截断</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Ten-Four</td><td>√</td><td>(2, 25)</td><td>30</td><td>4/8/16/32</td><td>RTN-TE</td><td>227.0</td><td>447.7</td><td>2684</td><td>88.2</td><td>3072</td><td>13.74</td></tr><tr><td>(FEDP-2K)</td><td>√</td><td>(2, 25)</td><td>31</td><td>8/16/32/64</td><td>RTN-TE</td><td></td><td></td><td></td><td></td><td></td><td></td></tr></table>

![](images/23a81df38ad1bfeebf2c8d4bbe53c3e17f7acfdd2dca6eb9c9b70000edf91c76.jpg)  
图 9：经 Ten-Four 扩展的双核 Vortex GPGPU 实例在 AMD Alveo U55C FPGA 上的布局

## 4.6 ASIC 设计流程分析

我们还使用 Synopsys Design Compiler 和 ASAP7 7nm 预测性 PDK [16]，对 Ten-Four 的所有四元素（NT=4,8）、八元素（NT=16,32）和 FEDP-2K 点积配置进行综合。每种配置均综合为两个变体：一个仅支持 MXFP8/MXBF8 的最小化数据通路，用于建立精简的面积基线；另一个启用所有浮点和整数格式的全功能变体，用于反映跨格式共享逻辑扇出所带来的开销。所有综合运行均以 asap7sc7p5t\_AO\_LVT\_TT\_nldm 标准单元库为目标，在 PVT\_0P7V\_25C 典型条件下，目标频率为 1500 MHz。如表 4 所示，Ten-Four 在支持众多额外特性和格式的同时，优于其他开源及研究领域最先进的 FP8 融合点积微架构。这些

表 4：FP8 点积加速器设计之间的 ASIC 综合比较

<table><tr><td>设计</td><td>工艺 nm</td><td>电压 V</td><td>频率 GHz</td><td>面积 mm2</td><td>吞吐量 GFLOPS</td><td>MX 缩放支持</td></tr><tr><td>ExSdotp [12]</td><td>12</td><td>0.8</td><td>1.26</td><td> <span class="math-inline">5.13 \times 10^{-3}</span> </td><td>20.2</td><td>✘</td></tr><tr><td>Desrentes 等人 [25]</td><td>16</td><td>—</td><td>1.25</td><td> <span class="math-inline">9.81 \times 10^{-3}</span> </td><td>80.0</td><td>✘</td></tr><tr><td>Lutz 等人 [49, 50]</td><td>5</td><td>—</td><td>3.60</td><td> <span class="math-inline">6.74 \times 10^{-4}</span> </td><td>28.8</td><td>✓ <span class="math-inline">(1 \times 7b)</span></td></tr><tr><td>MXDOTP [33]</td><td>12</td><td>0.8</td><td>1.09</td><td> <span class="math-inline">3.15 \times 10^{-3}</span> </td><td>17.4</td><td>✓ <span class="math-inline">(2 \times 8b)</span></td></tr><tr><td></td><td></td><td></td><td>1.50</td><td> <span class="math-inline">7.76 \times 10^{-4}</span> </td><td> <span class="math-inline">24.0^{\dagger}</span> </td><td>✓ <span class="math-inline">(2 \times 8b)</span></td></tr><tr><td>Ten-Four（本文）</td><td>7</td><td>0.7</td><td>1.50</td><td> <span class="math-inline">1.45 \times 10^{-3}</span> </td><td> <span class="math-inline">48.0^{\ddagger}</span> </td><td>✓ <span class="math-inline">(2 \times 8b)</span></td></tr><tr><td></td><td></td><td></td><td>1.50</td><td> <span class="math-inline">2.84 \times 10^{-3}</span> </td><td> <span class="math-inline">96.0^{\ddagger\S}</span> </td><td>✓ <span class="math-inline">(4 \times 8b)</span></td></tr><tr><td></td><td></td><td></td><td>1.26</td><td> <span class="math-inline">1.91 \times 10^{-3}</span> </td><td> <span class="math-inline">20.1^{\dagger*}</span> </td><td>✓ <span class="math-inline">(2 \times 8b)</span></td></tr><tr><td>Ten-Four（所有格式）</td><td>7</td><td>0.7</td><td>1.16</td><td> <span class="math-inline">3.58 \times 10^{-3}</span> </td><td> <span class="math-inline">37.2^{\ddagger*}</span> </td><td>✓ <span class="math-inline">(2 \times 8b)</span></td></tr><tr><td></td><td></td><td></td><td>1.12</td><td> <span class="math-inline">7.19 \times 10^{-3}</span> </td><td> <span class="math-inline">71.9^{\ddagger\S*}</span> </td><td>✓ <span class="math-inline">(4 \times 8b)</span></td></tr></table>

<sup>†</sup> NT=4/8 <sup>‡</sup> NT=16/32 <sup>§</sup> FEDP-2K  
<sup>\*</sup> 在 FP8/BF8 精度下测得；FP4 时为 2×，FP16/BF16 时为 <sup>1</sup> ×，TF32 时为 <sup>1</sup> ×

仅支持 MXFP8 的变体达到了 30.9–33.8 TFLOPS/mm<sup>2</sup> 的计算密度，是 MXDOTP 的 5.6–6.1×；MXDOTP 是此前唯一具有相同 2 × 8b 缩放支持的设计。

## 4.7 端到端基准测试

4.7.1 TCU 扩展 SGEMM 核函数的 Roofline 分析。我们还使用相当于单个 NVIDIA SM 的 Vortex GPGPU 配置，对采用 Ten-Four 所支持的全部格式的 256×256×256 SGEMM 核函数进行了 Roofline 分析（图 10）。仅使用 FPU 的 FP32 基线只能达到 8 FLOPs/cycle，而启用 Ten-Four 的 TCU 在采用 TF32、FP16/BF16、FP8/BF8 和 MXFP4 时，分别可达到最高 53、110、235、394 FLOPs/cycle。在操作数位宽降至 8 位之前，每当位宽减半，吞吐量就大致翻倍；但降至 4 位时，由于块缩放因子打包和元数据访问开销，增幅放缓至 ∼1.7×。低精度操作数还将核函数实际达到的算术强度从 FPU 基线的 0.5 FLOPs/byte 提高到了 MXFP4 下的 25.6 FLOPs/byte，增幅为 ∼51×，使每种 TCU 格式均达到其脊点的 78–94%。更大的分块和更好的操作数复用有望进一步推动这些核函数越过脊点，进入计算受限区域。

![](images/7b858160d11029d11de61e2655e704780d9a14468dea393a3c5f05f763a7f0d1.jpg)  
图 10：启用 Ten-Four 的 TCU 扩展 SGEMM Roofline 分析

表 5：评估的端到端应用基准测试

<table><tr><td>核函数</td><td>描述</td><td>参数</td></tr><tr><td>FlashAttention-3</td><td>在 TCU 上融合执行 <span class="math-inline">QK^{\top}/PV</span> Attention，采用在线 softmax 和设备端 <span class="math-inline">P</span> 量化；DMA 生产者 warp</td><td>2 个头，768-Token 序列， <span class="math-inline">d=128</span> ， <span class="math-inline">B_M=48</span> </td></tr><tr><td>3×3 卷积</td><td>包含两个卷积的 ResNet 基本块：im2col + TCU GEMM，融合偏置/ReLU/残差</td><td>32×32×128 NHWC，1024×128×1152 GEMM</td></tr><tr><td>NeRF</td><td>光线采样与位置编码、10 层 TCU MLP、SIMT RGB/密度头及合成</td><td>32 条光线 × 32 个采样点，宽度 256</td></tr><tr><td>MoE</td><td>采用 SIMT 路由的 Top- <span class="math-inline">k</span> 门控 FFN、Token 重排、融合 SwiGLU 的分组专家 GEMM，以及输出合并</td><td>512 个 Token， <span class="math-inline">d=256</span> ， <span class="math-inline">d_{ff}=512</span> ，8 个专家，top-2</td></tr><tr><td>Llama-3.2-1B Prefill</td><td>RMSNorm、TCU 上的 QKV/O/FFN GEMM、RoPE，以及 FP32 GQA Attention</td><td>128 个 Token</td></tr><tr><td>Llama-3.2-1B Decode</td><td>同一 Transformer 层，采用批量自回归解码</td><td>32 个序列，512-Token KV 缓存</td></tr></table>

4.7.2 TCU 加速的应用核函数。最后，表 5 汇总了我们评估的端到端应用核函数，图 11 展示了各格式下 TCU 相对于仅使用 FPU 的基线的加速比。我们观察到，随着精度降低，所有核函数的加速比均有所提升，从 TF32 下的 3.0–4.5× 提升至 4 位格式下的 7.2–18.3×。以 GEMM 为主的核函数获益最大，其中 Llama-3.2-1B Prefill 和使用 im2col 的 3×3 核卷积在 MXFP4 下分别实现了 18.3× 和 17.9× 的加速比。相比之下，包含大量 SIMT 工作的核函数（FlashAttention-3 中的在线 softmax、MoE 中的路由，以及 NeRF 中的合成）的加速比自然分别趋于 9.5×、10.3× 和 7.8× 的平台。

![](images/55d400adb0d369a529f4295a36c3259191c6bac9a268a9ef080119ada057fda6.jpg)  
图 11：启用 Ten-Four 的 TCU 扩展端到端应用核函数相对于仅使用 FPU 的基线的加速比

## 5 自定义格式原型设计案例研究

除 FEDP 微架构之外，Ten-Four 还可作为一个框架，用于设计自定义数值格式的原型，并在完整的 GPGPU Tensor Core 数据通路中评估其相关电路的权衡。

## 5.1 LNSF4 格式

作为演示，我们提出了 LNSF4，这是 NVIDIA 的 NVFP4 格式 [5, 64] 的一种变体，保留了相同的 FP4(E2M1) 元素、16 个元素的块大小以及 FP32 张量级缩放因子，但遵循 BOLD-Q [29] 的方法，将 FP8 (E4M3) 缩放因子替换为 8 位定点对数数制（LNS8）编码。与 FP8 缩放因子一样，这里的最高有效位（MSB）符号位是冗余的，因为它仅表示幅值。随后的 7 位被解释为有符号 Q4.3 定点数，表示的值为 $2 ^ { E _ { i } . E _ { f } }$

## 5.2 困惑度分析

我们首先使用 RaZeR [15] 框架，在 Llama3 [46] 和 Qwen3 [87] 系列的多个本地 LLM 上，测量 WikiText-2 [53] 和 C4 [69] 基准测试的困惑度，以评估 LNSF4 相对于 NVFP4 保持模型质量的能力。我们在三种编码变体下比较 FP 与 LNS 缩放因子：(1) 利用冗余符号位，将指数/整数域扩展至 5 位（FP 中为 UE5M3，NVIDIA 即将推出的 Rubin 架构[6, 65] 采用了这一格式；LNS 中为 Q5.3）；(2) 改为将尾数/小数域扩展至 4 位（UE4M4 和 Q4.4）；以及 (3) RaZeR 的自定义特殊值元素编码（W4.3-A4.3，SV= {±5}，以及 W3.3-A4.3，$\mathrm { S V } = \{ \pm 5 , \pm 8 \} ,$），搭配标准 E4M3 或 Q4.3 缩放因子。如表 6(a) 所示，在全部 50 种模型/数据集/格式组合中，LNS 变体的表现均与 FP 变体十分接近，相对困惑度偏差仅介于 −0.58% 至 +1.43% 之间（平均绝对差异为 0.28%）。它们甚至在 50 种情况中的 28 种情况下优于 FP。

## 5.3 LNSF4 微架构

在确认 LNSF4 的数值稳定性后，我们使用 RoadBlock 框架 [73] 在 Vortex 上对其进行原型实现。该框架提供了在 GPGPU Tensor Core 上对自定义 MX 格式进行端到端建模所需的软件量化函数、主机-内核 ABI，以及 MX 元数据存储和分块基础设施。

表 6：采用 LNS 与 FP 8 位缩放因子的 W4A4 量化的困惑度（↓）与 FPGA FEDP 综合结果

<table><tr><td rowspan="3">格式</td><td colspan="11">(a) 困惑度分析</td><td colspan="4">(b) FPGA 综合</td></tr><tr><td colspan="2">Llama-3.1-8B</td><td colspan="2">Llama-3.2-3B</td><td colspan="2">Qwen3-4B</td><td colspan="2">Qwen3-8B</td><td colspan="2">Mistral-7B</td><td rowspan="2">LNS 在 PPL 上胜出</td><td rowspan="2">LUT</td><td rowspan="2">FF</td><td rowspan="2">动态功耗 (mW)</td><td rowspan="2">LNS 在硬件上胜出</td></tr><tr><td>Wiki</td><td>C4</td><td>Wiki</td><td>C4</td><td>Wiki</td><td>C4</td><td>Wiki</td><td>C4</td><td>Wiki</td><td>C4</td></tr><tr><td>BF16</td><td>6.2403</td><td>8.9577</td><td>7.8166</td><td>10.4354</td><td>13.6625</td><td>16.6436</td><td>9.7265</td><td>13.3021</td><td>5.3182</td><td>7.8303</td><td>-</td><td>4907</td><td>675</td><td>80</td><td>-</td></tr><tr><td>FP 4.3</td><td>6.9343</td><td>9.9305</td><td>8.6059</td><td>11.6485</td><td>13.9723</td><td>17.2758</td><td>10.0502</td><td>13.7714</td><td>5.5513</td><td>8.0909</td><td rowspan="2">4/10</td><td>2561</td><td>298</td><td>93</td><td rowspan="2">3/3</td></tr><tr><td>LNS 4.3</td><td>6.9358</td><td>9.9228</td><td>8.5837</td><td>11.6111</td><td>14.0909</td><td>17.2427</td><td>10.1940</td><td>13.8050</td><td>5.5521</td><td>8.0924</td><td>2409</td><td>289</td><td>89</td></tr><tr><td>FP 5.3</td><td>6.9361</td><td>9.9316</td><td>8.6099</td><td>11.6522</td><td>13.9654</td><td>17.2787</td><td>10.0664</td><td>13.7772</td><td>5.5537</td><td>8.0943</td><td rowspan="2">6/10</td><td>2550</td><td>304</td><td>94</td><td rowspan="2">3/3</td></tr><tr><td>LNS 5.3</td><td>6.9344</td><td>9.9254</td><td>8.5839</td><td>11.6338</td><td>14.1176</td><td>17.2538</td><td>10.1846</td><td>13.8050</td><td>5.5514</td><td>8.0977</td><td>2405</td><td>289</td><td>83</td></tr><tr><td>FP 4.4</td><td>6.9270</td><td>9.9142</td><td>8.6013</td><td>11.6216</td><td>14.0983</td><td>17.1835</td><td>10.2078</td><td>13.7896</td><td>5.5423</td><td>8.0834</td><td rowspan="2">5/10</td><td>2643</td><td>292</td><td>112</td><td rowspan="2">3/3</td></tr><tr><td>LNS 4.4</td><td>6.9175</td><td>9.8779</td><td>8.6015</td><td>11.6126</td><td>14.0172</td><td>17.2774</td><td>10.2715</td><td>13.8344</td><td>5.5459</td><td>8.0800</td><td>2409</td><td>289</td><td>91</td></tr><tr><td>RaZeR FP <span class="math-inline">_{W4.3-A4.3}</span> </td><td>6.7774</td><td>9.7070</td><td>8.4225</td><td>11.3446</td><td>14.2906</td><td>17.3150</td><td>9.9514</td><td>13.6152</td><td>5.4998</td><td>8.0267</td><td rowspan="2">7/10</td><td>3045</td><td>314</td><td>132</td><td rowspan="2">3/3</td></tr><tr><td>RaZeR LNS <span class="math-inline">_{W4.3-A4.3}</span> </td><td>6.7639</td><td>9.6827</td><td>8.4020</td><td>11.3189</td><td>14.2931</td><td>17.2470</td><td>10.0029</td><td>13.6339</td><td>5.4975</td><td>8.0261</td><td>2878</td><td>313</td><td>117</td></tr><tr><td>RaZeR FP <span class="math-inline">_{W3.3-A4.3}</span> </td><td>6.7608</td><td>9.6673</td><td>8.4078</td><td>11.3119</td><td>14.1709</td><td>17.3814</td><td>9.8881</td><td>13.6878</td><td>5.4974</td><td>8.0277</td><td rowspan="2">6/10</td><td>3403</td><td>319</td><td>130</td><td rowspan="2">3/3</td></tr><tr><td>RaZeR LNS <span class="math-inline">_{W3.3-A4.3}</span> </td><td>6.7542</td><td>9.6690</td><td>8.3881</td><td>11.3034</td><td>14.2541</td><td>17.2855</td><td>9.9453</td><td>13.7021</td><td>5.4909</td><td>8.0225</td><td>3145</td><td>309</td><td>118</td></tr></table>

LNSF4 与 NVFP4 采用完全相同的元素处理数据通路，包括 E2M1 到 INT 的解码、4×4 元素乘法器，以及针对每个缩放因子槽位按通道分组的归约。唯一的区别在于块缩放因子补偿逻辑。由于 NVFP4 需要执行完整的 FP8（E4M3）乘法，因此需要一个用于计算 $\left( 1 . m _ { a } \right) \left( 1 . m _ { b } \right)$ 的 4×4 尾数乘法器、一个 5 位三操作数指数加法器，以及一个 12×8 乘法器，用于将缩放因子乘积的 8 位尾数应用于 12 位通道点积。相比之下，LNSF4 仅需一个 8 位有符号加法器即可合并两个 Q4.3 缩放因子。结果的整数部分被送入元素指数加法器，与标准 E8M0 缩放因子 MX 格式的处理方式完全相同；结果的 3 位小数部分则用于索引一个仅含 8 个条目的微型反对数 ROM，其中以 $[1.b]$ 定点格式存储 $2 ^ { k / 8 }$。只需将选中的 LUT 条目与按通道分组的 FP4 点积相乘，即可得到该通道最终的缩放后尾数。此外，由于前导位恒为 1，我们可以在本已更小的 12×($b$+1) 缩放应用乘法器中省去前导行的与门阵列。

## 5.4 LNSF4 综合与优化

如表 6(b) 所示，LNSF4 在全部五组 FP/LNS 变体对比中均降低了硬件成本，LUT 数量减少 5.5–8.9%，FF 数量最多减少 4.9%，动态功耗最多降低 18.8%。此外，反对数 LUT 的定点精度还提供了以数值精度换取更低硬件成本的机会，此前关于高硬件效率反对数转换的研究 [20, 68] 也探索过这一点。我们将小数精度位数 $b$ 从 2 扫描至 7，并评估最坏情况下的反对数相对误差与 FPGA 资源利用率及动态功耗之间的权衡，如图 12 所示。值得注意的是，将精度从 4 位提高到 5 位，能以极少的额外硬件开销将近似误差降低一半以上；而继续提高精度时，相对于其硬件成本，精度提升的收益逐渐递减。因此，我们选择 $b=5$ 作为精度–硬件的帕累托最优点，仅使用 2409 个 LUT、289 个 FF 和 89 mW 动态功耗，即可实现约 1% 的最坏情况反对数相对误差，展示了 Ten-Four 作为自定义数值格式探索平台的通用性与有效性。

![](images/55023daf090d512704375d7ca0b9e430a829e39b88df44b16be7c506ced32ed0.jpg)  
(a) LUT 面积权衡

![](images/0df5ceb9409b41a9d87759f4411ebd0a92cd5232cbce124875d1fa986c1d27fa.jpg)  
(b) 动态功耗权衡  
图 12：不同 LUT 精度设置下的最坏情况 $\mathbf { E } _ { F r a c }$ 反对数误差与硬件成本

## 6 结论

本文介绍了 Ten-Four，这是一种高性能开源融合点积单元微架构，用于为基于 RISC-V 的 Vortex GPGPU 开发功能丰富的混合精度 Tensor Core 单元扩展。通过融合整数与浮点数据通路、支持采用加数提前累加的 Microscaling，以及通过通道时钟门控利用双侧稀疏性，Ten-Four 解决了基于分立算术单元的设计在延迟和资源利用方面的低效问题。其可配置的乘法器后端、流水线深度和布线优化进一步支持了向 FPGA 结构的高效映射。在 AMD Alveo U55C FPGA 上，Ten-Four 在 300 MHz 下实现了 4 个周期的延迟，每个 Tensor Core 的峰值吞吐量达到 130.368 GFLOPS，同时达到与 NVIDIA Tensor Core 相同的数值精度。与基于分立算术库的基线相比，它以不到 60% 的面积成本实现了 2.7×–7.9× 的加速；与仅使用 FPU 的 GPU 实现相比，实现了 3.0×–18.3× 的端到端内核加速。最后，我们的 LNSF4 案例研究展示了 Ten-Four 对自定义数值格式的可扩展性，在实现与 NVFP4 相当的困惑度的同时，将 LUT 利用量降低了 6.7%，动态功耗降低了 11.1%。这些结果共同表明，Ten-Four 为开发和评估下一代混合精度 GPGPU Tensor Core 提供了一种切实可行的解决方案。

## References

[1] Hamdy Abdelkhalik, Yehia Arafa, Nandakishore Santhi, and Abdel-Hameed A. Badawy. 2022. Demystifying the Nvidia Ampere Architecture through Mi crobenchmarking and Instruction-level Analysis. In 2022 IEEE High Performance Extreme Computing Conference (HPEC). 1–8. doi:10.1109/HPEC55821. 2022.9926299

[2] Abdurauf Abdurakhmanov and Suhaib A. Fahmy. 2025. Exploring Microscaling MX Minifloat Systolic Arrays on FPGAs. ACM Trans. Reconfigurable Technol. Syst. 18, 4, Article 55 (Dec. 2025), 23 pages. doi:10.1145/3773041

[3] Advanced Micro Devices, Inc. 2023. Alveo Data Center Accelerator Card Platforms User Guide (UG1120). Advanced Micro Devices, Inc. U55C Gen3x16 XDMA base\_3 Platform. https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U55C-Gen3x16-XDMA-base\_3-Platform

[4] Shivam Aggarwal, Hans Jakob Damsgaard, Alessandro Pappalardo, Giuseppe Franco, Thomas B. Preußer, Michaela Blott, and Tulika Mitra. 2024. Shedding the Bits: Pushing the Boundaries of Quantization with Minifloats on FPGAs. In 2024 34th International Conference on Field-Programmable Logic and Applications (FPL). 297–303. doi:10.1109/FPL64840.2024.00048

[5] Eduardo Alvarez, Omri Almog, Eric Chung, Simon Layton, Dusan Stosic, Ronny Krashinsky, and Kyle Aubrey. 2025. Introducing NVFP4 for Eficient and Accurate Low-Precision Inference. NVIDIA Technical Blog. https://developer.nvidia.com blog/introducing-nvfp4-for-eficient-and-accurate-low-precision-inference

[6] Eduardo Alvarez, Vishal Mehta, and Farshad Ghodsian. 2026. Inside NVIDIA Rubin GPU Architecture: Powering the Era of Agentic AI. NVIDIA Technical Blog. Published July 21, 2026. https://developer.nvidia.com/blog/inside-nvidiarubin-gpu-architecture-powering-the-era-of-agentic-ai

[7] AMD. 2021. AMD CDNA 2 Architecture. https://www.amd.com/content/dam/ amd/en/documents/instinct-business-docs/white-papers/amd-cdna2-whitepaper.pdf.

[8] AMD. 2023. Alveo U55C Data Center Accelerator Cards Data Sheet (DS978). https://docs.amd.com/r/en-US/ds978-u55c

[9] AMD. 2025. AMD CDNA 4 Architecture. https://www.amd.com/content/ dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4- architecture-whitepaper.pdf.

[10] Alon Amid, David Biancolin, Abraham Gonzalez, Daniel Grubb, Sagar Karandikar, Harrison Liew, Albert Magyar, Howard Mao, Albert Ou, Nathan Pemberton, Paul Rigge, Colin Schmidt, John Wright, Jerry Zhao, Yakun Sophia Shao, Krste Asanović, and Borivoje Nikolić. 2020. Chipyard: Integrated Design, Simulation, and Implementation Framework for Custom SoCs. IEEE Micro 40, 4 (2020), 10–21. doi:10.1109/MM.2020.2996616

[11] Aman Arora, Samidh Mehta, Vaughn Betz, and Lizy K.John. 2021. Tensor Slices to the Rescue: Supercharging ML Acceleration on FPGAs. In The 2021 ACM/SIGDA International Symposium on Field-Programmable Gate Arrays (Virtual Event, USA) (FPGA ’21). Association for Computing Machinery, New York, NY, USA, 23–33. doi:10.1145/3431920.3439282

[12] Luca Bertaccini, Gianna Paulin, Tim Fischer, Stefan Mach, and Luca Benini. 2022. MiniFloat-NN and ExSdotp: An ISA Extension and a Modular Open Hardware Unit for Low-Precision Training on RISC-V Cores. In 2022 IEEE 29th Symposium on Computer Arithmetic (ARITH). 1–8. doi:10.1109/ARITH54963.2022.00010

[13] Andrew Boutros, Mohamed Eldafrawy, Sadegh Yazdanshenas, and Vaughn Betz. 2019. Math Doesn’t Have to be Hard: Logic Block Architectures to Enhance Low Precision Multiply-Accumulate on FPGAs. In Proceedings ofthe 2019 ACM/SIGDA International Symposium on Field-Programmable Gate Arrays (Seaside, CA, USA) (FPGA ’19). Association for Computing Machinery, New York, NY, USA, 94–103. doi:10.1145/3289602.3293912

[14] Tom M. Bruintjes, Karel H. G. Walters, Sabih H. Gerez, Bert Molenkamp, and Gerard J. M. Smit. 2012. Sabrewing: A lightweight architecture for combined floating-point and integer arithmetic. ACM Trans. Archit. Code Optim. 8, 4, Article 41 (Jan. 2012), 22 pages. doi:10.1145/2086696.2086720

[15] Yuzong Chen, Xilai Dai, Jake Hyun, Chi-Chih Chang, Wonsuk Jang, Yuheng Wu, Thierry Tambe, Jae sun Seo, and Mohamed S. Abdelfattah. 2026. RaZeR: Pushing the Limits of NVFP4 Quantization with Redundant Zero Remapping. arXiv:2501.04052 [cs.LG] https://arxiv.org/abs/2501.04052

[16] Lawrence T. Clark, Vinay Vashishtha, Lucian Shifren, Aditya Gujja, Saurabh Sinha, Brian Cline, Chandarasekaran Ramamurthy, and Greg Yeric. 2016. ASAP7: A 7-nm finFET predictive process design kit. Microelectronics Journal 53 (2016), 105–115. doi:10.1016/j.mejo.2016.04.006

[17] Brian Crafton, Xiaochen Peng, Xiaoyu Sun, Ashwin Lele, Bo Zhang, Win-San Khwa, and Kerem Akarvardar. 2025. Finding the Pareto Frontier ofLow-Precision Data Formats and MAC Architecture for LLM Inference. In 2025 62nd ACM/IEEE Design Automation Conference (DAC). 1–7. doi:10.1109/DAC63849.2025.11132989

[18] Stef Cuyckens, Xiaoling Yi, Robin Geens, Joren Dumoulin, Martin Wiesner, Chao Fang, and Marian Verhelst. 2026. Precision-Scalable Microscaling Datapaths with Optimized Reduction Tree for Eficient NPU Integration. In 2026 31st Asia and South Pacific Design Automation Conference (ASP-DAC). 611–617. doi:10.1109/ ASP-DAC66049.2026.11420756

[19] Stef Cuyckens, Xiaoling Yi, Nitish Satya Murthy, Chao Fang, and Marian Verhelst. 2025. Eficient Precision-Scalable Hardware for Microscaling (MX) Processing in Robotics Learning. In 2025 IEEE/ACM International Symposium on Low Power Electronics and Design (ISLPED). 1–7. doi:10.1109/ISLPED65674.2025.11261796

[20] William James Dally, Rangharajan Venkatesan, and Brucek Kurdo Khailany. 2024. Neural Network Accelerator Using Logarithmic-Based Arithmetic. U.S. Patent No. 11,886,980 B2, filed August 23, 2019, issued January 30, 2024. Assignee: NVIDIA Corporation. https://patents.google.com/patent/US11886980B2/en

[21] Hans Jakob Damsgaard, Konstantin J. Hoßfeld, Jari Nurmi, and Thomas B. Preußer. 2025. Parallel Accurate Minifloat MACCs for Neural Network Inference on Versal FPGAs. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems 44, 6 (2025), 2181–2194. doi:10.1109/TCAD.2024.3511343

[22] Bita Darvish Rouhani, Ritchie Zhao, Venmugil Elango, Rasoul Shafipour, Mathew Hall, Maral Mesmakhosroshahi, Ankit More, Levi Melnick, Maximilian Golub, Girish Varatkar, Lai Shao, Gaurav Kolhe, Dimitry Melts, Jasmine Klar, Renee L’Heureux, Matt Perry, Doug Burger, Eric Chung, Zhaoxia (Summer) Deng, Sam Naghshineh, Jongsoo Park, and Maxim Naumov. 2023. With Shared Microex ponents, A Little Shifting Goes a Long Way. In Proceedings ofthe 50th Annual International Symposium on Computer Architecture (Orlando, FL, USA) (ISCA ’23). Association for Computing Machinery, New York, NY, USA, Article 83, 13 pages. doi:10.1145/3579371.3589351

[23] Florent de Dinechin and Martin Kumm. 2024. Application-Specific Arithmetic. Springer. https://link.springer.com/book/10.1007/978-3-031-42808-1

[24] Florent de Dinechin, Bogdan Pasca, Octavian Cret, and Radu Tudoran. 2008. An FPGA-specific approach to floating-point accumulation and sum-of-products. In 2008 International Conference on Field-Programmable Technology. 33–40. doi:10. 1109/FPT.2008.4762363

[25] Orégane Desrentes, Benoît Dupont de Dinechin, and Julien Le Maire. 2023. Exact Dot Product Accumulate Operators for 8-bit Floating-Point Deep Learning. In 2023 26th Euromicro Conference on Digital System Design (DSD). 642–649. doi:10.1109/DSD60849.2023.00093

[26] Massimiliano Fasi, Nicholas J. Higham, Mantas Mikaitis, and Srikara Pranesh. 2021. Numerical behavior of NVIDIA tensor cores. PeerJ Computer Science 7 (2021), e330. doi:10.7717/peerj-cs.330

[27] Thomas Ferrere, Jeremy Zolnai-Lucas, Tai Li, and Adedotun Adeyemo. 2026. Vectorized Fused Dot Product. In 2026 IEEE 33rd Symposium on Computer Arithmetic (ARITH).

[28] Hasan Genc, Seah Kim, Alon Amid, Ameer Haj-Ali, Vighnesh Iyer, Pranav Prakash, Jerry Zhao, Daniel Grubb, Harrison Liew, Howard Mao, Albert Ou, Colin Schmidt, Samuel Stefl, John Wright, Ion Stoica, Jonathan Ragan-Kelley, Krste Asanovic, Borivoje Nikolic, and Yakun Sophia Shao. 2021. Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration. In Proceedings of the 58th Annual Design Automation Conference (DAC).

[29] Sungsoo Han, Dahun Choi, and Hyun Kim. 2026. BOLD-Q: Blockwise Outlier aware Logarithmic Dual-Bias Quantization for Hardware-Eficient LLM Inference. In 2026 Design, Automation & Test in Europe Conference (DATE). 1–7. doi:10.23919/ DATE69613.2026.11539596

[30] John R. Hauser. 2019. Berkeley HardFloat Floating-Point Arithmetic Package, Release 1. https://www.jhauser.us/arithmetic/HardFloat.html.

[31] Brian Hickmann,Jieasheng Chen, Michael Rotzin, Andrew Yang, Maciej Urbanski, and Sasikanth Avancha. 2020. Intel Nervana Neural Network Processor-T (NNP-T) Fused Floating Point Many-Term Dot Product. In 2020 IEEE 27th Symposium on Computer Arithmetic (ARITH). 133–136. doi:10.1109/ARITH48897.2020.00029

[32] Marc Solé i Bonet, Jannis Wolf, and Leonidas Kosmidis. 2025. A RISC-V Multicore and GPU SoC Platform with a Qualifiable Software Stack for Safety Critical Systems. arXiv:2502.21027 [cs.AR] https://arxiv.org/abs/2502.21027

[33] Gamze Islamoglu, Luca Bertaccini, Arpan Suravi Prasad, Francesco Conti, Angelo Garofalo, and Luca Benini. 2025. MXDOTP: A RISC-V ISA Extension for Enabling Microscaling (MX) Floating-Point Dot Products . In 2025 IEEE 36th International Conference on Application-specific Systems, Architectures and Processors (ASAP). IEEE Computer Society, Los Alamitos, CA, USA, 81–84. doi:10.1109/ASAP65064. 2025.00021

[34] Aaron Jarmusch and Sunita Chandrasekaran. 2026. Microbenchmarking NVIDIA’s Blackwell Architecture: An in-depth Architectural Analysis. arXiv:2512.02189 [cs.AR] https://arxiv.org/abs/2512.02189

[35] Zhe Jia, Marco Maggioni, Jefrey Smith, and Daniele Paolo Scarpazza. 2019. Dissecting the NVidia Turing T4 GPU via Microbenchmarking. arXiv:1903.07486 [cs.DC] https://arxiv.org/abs/1903.07486

[36] Zhe Jia, Marco Maggioni, Benjamin Staiger, and Daniele P. Scarpazza. 2018. Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking. arXiv:1804.06826 [cs.DC] https://arxiv.org/abs/1804.06826

[37] Himanshu Kaul, Mark Anders, Sanu Mathew, Seongjong Kim, and Ram Krishnamurthy. 2019. Optimized Fused Floating-Point Many-Term Dot-Product Hardware for Machine Learning Accelerators. In 2019 IEEE 26th Symposium on Computer Arithmetic (ARITH). 84–87. doi:10.1109/ARITH.2019.00021

[38] Faizan A. Khattak and Mantas Mikaitis. 2026. Accurate Models of NVIDIA Tensor Cores. arXiv:2512.07004 [cs.MS] https://arxiv.org/abs/2512.07004

[39] Donghyun Kim and Lee-Sup Kim. 2009. A Floating-Point Unit for 4D Vector Inner Product with Reduced Latency. IEEE Trans. Comput. 58, 7 (2009), 890–901. doi:10.1109/TC.2008.210

[40] Hansung Kim, Ruohan Richard Yan, Joshua You, Tieliang Vamber Yang, and Yakun Sophia Shao. 2025. Virgo: Cluster-level Matrix Unit Integration in GPUs for Scalability and Energy Eficiency. In Proceedings ofthe 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (Rotterdam, Netherlands) (ASPLOS ’25). Association for Com puting Machinery, New York, NY, USA, 1382–1399. doi:10.1145/3676641.3716281

[41] Yoonsung Kim, Changhun Oh, Jinwoo Hwang, Wonung Kim, Seongryong Oh, Yubin Lee, Hardik Sharma, Amir Yazdanbakhsh, and Jongse Park. 2024. DACAPO: Accelerating Continuous Learning in Autonomous Systems for Video Analytics. In 2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA). 1246–1261. doi:10.1109/ISCA59077.2024.00093

[42] Jingzhou Li, Kexiang Yang, Chufeng Jin, Xudong Liu, Zexia Yang, Fangfei Yu, Yujie Shi, Mingyuan Ma, Li Kong, Jing Zhou, Hualin Wu, and Hu He. 2024. Ventus: A High-performance Open-source GPGPU Based on RISC-V and Its Vector Extension. In 2024 IEEE 42nd International Conference on Computer Design (ICCD). 276–279. doi:10.1109/ICCD63220.2024.00049

[43] Jingzhou Li, Fangfei Yu, Mingyuan Ma, Wei Liu, Yuhan Wang, Hualin Wu, and Hu He. 2025. RISC-V-Based GPGPU With Vector Capabilities for High-Performance Computing. IEEE Transactions on Very Large Scale Integration (VLSI) Systems 33, 8 (2025), 2239–2251. doi:10.1109/TVLSI.2025.3574427

[44] Qiong Li, Chao Fang, and Zhongfeng Wang. 2023. PDPU: An Open-Source Posit Dot-Product Unit for Deep Learning Applications. In 2023 IEEE International Symposium on Circuits and Systems (ISCAS). 1–5. doi:10.1109/ISCAS46773.2023. 10182007

[45] Xinyi Li, Ang Li, Bo Fang, Katarzyna Swirydowicz, Ignacio Laguna, and Ganesh Gopalakrishnan. 2024. FTTN: Feature-Targeted Testing for Numerical Prop erties of NVIDIA & AMD Matrix Accelerators. In 2024 IEEE 24th International Symposium on Cluster, Cloud and Internet Computing (CCGrid). 39–46. doi:10.1109/CCGrid59990.2024.00014

[46] AI @ Meta Llama Team. 2024. The Llama 3 Herd of Models. arXiv:2407.21783 [cs.AI] https://arxiv.org/abs/2407.21783

[47] Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Hongyuan Liu, Qiang Wang, and Xiaowen Chu. 2025. Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis. arXiv:2501.12084 [cs.DC] https://arxiv.org/abs/2501.12084

[48] Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Qiang Wang, and Xiaowen Chu. 2024. Benchmarking and Dissecting the Nvidia Hopper GPU Architecture. In 2024 IEEE International Parallel and Distributed Processing Symposium (IPDPS). 656–667. doi:10.1109/IPDPS57955.2024.00064

[49] David R. Lutz, Anisha Saini, Mairin Kroes, Thomas Elmer, and Harsha Valsaraju. 2024. Fused FP8 4-Way Dot Product With Scaling and FP32 Accumulation. In 2024 IEEE 31st Symposium on Computer Arithmetic (ARITH). 40–47. doi:10.1109/ ARITH61463.2024.00016

[50] David R. Lutz, Anisha Saini, Mairin Kroes, Thomas Elmer, Harsha Valsaraju, and Javier D. Bruguera. 2026. Fused FP8 Many-Terms Dot Product With Scaling and FP32 Accumulation. IEEE Trans. Comput. 75, 3 (2026), 1171–1182. doi:10.1109/ TC.2025.3648544

[51] Stefan Mach, Fabian Schuiki, Florian Zaruba, and Luca Benini. 2020. Fpnew: An open-source multiformat floating-point unit architecture for energy-proportional transprecision computing. IEEE Transactions on Very Large Scale Integration (VLSI) Systems 29, 4 (2020), 774–787.

[52] Simone Machetti, Pasquale Davide Schiavone, Lara Orlandic, Darong Huang, Deniz Kasap, Giovanni Ansaloni, and David Atienza. 2026. e-GPU: An Open Source and Configurable RISC-V Graphic Processing Unit for TinyAI Applica tions. arXiv:2505.08421 [cs.AR] https://arxiv.org/abs/2505.08421

[53] Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. 2016. Pointer Sentinel Mixture Models. arXiv:1609.07843 [cs.CL] https://arxiv.org/ abs/1609.07843

[54] Asit Mishra, Jorge Albericio Latorre, Jef Pool, Darko Stosic, Dusan Stosic, Ganesh Venkatesh, Chong Yu, and Paulius Micikevicius. 2021. Accelerating Sparse Deep Neural Networks. arXiv:2104.08378 [cs.LG] https://arxiv.org/abs/2104.08378

[55] Zhiwen Mo, Lei Wang, Jianyu Wei, Zhichen Zeng, Shijie Cao, Lingxiao Ma, Naifeng Jing, Ting Cao, Jilong Xue, Fan Yang, and Mao Yang. 2025. LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference. In Proceedings ofthe 52nd Annual International Symposium on Computer Architecture (Tokyo, Japan) (ISCA ’25). Association for Computing Machinery, New York, NY, USA, 514–528. doi:10.1145/3695053.3731057

[56] Abubakr Nada, Giuseppe Maria Sarda, and Erwan Lenormand. 2025. Coopera tive Warp Execution in Tensor Core for RISC-V GPGPU. In 2025 IEEE International Symposium on High Performance Computer Architecture (HPCA). 1422–1436. doi:10.1109/HPCA61900.2025.00107

[57] Matthew Naylor, Alexandre Joannou, A. Theodore Markettos, Paul Metzger, Simon W. Moore, and Timothy M. Jones. 2024. Advanced Dynamic Scalarisation for RISC-V GPGPUs. In 2024 IEEE 42nd International Conference on Computer Design (ICCD). 260–267. doi:10.1109/ICCD63220.2024.00047

[58] Kazi Barria Nine, Connor Talley, Ajay Sharma Mandadi, Tushar Krishna, and Arijit Raychowdhury. 2025. Optimizing Sparse/Dense VEGETA Accelerator Performance with Microscaling Quantization. In 2025 IEEE International Symposium on Circuits and Systems (ISCAS). 1–5. doi:10.1109/ISCAS56072.2025.11043957

[59] NVIDIA Corporation. 2017. NVIDIA Tesla V100 GPU Architecture. https://images.nvidia.com/content/volta-architecture/pdf/volta-architecturewhitepaper.pdf.

[60] NVIDIA Corporation. 2018. NVIDIA Turing GPU Architecture. https://images. nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/ turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf

[61] NVIDIA Corporation. 2020. NVIDIA A100 Tensor Core GPU Architecture. https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidiaampere-architecture-whitepaper.pdf.

[62] NVIDIA Corporation. 2022. NVIDIA Ada GPU Architecture. https://images. nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf.

[63] NVIDIA Corporation. 2022. NVIDIA H100 Tensor Core GPU Architecture. https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c.

[64] NVIDIA Corporation. 2024. NVIDIA Blackwell Architecture Technical Brief. https://resources.nvidia.com/en-us-blackwell-architecture/blackwellarchitecture-technical-brief.

[65] NVIDIA Corporation. 2026. PTX ISA 9.4. NVIDIA Corporation. Parallel Thread Execution ISA, Version 9.4. https://docs.nvidia.com/cuda/pdf/ptx\_isa\_9.4.pdf

[66] Open Compute Project. 2023. OCP Microscaling Formats (MX) Specification v1.0. https://www.opencompute.org/documents/ocp-microscaling-formats-mxv1-0-spec-final-pdf.

[67] Gunho Park, Hyeokjun Kwon, Jiwoo Kim, Jeongin Bae, Baeseong Park, Dongsoo Lee, and Youngjoo Lee. 2025. FIGLUT: An Energy-Eficient Accelerator Design for FP-INT GEMM Using Look-Up Tables . In 2025 IEEE International Symposium on High Performance Computer Architecture (HPCA). IEEE Computer Society, Los Alamitos, CA, USA, 1098–1111. doi:10.1109/HPCA61900.2025.00085

[68] Suganth Paul, Nikhil Jayakumar, and Sunil P. Khatri. 2009. A Fast Hardware Approach for Approximate, Eficient Logarithm and Antilogarithm Computations. IEEE Transactions on Very Large Scale Integration (VLSI) Systems 17, 2 (2009), 269–277. doi:10.1109/TVLSI.2008.2003481

[69] Colin Rafel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. 2020. Exploring the Limits ofTransfer Learning with a Unified Text-to-Text Transformer. Journal ofMachine Learning Research 21, 140 (2020), 1–67. http://jmlr.org/papers/v21/20-074.html

[70] Md Aamir Raihan, Negar Goli, and Tor M. Aamodt. 2019. Modeling Deep Learning Accelerator Enabled GPUs. In 2019 IEEE International Symposium on Performance Analysis ofSystems and Software (ISPASS). 79–92. doi:10.1109/ISPASS.2019.00016

[71] Davide Rossi, Francesco Conti, Andrea Marongiu, Antonio Pullini, Igor Loi, Michael Gautschi, Giuseppe Tagliavini, Alessandro Capotondi, Philippe Flatresse, and Luca Benini. 2015. PULP: A parallel ultra low power platform for next generation IoT applications. In 2015 IEEE Hot Chips 27 Symposium (HCS). 1–39. doi:10.1109/HOTCHIPS.2015.7477325

[72] Bita Darvish Rouhani, Ritchie Zhao, Ankit More, Mathew Hall, Alireza Khodamoradi, Summer Deng, Dhruv Choudhary, Marius Cornea, Eric Dellinger, Kristof Denolf, Stosic Dusan, Venmugil Elango, Maximilian Golub, Alexander Heinecke, Phil James-Roxby, Dharmesh Jani, Gaurav Kolhe, Martin Langhammer, Ada Li, Levi Melnick, Maral Mesmakhosroshahi, Andres Rodriguez, Michael Schulte, Rasoul Shafipour, Lei Shao, Michael Siu, Pradeep Dubey, Paulius Micike vicius, Maxim Naumov, Colin Verrilli, Ralph Wittig, Doug Burger, and Eric Chung. 2023. Microscaling Data Formats for Deep Learning. arXiv:2310.10537 [cs.LG] https://arxiv.org/abs/2310.10537

[73] Nikhil Rout and Blaise Tine. 2026. RoadBlock: Rethinking GPU Tensor Core Microarchitecture for Emerging Microscaling Format Support. arXiv:2611.08526 [cs.AR] https://arxiv.org/abs/2611.08526

[74] Ebby Samson, Naveen Mellempudi, Wayne Luk, and George A. Constantinides. 2024. Exploring FPGA designs for MX and beyond. In 2024 34th International Conference on Field-Programmable Logic and Applications (FPL). 304–310. doi:10. 1109/FPL64840.2024.00049

[75] Jongwook Sohn and Earl E. Swartzlander. 2013. Improved Architectures for a Floating-Point Fused Dot Product Unit. In 2013 IEEE 21st Symposium on Computer Arithmetic. 41–48. doi:10.1109/ARITH.2013.26

[76] Jongwook Sohn and Earl E. Swartzlander. 2016. A Fused Floating-Point Four-Term Dot Product Unit. IEEE Transactions on Circuits and Systems I: Regular Papers 63, 3 (2016), 370–378. doi:10.1109/TCSI.2016.2525042

[77] Amitesh Sridharan, Asmer Hamid Ali, Yongjae Lee, Anupreetham Anupreetham, Yaotian Liu, Jef Zhang, Jae-sun Seo, and Deliang Fan. 2025. SAFER: Sparsity Integrated Compute-in-Memory AI Accelerator with a Fused Dot-Product En gine and a RISC-V CPU. In 2025 IEEE European Solid-State Electronics Research Conference (ESSERC). 433–436. doi:10.1109/ESSERC66193.2025.11214049

[78] Wei Sun, Ang Li, Tong Geng, Sander Stuijk, and Henk Corporaal. 2023. Dissecting Tensor Cores via Microbenchmarks: Latency, Throughput and Numeric Behaviors. IEEE Transactions on Parallel and Distributed Systems 34, 1 (2023), 246–261. doi:10.1109/TPDS.2022.3217824

[79] Ali Taha, Jiexiang Liu, and Hengjie Wang. 2025. Matrix Multiplication on NVIDIA’s Blackwell: Part 1 – Introduction. https://www.modular.com/blog/ matrix-multiplication-on-nvidias-blackwell-part-1-introduction

[80] Endri Taka, Ning-Chi Huang, Chi-Chih Chang, Kai-Chiang Wu, Aman Arora, and Diana Marculescu. 2025. Systolic Sparse Tensor Slices: FPGA Building Blocks for Sparse and Dense AI Acceleration. In Proceedings ofthe 2025 ACM/SIGDA International Symposium on Field Programmable Gate Arrays (Monterey, CA, USA) (FPGA ’25). Association for Computing Machinery, New York, NY, USA, 159–171. doi:10.1145/3706628.3708867

[81] Blaise Tine, Krishna Praveen Yalamarthy, Fares Elsabbagh, and Kim Hyesoon. 2021. Vortex: Extending the RISC-V ISA for GPGPU and 3D-Graphics. In MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture (Virtual Event, Greece) (MICRO ’21). Association for Computing Machinery, New York, NY, USA, 754–766. doi:10.1145/3466752.3480128

[82] Benjamin Valpey, Xinyi Li, Sreepathi Pai, and Ganesh Gopalakrishnan. 2025. An SMT Formalization of Mixed-Precision Matrix Multiplication. In NASA Formal Methods, Aaron Dutle, Laura Humphrey, and Laura Titolo (Eds.). Springer Nature Switzerland, Cham, 360–379.

[83] Jiayi Wang, Kearnan Bishop, and Ang Li. 2026. MFSA: A Multi-Format Systolic Array with Native Micro Scaling Support. arXiv:2610.19645 [cs.AR] https: //arxiv.org/abs/2610.19645

[84] Jiayi Wang, Maohua Nie, Sin-Chen Lin, C.-J. Richard Shi, and Ang Li. 2026. Trans Dot: An Area-eficient Reconfigurable Floating-Point Unit for Trans-Precision Dot-Product Accumulation for FPGA AI Engines. In 2026 IEEE 34th Annual International Symposium on Field-Programmable Custom Computing Machines (FCCM). 171–175. doi:10.1109/FCCM68464.2026.00034

[85] Yang Wang, Chen Zhang, Zhiqiang Xie, Cong Guo, Yunxin Liu, andJingwen Leng. 2021. Dual-side Sparse Tensor Core. In 2021 ACM/IEEE 48th Annual International Symposium on Computer Architecture (ISCA). 1083–1095. doi:10.1109/ISCA52012. 2021.00088

[86] Max Wipfli, Gamze İslamoğlu, Navaneeth Kunhi Purayil, Angelo Garofalo, and Luca Benini. 2026. Vmxdotp: A RISC-V Vector ISA Extension for Eficient Microscaling (MX) Format Acceleration. In 2026 Design, Automation & Test in Europe Conference (DATE). 1–7. doi:10.23919/DATE69613.2026.11539385

[87] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. 2025. Qwen3 Technical Report. arXiv:2505.09388 [cs.CL] https://arxiv.org/abs/2505.09388

[88] Feng Yu, Hongshi Tan, Yao Chen, Weng-Fai Wong, and Bingsheng He. 2026. XtraMAC: An Eficient MAC Architecture for Mixed-Precision LLM Inference on FPGA. arXiv:2605.06052 [cs.AR] https://arxiv.org/abs/2605.06052

[89] Hao Zhang, Dongdong Chen, and Seok-Bum Ko. 2019. Eficient Multiple-Precision Floating-Point Fused Multiply-Add with Mixed-Precision Support. IEEE Trans. Comput. 68, 7 (2019), 1035–1048. doi:10.1109/TC.2019.2895031

---

> 版本与来源：Ten-Four arXiv:2512.00053v4（2026-11-09），用户提供 PDF。经 MinerU 解析，使用 OpenAI 官方 Chat Completions API 的 gpt-6.1-sol 翻译和解读。数学符号与表格排版已对照 PDF 校正，参考文献保留原文；技术总结、通俗讲解和图表说明属于解读。v3 与旧版独立保留。

[各版本阅读目录](../ten-four-versions.md) · [原文 v4](https://arxiv.org/abs/2512.00053v4)
