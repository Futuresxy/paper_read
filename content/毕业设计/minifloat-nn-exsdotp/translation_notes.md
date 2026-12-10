# MiniFloat-NN and ExSdotp: An ISA Extension and a Modular Open Hardware Unit for Low-Precision Training on RISC-V Cores 原文翻译

# MiniFloat-NN 和 ExSdotp：面向 RISC-V 核低精度训练的 ISA 扩展与模块化开源硬件单元

Luca Bertaccini\*, Gianna Paulin\*, Tim Fischer\*, Stefan Mach‡, Luca Benini\*†  
\*IIS，苏黎世联邦理工学院，瑞士；†DEI，博洛尼亚大学，意大利；‡Axelera AI，瑞士  
{lbertaccini, pauling, fischeti, lbenini}@iis.ee.ethz.ch; stefan.mach@axelera.ai

摘要—近年来，低精度格式通过减少神经网络（NN）模型的内存占用并提高底层硬件架构的能效，推动了神经网络训练与推理的重大突破。面向神经网络推理的窄位宽整数数据类型已得到广泛研究，并已成功推进至三值和二值表示的极限。相比之下，大多数面向训练的平台至少使用 16 位浮点（FP）格式。直到最近，8 位浮点格式等更低精度的数据类型以及混合精度技术才开始在硬件实现中得到探索。我们提出了 MiniFloat-NN，这是一种面向低精度神经网络训练的 RISC-V 指令集架构扩展，支持两种 8 位和两种 16 位浮点格式，以及扩展精度运算。该扩展包含将结果累加到更大位宽格式中的点积求和指令，以及扩展精度和非扩展精度两种形式的三项加法指令。我们实现了一个 ExSdotp 单元，以在硬件中高效支持这两类指令。ExSdotp 模块的融合特性可避免连续两次浮点加法因不满足结合律而造成的精度损失，同时，与级联两个扩展精度融合乘加单元相比，其面积和关键路径长度均减少约 30%。我们在一个 SIMD 封装模块中复制 ExSdotp 模块，并将其集成到一个开源浮点单元中；该浮点单元与一个开源 RISC-V 核相结合，为未来面向低精度和混合精度神经网络训练的可扩展架构奠定了基础。一个包含八个扩展后处理器核、共享暂存存储器的集群采用 12 nm FinFET 工艺实现，在 0.8 V、1.26 GHz 条件下计算 FP8-to-FP16 GEMM 时，能效最高可达 575 GFLOPS/W。

## I. 引言

随着机器学习日益普及，对神经网络（NN）训练的需求呈指数级增长。如今，NN 模型所需的总计算量比仅仅两年前增加了多达三个数量级 [1]。为了高效执行这些工作负载，用于 NN 训练的硬件架构需要快速演进，尤其是因为所需的性能与效率提升无法仅靠工艺微缩实现，还需要算法和架构上的改进。机器学习的指数级增长以及训练 NN 模型的需求，也带来了越来越大的能源消耗和碳排放影响 [2]，这进一步推动了对前沿节能架构的投入。

近年来，更紧凑的数据类型推动了高效 NN 训练与推理领域的根本性突破 [3]。这些新的低精度格式显著减小了 NN 模型的内存占用，并缩小了处理单元（PE）的数据通路，从而降低了整体功耗。研究表明，NN 算法对采用低精度格式所引入的噪声具有很强的容忍度。尤其是用于推理的窄位宽整数数据类型，甚至低至三值和二值格式 [4], [5]，都已得到广泛研究。然而，NN 训练需要浮点（FP）格式提供的更大动态范围，通常至少采用 16 位 FP 数据类型。直到最近，研究人员才开始探索将 8 位格式与 16 位格式结合使用的混合精度方案 [6], [7]。

将混合精度、低位宽训练方面的算法进展与微架构增强相结合，例如开发新的功能单元和加速器，可以进一步提升性能与效率。大多数现代 CPU 已支持融合乘加（FMA）运算，其精度高于分别执行 FP 乘法和加法指令。作为 NN 模型推理与训练的基本运算，点积和也是采用专用硬件模块实现的理想候选。

将多个 FMA 融合为单个乘积和（即点积）单元后，只需执行一次规格化和舍入，从而改善功能单元的精度、面积、时序和功耗。通过设计专用矩阵乘法加速器，将点积模块进行横向扩展，还可以获得更大的收益，张量核心就是这样的例子 $[8]$ 。对于面向 NN 的工作负载，当累加结果以更宽的格式返回时，点积运算尤为有用，因为这样能够保留更高的计算精度。本文将此类运算称为扩展精度运算。

在当今业界领先的架构中，已经可以观察到这一趋势，其中 A64FX [9]、H100 GPU [8] 和 [10] 中提出的 IBM 训练加速器，是专用化程度逐渐提高的三个系统实例。第一种架构最为灵活，面向高性能计算，配备了能够执行向量 FMA 的 512 位 SIMD 浮点单元（FPU）。GPU 则进一步专门针对数据并行计算进行设计，其控制开销比向量处理器更低。它包含大量 CUDA 核心，每个核心每周期能够执行一条 FMA 指令，同时还包含若干大型张量核心，每个张量核心每周期最多能够执行 1024 次 8 位 FP 精度的点积运算。第三种设计则完全针对高效 NN 训练与推理进行了专用化设计。它实现了两个由混合精度单元组成的 $8 \times 8$ 阵列，每个混合精度单元每周期支持执行八次采用 8 位 FP 格式的扩展精度点积运算，或八次 16 位 FMA 运算。

在基于 RISC-V 的开源学术设计中，Manticore $[11]$ 提供了一个值得关注的设计空间实例。这是一种基于 chiplet、可分层扩展的架构，通过复制计算集群构建而成，每个集群中的八个计算核心和一个 DMA 核心共享一块暂存存储器。在该架构中，一个微型 RISC-V 核心 $[12]$ 与一个大型 FP 加速器 $[13]$ 相耦合，并通过指令集架构（ISA）扩展来最大限度地提高 FPU 利用率。Manticore 既不支持当前日益流行的关键低精度 FP 格式，也没有为 NN 计算的基本运算——扩展精度点积和——提供融合运算单元。

本文提出一种新型参数化 FP SIMD 单元，支持 NN 训练的核心运算，并支持两种 8 位格式和两种 16 位格式（图 1）。得益于其简便的参数化方案，可以快速为该单元定义新格式。我们既对该硬件单元进行独立评估，也在一个源自 Manticore 的开源 RISC-V 核心集群中对其进行评估，并将新的 NN 训练能力集成到该集群中。本文的主要贡献如下：

1) 我们设计了一个开源的参数化多格式单元，支持扩展精度点积和（ExSdotp）指令，以及非扩展精度和扩展精度的三操作数加法，分别称为向量内部求和（Vsum）和扩展精度向量内部求和（ExVsum）。与采用扩展精度 FMA（ExFMA）进行计算相比，该硬件单元可实现 $2\times$ 加速；与两个 ExFMA 单元级联的方案相比，其面积和关键路径均减少了 30%，同时避免了连续两次 FP 加法因不满足结合律而导致的精度损失。我们将 ExSdotp 单元集成到名为 FPnew $^{1}$ [13] 的开源多格式 FPU 中。

2) 我们定义了 MiniFloat-NN：一种面向众核架构、利用新计算单元实现低精度 FP 训练的 RISC-V ISA 扩展。我们将增强后的 FPU 集成到一个基于 Snitch 核心 $^{2}$ [12] 的开源 RISC-V 八核集群中，该集群支持新的 ISA 扩展，并共享一块可快速访问的软件管理暂存存储器。

3) 我们对独立的 ExSdotp 单元和增强后的计算集群进行了详细评估，给出了面积、性能、能效和精度结果。

## II. 相关工作

## A. 用于神经网络训练的浮点格式

训练中采用低于 32 位格式的趋势始于 FP16 数据类型，此后涌现出大量新提出的格式。图 1 概述了神经网络训练中相关的浮点格式。由于许多训练算法能够受益于比 FP16 所能提供的更大动态范围，TensorFlow-32（TF32）[14] 和 bfloat16 [15] 近年来受到广泛关注。这两种格式均保留了 FP32 的 8 位指数及其相应的动态范围，同时将尾数位数分别减少至 10 位和 7 位。

![](images/71f0ccbabf152e85cf6a66a7b834b11bb3fa49d96939d8b5a0e4c1889d053cd3.jpg)  
图 1. 神经网络训练中相关的浮点格式。图中给出了每种数据类型的指数（绿色）和尾数（蓝色）位宽。

由于尾数数据通路在浮点运算单元的面积和功耗中占主导地位，减小尾数位宽能够在相同面积开销下部署更多计算单元，并且相比减少指数位数，可以实现更大的效率提升。此外，bfloat16 通过采用不同于 IEEE-754 规范的舍入和特殊情况处理方式得到了进一步优化，例如将次正规数置零 $[15]$。在 A100 GPU 上，TF32 相较于其前代 V100 GPU 上的 FP32 计算实现了 $10\times$ 的性能加速 $[14]$，而在 NVIDIA A100 上使用 bfloat16 而非 TF32，则可实现 $2\times$ 的性能。然而，由于尾数位数较少，bfloat16 乘积的累加通常采用 FP32 执行。为降低对更高精度累加的需求，IBM 推出了 DLFloat $[16]$，这是一种由 6 位指数和 9 位尾数组成的 16 位格式，其动态范围和精度介于 FP16 与 bfloat16 之间。最后，由于不同应用从不同数据类型中获益的程度不同，Nannarelli 提出了一种可变精度的 16 位格式 $[17]$，可将其设置为表示 FP16、bfloat16、DLFloat，以及一种具有 7 位指数和 9 位指数的附加数据类型。

使用低精度格式带来的显著收益推动研究人员探索并验证采用 8 位浮点格式训练模型的可行性 [6], [7]。其中两种格式受到了特别关注，我们将其称为 FP8 和 FP8alt。FP8 包含 5 位指数和 2 位尾数，因此能够提供与 FP16 相同的动态范围；FP8alt 则具有 4 位指数和 3 位尾数。Sun 等人 [7] 在前向传播中采用 FP8alt、在反向传播中采用 FP8，展示了在大量神经网络训练任务上的显著改进。然而，这些研究依赖软件仿真，尚未在硬件平台上复现。NVIDIA 最近发布了 H100 GPU [8]，支持这些 8 位格式，相较于 16 位数据类型可实现 $2 \times$ 的加速。尽管如此，支持此类格式的硬件架构仍然很少，从应用角度开展的研究也不充分。

目前正在研究和提出的浮点数据类型种类繁多，因此需要一个灵活的开源硬件平台，以便快速探索和支持新格式。

## B. 相关架构

作为多种计算内核中的关键运算，FMA 指令得到了大多数现代处理器的支持，通常采用非扩展精度形式。然而，在 NN 训练场景下，扩展精度运算尤为值得关注，因为它们能够在使用低精度格式的同时保持较高的准确性 $[18]$ 。为满足这一需求，研究人员探索了多种 ExFMA 实现。Brunie $[19]$ 提出了一种 ExFMA 单元，对 FP16 输入进行乘法运算，并以更高精度累加；Mach 等人 $[13]$ 则设计了一种用于跨精度计算的 FPU，其中包含一个多格式 FMA，能够对多种浮点格式执行 ExFMA。然而，如图 2 左侧所示，ExFMA 无法高效利用浮点寄存器文件。由于其不平衡的特性，它们仅访问两个源寄存器中各一半的数据，因此无法充分利用能够打包存储在这些寄存器中的全部信息，却会完整使用第三个源寄存器和目标寄存器。此外，要利用全部寄存器文件空间，还需要进行子字访问，并使用多条指令来覆盖所有可能的源操作数位置。相比之下，ExSdotp 指令能够使用全部可用数据，如图 2 右半部分所示，从而避免这些缺点。

![](images/c065e28e8ccc71744ae12cfae74aba0b595d9ec597c5ec98e45aa4d14987ce35.jpg)  
图 2. 寄存器文件利用率：ExFMA 与 ExSdotp 的对比。对于 ExFMA，每个周期只能处理两个源寄存器中各一半的数据；而使用 ExSdotp 则可以充分利用保存在寄存器文件中、并能够传递到 FPU 接口的全部信息。

计算 $a \times b + c \times d + e$ 的带累加扩展精度点积单元可以采用分立式或融合式设计。前者将两个 ExFMA 模块依次级联，如图 3 所示。融合式设计需要更多的工程投入，因为它涉及实现并不简单的三项浮点加法 [20]。然而，融合式设计只需进行一次规格化和舍入，从而改善模块的面积、时序和准确性，因此通常是更好的选择。

Sohn 和 Swartzlander [21] 开发了一种计算 $a \times b + c \times d$ 的融合浮点点积单元。此外，他们还设计了一种非扩展精度三项浮点加法器 [22]，将其与点积单元结合，即可构成带累加的点积单元。这两种设计仅针对单精度和双精度实现，并非面向扩展精度运算而设计。Intel 为 Nervana NN 处理器设计了一种融合浮点多项点积单元 [23]，能够计算 32 个乘积并以更高精度进行累加。该单元以 bfloat16 格式计算乘积，并以单精度累加结果。然而，它不支持目前在 NN 训练领域日益受到关注的 8 位格式。Nervana 点积单元通过加宽内部数据通路，减少因相消引起大幅规格化移位时产生的精度损失，但无法完全避免此类损失。这些损失对低精度浮点格式的影响更大，因为其最终结果对微小变化更为敏感。

Zhang 等人 [24] 和 Mao 等人 [25] 提出了两种具有多精度点积计算能力的学术设计。然而，这些模块同样不支持 8 位浮点数据类型。相比之下，IBM AI 芯片 [10] 支持 FP8 和 FP8alt 扩展精度点积，但对 DLFloat 仅支持 FMA。

![](images/3f1718a68e83ba283fd5ef46bdfd0b8771c8bf55aff336c20792cf9cd46d8f81.jpg)  
图 3. 使用两个 ExFMA 单元与使用一个专用 ExSdotp 单元计算 ExSdotp 指令的对比。注意，第一种方案实际计算的是 $a * b + (c * d + e)$ ，在浮点运算中，这不一定等于 $a * b + c * d + e$ 。

由于低精度数据类型在准确性与动态范围之间存在显著权衡，支持多种格式可以动态适应应用需求。Nannarelli $[17]$ 开发的 FPU 通过定义一种新的可变精度数据类型来应对这一问题，该类型可以设置为 FP16、bfloat16、DLFloat，以及第四种 16 位自定义格式。然而，该设计未考虑对 8 位格式的支持。

最后，FPnew [13] 具有高度参数化的特点，能够处理从 8 位到 64 位的多种浮点数据类型，并支持快速定义新格式。不过，它不支持点积指令。由于 FPnew 具有高度可配置的环境，我们选择这一开源设计作为本工作的起点。FPnew 还具有另一项优势：它已集成到一个灵活且高效的计算集群 [12] 中，该集群可以通过分层复制构成大型众核系统 [11]，从而能够在实际硬件平台上快速探索我们的扩展。

在本工作中，我们开发了一种开源 ExSdotp 单元，支持两种 8 位格式和两种 16 位格式，并分别以更高的 16 位和 32 位精度进行累加。我们的设计具有高度参数化的特点，便于定义和探索新格式。我们将一个 SIMD ExSdotp 模块集成到名为 Snitch [12] 的轻量级开源 RISC-V 处理器中，构建了具备低精度 NN 训练能力的计算集群，并通过一个名为 MiniFloat-NN 的自定义 RISC-V 扩展来扩展其 ISA。尽管面向 NN 训练的 ISA 扩展已应用于商业产品，例如 Habana Gaudi2 [26]，但这些扩展大多是闭源的，缺乏有关实现开销明细和设计权衡的公开信息。本文对所提出的硬件单元和 ISA 扩展进行了详细描述与评估。

## III. 架构

下文将在第 III-A 节讨论所支持的浮点格式，并在第 III-B 节和第 III-C 节介绍新型浮点 ExSdotp 单元的架构，该单元能够在同一数据通路上计算 ExVsum 和 Vsum。第 III-D 节讨论如何将该单元集成到一个开源、模块化且高能效的多格式 FPU 中；第 III-E 节则介绍用于评估的 PE 架构，该 PE 配备 MiniFloat-NN 扩展，并使用我们增强后的、具备 SIMD ExSdotp 功能的 FPU。

表 I  
ExSdotp 单元针对各项运算所支持的源格式与目标格式组合

<table><tr><td rowspan="2">源格式</td><td colspan="5">目标格式</td></tr><tr><td>FP32</td><td>FP16alt</td><td>FP16</td><td>FP8</td><td>FP8alt</td></tr><tr><td>FP32</td><td>Vsum</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>FP16alt</td><td>ExSdotp/ExVsum</td><td>Vsum</td><td>Vsum</td><td>-</td><td>-</td></tr><tr><td>FP16</td><td>ExSdotp/ExVsum</td><td>Vsum</td><td>Vsum</td><td>-</td><td>-</td></tr><tr><td>FP8</td><td>-</td><td>ExSdotp/ExVsum</td><td>ExSdotp/ExVsum</td><td>Vsum</td><td>Vsum</td></tr><tr><td>FP8alt</td><td>-</td><td>ExSdotp/ExVsum</td><td>ExSdotp/ExVsum</td><td>Vsum</td><td>Vsum</td></tr></table>

## A. 支持的浮点格式

开源 FPnew 单元具有高度参数化的特性，允许设计者选择一组特定的受支持浮点格式，并快速定义新格式，从而支持对新数据类型的快速研究。在本工作中，我们添加了 FP8alt 的定义，并启用了以下浮点格式：

• FP64：11 位指数，52 位尾数

• FP32：8 位指数，23 位尾数

• FP16：5 位指数，10 位尾数

• FP16alt：8 位指数，7 位尾数

• FP8：5 位指数，2 位尾数

• FP8alt：4 位指数，3 位尾数

FP16alt 的指数和尾数位宽与广泛使用的 bfloat16 一致，但遵循 IEEE-754 关于舍入和次正规数处理的规定。

扩展后的 FPU 对所有启用的格式均支持除除法和平方根以外的全部 RISC-V 浮点指令。对于 ExSdotp 单元，我们重点关注低精度格式。扩展精度运算支持从 8 位到 16 位以及从 16 位到 32 位格式的计算，而非扩展精度的 Vsum 则针对 8 位、16 位和 32 位浮点格式实现，如表 I 所示。

## B. ExSdotp 单元

ExSdotp 单元接收五个操作数，其中四个输入采用 w 位源格式（src\_fmt），一个累加器输入采用 2w 位目标格式（dst\_fmt），以计算采用 2w 位目标格式的点积累加结果：

$$
E x S d o t p _ {2 w} = a _ {w} \times b _ {w} + c _ {w} \times d _ {w} + e _ {2 w}\tag{1}
$$

ExSdotp 模块与其他所有 IEEE-754 运算一样处理次正规数，并支持参数化配置流水线级数。每个 ExSdotp 单元实例均受源格式和目标格式参数配置所启用的最大指数位宽和尾数位宽约束。对于已启用但指数域和/或尾数域较窄的格式，其指数域和尾数域分别映射到较宽指数域的低位和较宽尾数域的高位。这种映射方案既允许在同一数据通路上执行较低精度的计算，也允许以极低的面积开销添加略有不同的新浮点格式。一个 16 位到 32 位模块可以支持表 I 中指定的所有格式组合，而一个较窄的 8 位到 16 位单元可以支持 ExSdotp 的所有组合，但 {src\_fmt: FP16/FP16alt, dst\_fmt: FP32} 除外。

ExSdotp 单元中的数据流如图 4 所示。为简洁起见，图中未绘出指数数据通路；该通路负责计算指数差，用于对两个乘积和累加器进行排序，并计算移位量。源格式和目标格式的最大尾数位数加一（隐含的 1）分别记为 $p\_src$ 和 $p\_dst$。

![](images/5240ba950f7e8324755483075c7d10e3335842a6a5bca10851b772076fb37411.jpg)  
图 4. ExSdotp 数据流：蓝色框中给出了数据通路各阶段的信息打包方式示例（请注意，本图既未包含指数数据通路，也未包含各次移位后生成的粘滞位）。ExSdotp 运算接收四个 w 位输入和一个 2w 位累加器，而 Vsum 接收三个 2w 位输入，生成一个 2w 位输出。

首先，计算两个尾数乘积，生成位宽为 $(2 \times p\_src)$ 的结果。请注意，$(2 \times p\_src)$ 可能不同于 $p\_dst$。为使尾数乘积与累加器 $e_{p\_dst}$ 具有相同的精度，需要对其补零。

$$
\mathrm {prod\_ {a} b} _ {(p \_ d s t)} = \{a _ {(p \_ s r c)} \times b _ {(p \_ s r c)}, 0 _ {(p \_ d s t - 2 \times p \_ s r c)} \}\tag{2}
$$

完成这一步后，剩下的就是三项加法。由于浮点加法不满足结合律，三项融合浮点加法会带来额外的挑战 $[20]$。因此，两次连续的浮点加法若按不同顺序执行，可能产生不同的结果。Higham $[27]$ 表明，对于同号数据，在求和前按递增顺序排列操作数更为有利；而在存在严重相消的情况下，则更适合采用递减顺序。针对我们的特定用例，Demmel 和 Hida $[28]$ 证明，当使用更宽的累加器且加数数量有限时，递减排序可以实现较高的精度。在我们的硬件单元中，我们通过将三个加数按递减顺序排序、提高内部精度，以及仅实现一个规格化和舍入阶段来应对精度损失。

![](images/bd0d0b85532ebc50823585f83f3e402528bff32f222feca38035e703b11b93ad.jpg)  
图 5. 扩展后 FPU 的框图，其中放大展示了 ExSdotp SIMD 模块。

为实现三项加法，我们首先对三个加数进行排序，找出绝对值最大的 $\max_{(p\_dst)}$、居中的 $\operatorname{int}_{(p\_dst)}$ 和最小的 $\min_{(p\_dst)}$。通过补零以匹配逐步提高的内部精度（例如，$\{\operatorname{int}_{(p\_dst)}, 0_{(p\_dst+3)}\}$）后，将居中和最小的加数按照它们与最大加数之间的指数差（$\exp_{max} - \exp_{int}$）进行右移。

$$
\mathbf {s u m} _ {(2 \times p \_ d s t + 4)} = \mathbf {m a x} _ {(2 \times p \_ d s t + 3)} + \mathbf {i n t} _ {(2 \times p \_ d s t + 3)}\tag{3}
$$

在将最大和居中的加数相加（3）后，通过补零额外增加 $p_{src}$ 位（$\{\text{sum}_{(2\times p_{dst}+4)}, 0_{p_{src}}\}$），以防止在最大加数为正规数与次正规数的乘积时发生灾难性相消。在规格化和舍入之前的最后一步，将最小加数累加到补零后的和中。

$$
\begin{array}{r l} \text { sum\_final } _ {(2 \times p \_ d s t + p \_ s r c + 5)} & = \text { sum\_max } _ {(2 \times p \_ d s t + p \_ s r c + 4)} \\ & + \min _ {(2 \times p \_ d s t + p \_ s r c + 4)} \end{array}\tag{4}
$$

首先将绝对值最大的两个加数相加，并在每一步逐渐增加位宽，使我们能够避免执行两次浮点加法时可能出现的精度损失。如果第一次求和产生非零值，那么即使第二次加法发生相消，提高后的精度也能保证足够的精度位。反之，如果第一次求和产生精确为零的结果，则直接将最小加数赋给第二次求和的结果，从而恢复最小加数中可能有用的被移出位。

## C. 在 ExSdotp 数据通路上实现 ExVsum 和 Vsum

通过将输入 $b_{w}$ 和 $d_{w}$ 设为一，ExSdotp 单元可以执行 ExVsum（5）。

$$
E x V s u m _ {2 w} = a _ {w} + c _ {w} + e _ {2 w}\tag{5}
$$

如第 III-B 节所述，该单元已经包含执行非扩展精度三项加法所需的全部逻辑。为支持采用较宽 dst\_fmt 的非扩展精度 Vsum（6），我们使用 a\_vs 和 c\_vs 字段扩展操作数 a 和 c，将这两个输入的位宽增加到 dst\_fmt 的位宽。通过旁路两个尾数乘法器来添加对 Vsum 的支持，如图 4 所示。

$$
V s u m _ {2 w} = a _ {2 w} + c _ {2 w} + e _ {2 w}\tag{6}
$$

![](images/f44eb3e6cae4d2f730deff24441160370f94be5db225bf6ec58ca3ecd10c97d3.jpg)  
图 6. 一个由八个 Snitch 计算核和一个额外的 DMA 核组成的集群，其中每个计算核均与扩展了 ExSdotp 功能的 FPnew 耦合。

此类运算可用于对执行 SIMD ExSdotp 后打包在寄存器中的结果进行归约和累加（见图 2）。

## D. SIMD 封装与 FPnew 集成

FPnew 原生采用模块化组织方式，每个模块负责一个运算组：ADDMUL、DIVSQRT、COMP（比较）和 CONV（转换）。在实例化顶层模块时，可以通过参数禁用各个模块。与 Snitch 耦合的 FPU 配置禁用了 DIVSQRT，因此不包含相应模块。对于用于评估的 PE，我们将 ExSdotp SIMD 封装作为新的运算组模块 SDOTP 集成到 FPnew 中。由于所提出的 PE 支持双精度指令，浮点寄存器文件包含 64 位条目。这使得单个浮点寄存器可以打包两个 FP32、四个 FP16/FP16alt 或八个 FP8/FP8alt 值。FPnew 接口每周期最多接受三个 64 位输入操作数，并产生一个 64 位输出。因此，我们的 SIMD 封装由两个 16 位到 32 位和两个 8 位到 16 位的 ExSdotp 单元组成，这意味着它每周期最多可以计算两次 16 位到 32 位或四次 8 位到 16 位的 ExSdotp 运算。SIMD 封装还负责从 64 位输入中解包出五个操作数，并将结果打包为 64 位，如图 5 所示。

![](images/890fe60ec8827417ab66ac7f56837c24ff30f6ffdae9333bfe6a758d85972596.jpg)  
(a)

![](images/3bc9290438fd9b505381364170663183f296aca1d71b483bce6be3cfcc8548db.jpg)  
(b)  
图 7. 面积结果：(a) ExSdotp 单元与由两个 ExFMA 模块构成的模块组之间的比较，后者以级联方式连接，可执行非融合的扩展精度点积求和指令；(b) 扩展后 FPU 的面积构成。

## E. MiniFloat-NN PE

我们基于 Snitch $[12]$ 构建用于评估的 PE。Snitch 是一款微型开源 32 位 RISC-V 处理器，通过可容忍延迟的加速接口与一个支持单精度和双精度浮点运算的 FPnew $[13]$ 实例耦合。Snitch 使用两种自定义 ISA 扩展，使 FPU 利用率达到 90% 以上。流语义寄存器（SSR）扩展将规则的加载或存储访问模式映射到固定的浮点寄存器，从而有效消除大多数隐式加载和存储指令；浮点重复指令（FREP）扩展则允许缓冲并重复执行一段 FPU 指令序列，以避免分支指令造成的循环开销，并减轻指令缓存的压力。

为了构建 MiniFloat-NN PE，我们将原生 FPnew 实例替换为增强后的 FPU，并扩展 Snitch 译码器以支持新指令。我们将 SDOTP 运算组的流水线寄存器级数设置为 3，ADDMUL 设置为 3，CAST 设置为 2，COMP 设置为 1。由于编码空间有限，我们没有针对位宽相同的不同浮点格式重复设置同一条指令。相反，替代格式——FP16alt 和 FP8alt——由浮点控制与状态寄存器（CSR）中新增的两个位 src\_is\_alt 和 dst\_is\_alt 控制。因此，FP16alt 内核与 FP16 内核仅相差一次 CSR 写入。MiniFloat-NN 扩展通过添加 ExSdotp、ExVsum 和 Vsum SIMD 指令来增强 smallFloat $^{3}$ 扩展：

\- exsdotp rd, rs1, rs2

$$
\bullet \text { exvsum } \quad \text { rd }, \text { rs1 }, \text { rs2 }
$$

$$
\bullet \quad v s u m \quad r d, r s 1
$$

对于这三类指令，rd 同时也充当 rs3/rs2，作为累加器，其中打包的数据精度高于 rs1/rs2 中打包的数据。

为了评估这些扩展，我们在 Snitch 集群中使用所提出的支持 MiniFloat-NN 的 PE 替换原生 Snitch 核。在该集群中，八个这样的计算 PE 共享一个具有 32 个存储体的暂存存储器、一个 DMA 核和一个 L1 指令缓存，如图 6 所示。

## IV. 实验结果

我们从面积、性能、能效和精度方面评估所提出的 ExSdotp 单元和增强后的计算集群，并将其与相关的最先进（SoA）架构进行比较。

支持 MINIFLOAT-NN 的 SNITCH 集群的性能 $^{\dagger}$  
表 II

<table><tr><td rowspan="2">GEMM 规模</td><td colspan="3">基于 FMA</td><td colspan="2">基于 ExSdotp</td></tr><tr><td>FP64 [周期]</td><td>FP32 [周期]</td><td> <span class="math-inline">FP16^*</span>  [周期]</td><td>FP16 到  <span class="math-inline">FP32^*</span>  [周期]</td><td>FP8 到  <span class="math-inline">FP16^*</span>  [周期]</td></tr><tr><td>64 × 64</td><td>37306</td><td>20195</td><td>12232</td><td>10968</td><td>7019</td></tr><tr><td>64 × 128</td><td>-</td><td>38058</td><td>20726</td><td>20169</td><td>11165</td></tr><tr><td>128 × 128</td><td>-</td><td>-</td><td>83890</td><td>80709</td><td>43244</td></tr><tr><td>128 × 256</td><td>-</td><td>-</td><td>-</td><td>-</td><td>82501</td></tr></table>

$^{\dagger}$ 仅列出所有数据均可容纳于本地存储器的 GEMM 规模。$^{*}$ 未报告替代格式内核的结果，因为它们与标准格式内核仅相差一次 CSR 写入。

![](images/78f0d7779fa660969506dd21dbbc0019db06e1408288b68b9bf1a9cad297f3e2.jpg)  
图 8. 性能：不同 GEMM 规模下各浮点格式的 FLOP/周期。

## A. 面积与时序

我们使用 SYNOPSYS FUSION COMPILER 2021.06 对 ExSdotp 单元进行综合，并采用 GLOBALFOUNDRIES 的 12 nm FinFET 工艺，对支持 Minifloat-NN 的集群进行综合、布局和布线。首先，我们考察不含任何流水线级的独立 ExSdotp 单元，并在最坏情况工艺角（0.72 V，125 °C）下设定较为宽松的 333 MHz 时钟目标。由于两个级联的 ExFMA 模块可以执行一次点积运算，因此我们将所设计的 16-to-32-bit 和 8-to-16-bit 单元与一组支持相同数据类型的两个 ExFMA 模块进行比较。需要注意的是，级联 ExFMA 单元执行的运算并不完全相同，因为它会进行两次舍入，而且不能缓解浮点加法非结合性可能带来的不利影响。此外，级联 ExFMA 无法计算 Vsum。由于级联中的第二个 ExFMA 单元需要将第一个单元的输出作为输入，在没有流水线寄存器的实现中，每个 ExFMA 实例都必须工作在 667 MHz，才能确保整个级联结构像 ExSdotp 单元一样运行在 333 MHz。我们在这一约束下对 FPnew ExFMA 单元进行综合，并在图 7a 中给出面积结果。与两个 ExFMA 相比，ExSdotp 的面积约减少 30%，关键路径延迟约缩短 30%。

随后，我们对扩展后的 Snitch 集群进行综合、布局和布线，目标是在最坏情况下达到 950 MHz。为实现更高的频率，我们在增强型 FPU 中为 SDOTP 运算组插入 3 级流水线寄存器，为 ADDMUL 插入 3 级，为 CAST 插入 2 级，为 COMP 插入 1 级。扩展后的计算集群面积为 4.3 MGE，在典型工艺角（0.8 V，25 °C）下可达到 1.26 GHz。ExSdotp

表 III  
支持低精度格式的 FPU 对比（前四行）与 MINIFLOAT-NN 扩展评估（后两行）

<table><tr><td rowspan="2">设计</td><td rowspan="2">工艺</td><td rowspan="2">电压</td><td rowspan="2">频率</td><td rowspan="2">面积</td><td rowspan="2">点积</td><td colspan="4">性能 [FLOP/cycle]<sup>a</sup></td><td rowspan="2">峰值吞吐量 [GFLOPS]</td><td rowspan="2">能效<sup>d</sup>[GFLOPS/W]</td></tr><tr><td>FP16alt<sup>c</sup></td><td>FP16<sup>c</sup></td><td>FP8<sup>c</sup></td><td>FP8alt<sup>c</sup></td></tr><tr><td>ExSdotp FPU</td><td>12 nm</td><td>0.8 V</td><td>1.26 GHz</td><td>0.019 mm<sup>2</sup></td><td>是</td><td>8/8</td><td>8/8</td><td>16/16</td><td>16/16</td><td>20.2 (exFP8)</td><td>1631 (exFP8)</td></tr><tr><td>FPnew [13]</td><td>22 nm</td><td>0.8 V</td><td>0.923 GHz</td><td>0.049 mm<sup>2</sup></td><td>否</td><td>4/8</td><td>4/8</td><td>8/16</td><td>-/-</td><td>14.8 (FP8)</td><td>1245 (FP8)</td></tr><tr><td>Mao 等人 [25]<sup>b</sup></td><td>28 nm</td><td>1.0 V</td><td>1.43 GHz</td><td>0.013 mm<sup>2</sup></td><td>是</td><td>-/-</td><td>-/20</td><td>-/-</td><td>-/-</td><td>28.6 (FP16)</td><td>975 (FP16)</td></tr><tr><td>Zhang 等人 [24]<sup>b</sup></td><td>90 nm</td><td>1.0 V</td><td>0.667 GHz</td><td>0.191 mm<sup>2</sup></td><td>是</td><td>-/-</td><td>8/8</td><td>-/-</td><td>-/-</td><td>5.3 (FP16)</td><td>113 (FP16)</td></tr><tr><td>MiniFloat-NN Snitch</td><td>12 nm</td><td>0.8 V</td><td>1.26 GHz</td><td>0.52 mm<sup>2</sup></td><td>是</td><td>8/8</td><td>8/8</td><td>16/16</td><td>16/16</td><td>160 (exFP8)</td><td>575 (exFP8)</td></tr><tr><td>Snitch [12]</td><td>22 nm</td><td>0.8 V</td><td>1 GHz</td><td>0.66 mm<sup>2</sup></td><td>否</td><td>-/-</td><td>-/-</td><td>-/-</td><td>-/-</td><td>16 (FP64)</td><td>80 (FP64)<sup>e</sup></td></tr></table>

$^{a}$ 我们仅报告与低精度格式相关的性能。表中所有设计也均支持 FP32 和 FP64。  
$^{b}$ 仅包含 FMA 和 ExSdotp 单元。不支持格式转换和比较等其他运算组。  
$^{c}$ 性能以扩展/非扩展的形式报告，并按 1 ExSdotp = 4 FLOP、1 FMA = 2 FLOP 计算。  
$^{d}$ 对于 FPU，报告峰值能效；对于集群，报告计算 GEMM 时达到的能效。  
$^{e}$ [12] 中的 Snitch 集群在执行 FP32 GEMM 时达到了 104 GFLOPS/W。由于评估时未支持向量 FMA，因此其能效提升源于在 FP64 FMA 数据通路上执行 FP32 FMA 时活动率的降低。

SIMD 模块的面积为 44.5 kGE，占 FPU 总面积的 27%，而 FPU 的面积为 165 kGE（图 7b）。

## B. 性能

我们针对不同格式和问题规模，实现并评测了一组基于 FMA 和 ExSdotp 的通用矩阵乘法（GEMM）内核。我们仅考虑能够完全容纳于 128 kB 本地暂存存储器中的 GEMM 规模。这些内核使用扩展后的 LLVM-12 编译器进行编译，并通过内建函数使用我们的新指令。所有实现的内核都使用了 Snitch 的 SSR 和 FREP 自定义 ISA 扩展 [12]。我们在增强后的 Snitch 集群上运行这些内核，并使用 MENTOR QUESTASIM，通过周期精确的 RTL 仿真测量执行周期数。

使用我们新的扩展指令能够显著减少内存占用。利用新增的 8-to-16-bit ExSdotp 支持，内存中最多可容纳 $128 \times 256$ 的 GEMM，而仅使用 FP16 的内核和 FP64 内核所能容纳的规模分别为 $128 \times 128$ 和 $64 \times 64$。

MiniFloat-NN 扩展使 16-to-32-bit GEMM 和 8-to-16-bit GEMM 的峰值利用率分别达到 8 FLOP/cycle 和 16 FLOP/cycle。这是 ExFMA 所能实现的峰值性能的两倍，因为其 SIMD 实现存在寄存器堆利用低效的问题，见图 2。此外，与采用 dst\_fmt 计算的非扩展 FMA 相比，其峰值利用率提高了一倍；与采用 src\_fmt 计算的非扩展 FMA 相比，其峰值性能相同，同时提供了更高的内部精度。

总执行周期数和实际达到的性能分别见表 II 和图 8。与 FP16 FMA 内核相比，使用 16-to-32-bit ExSdotp 可将周期数最多减少 10%。这一收益来自扩展运算：与基于 FMA 的内核相比，它使计算结束时需要归约的中间结果数量减半。

在问题规模不变的情况下，将格式位宽减半所带来的加速比在最坏情况下为 $1.56 \times$，而非理想的 $2 \times$。造成这一偏差的原因是，设置 SSR 流和初始化寄存器所产生的开销基本保持不变，而重复循环内的计算指令数量却减半了。随着问题规模增大，这些开销对结果的影响会越来越小。$128 \times 256$ FP8-to-FP16 GEMM 的 FLOP/cycle 分别达到 $128 \times 128$ FP16-to-FP32 GEMM 和 $64 \times 64$ FP64 GEMM 的 $1.96\times$ 和 $7.23\times$。需要注意的是，FP64 内核既不采用扩展运算，也不采用 SIMD，因此不会受到这些额外开销的影响。

表 IV  
EXSDOTP 与 EXFMA 的精度比较

<table><tr><td rowspan="2">运算</td><td rowspan="2">格式</td><td colspan="3">相对于 FP64 的相对误差 <span class="math-inline">^{\dagger}</span> </td></tr><tr><td>n = 500</td><td>n = 1000</td><td>n = 2000</td></tr><tr><td>ExSdotp</td><td>FP16-to-FP32</td><td>0</td><td> <span class="math-inline">1.1 \times 10^{-7}</span> </td><td> <span class="math-inline">5.4 \times 10^{-7}</span> </td></tr><tr><td>ExFMA</td><td>FP16-to-FP32</td><td> <span class="math-inline">7.6 \times 10^{-7}</span> </td><td> <span class="math-inline">1.8 \times 10^{-6}</span> </td><td> <span class="math-inline">9.9 \times 10^{-7}</span> </td></tr><tr><td>ExSdotp</td><td>FP8-to-FP16</td><td> <span class="math-inline">5.9 \times 10^{-4}</span> </td><td> <span class="math-inline">2.7 \times 10^{-3}</span> </td><td> <span class="math-inline">3.9 \times 10^{-3}</span> </td></tr><tr><td>ExFMA</td><td>FP8-to-FP16</td><td> <span class="math-inline">5.9 \times 10^{-4}</span> </td><td> <span class="math-inline">8.2 \times 10^{-3}</span> </td><td> <span class="math-inline">1.2 \times 10^{-2}</span> </td></tr></table>

$^{\dagger}$ 用于误差计算的 FP64 基准结果会转换为 FP32/FP16。

## C. 功耗与能效

为评估完成布局布线的扩展集群的功耗与能效，我们使用 MENTOR QUESTASIM 对基于 ExSdotp 的 GEMM 进行仿真，并标注开关活动数据。我们使用 SYNOPSYS PRIMEPOWER 提取典型条件（0.8 V，25 °C）下的平均功耗。在 1.26 GHz 下计算 128 × 256 的 FP8-to-FP16 GEMM 时，MiniFloat-NN 集群实现了 128 GFLOPS 的性能，功耗为 224 mW，因此能效达到 575 GFLOPS/W（其中，1 次 ExSdotp 计为 4 FLOP）。与原生 Snitch 系统相比，我们的扩展集群表现更优：[12] 中采用 22 nm 工艺实现的原生 Snitch 系统在 1 GHz、0.8 V、25 °C 条件下计算 FP64 GEMM 时，能效达到 80 GFLOPS/W。我们的扩展集群运行 FP8-to-FP16 内核时，能效达到原生 Snitch 系统执行双精度计算时的 7.2×。表 III 的最后两行通过对比扩展集群及其基线版本，总结了 MiniFloat-NN RISC-V 扩展在系统层面带来的收益。

## D. 精度

为评估所提出的 ExSdotp 单元的精度，我们对数量不断增加的点积进行累加。我们以源精度随机生成服从高斯分布的输入，然后分别使用以下运算进行累加：(i) 低精度 ExSdotp，(ii) 低精度 ExFMA，以及 (iii) FP64 ExFMA。表 IV 给出了 ExSdotp 单元与 ExFMA 的比较结果，比较指标为相对于 FP64 黄金模型的相对误差。

由于不同误差可能在累加过程中相互抵消，精度结果会随所选输入数量而变化。然而，对于 FP16-to-FP32 和 FP8-to-FP16 工作负载，ExSdotp 单元始终表现出比 ExFMA 更高的精度。输入操作数的位宽越小，精度提升的绝对幅度越大。

## E. SoA 对比

表 III 将我们增强后的 FPU 与其基线版本 FPnew，以及另外两种支持低精度运算的近期 SoA 架构进行了比较。Mao 等人 [25] 和 Zhang 等人 [24] 提出的 PE 能够以 16 位及更高的不同精度执行 SIMD FMA 或点积运算，而 FPnew 还支持 FP8。然而，它们均无法处理 FP8alt 数据。得益于所提出的 ExSdotp SIMD 单元，我们的扩展 FPU 在所选混合精度 FPU 中实现了最高的能效。其能效达到 Zhang 等人 [24] 开发的模块的 $14.4\times$，以及 Mao 等人 [25] 提出的多精度 PE 的 $1.7\times$。此外，在处理 FP8 数据时，其能效比 FPnew 高出 $30\%$，并且在使用扩展精度运算时，峰值性能达到 FPnew 的两倍。

## V. 结论

我们提出了一种用于在 RISC-V 核上进行低精度 NN 训练的 ISA 扩展。新指令由所提出的 SIMD 单元执行，该单元由一组计算扩展精度 FP 点积的模块组成，并复用相同硬件来计算扩展精度和非扩展精度的三项加法。ExSdotp 单元支持两种 16 位和两种 8 位输入格式。得益于模块的参数化设计，可以快速定义和探索新格式。与扩展精度 FMA 相比，所提出的 ExSdotp 模块能够完成两倍的计算量，更高效地利用 FP 寄存器堆，同时提供更高的精度。最后，该 ISA 扩展已在一个开源 PE 中实现，该 PE 由一个小型 RISC-V 处理器和一个通过我们的 SIMD ExSdotp 单元增强的 FPU 耦合而成。由八个此类扩展 PE 组成、采用 $12\mathrm{nm}$ 工艺实现的集群，在 $1.26\mathrm{GHz}$、$0.8\mathrm{V}$ 条件下计算 FP8-to-FP16 GEMM 时，峰值性能达到 160 GFLOPS，能效达到 575 GFLOPS/W。

## REFERENCES

[1] S. Lie, “Thinking outside the die: Architecting the ML accelerator of the future,” https://www.microarch.org/micro54/media/lie-keynote.pdf, 54th IEEE/ACM International Symposium on Microarchitecture, 2021, Accessed: 2022-14-03.

[2] C.-J. Wu et al., “Sustainable ai: Environmental implications, challenges and opportunities,” Proceedings of Machine Learning and Systems, vol. 4, 2022.

[3] A. Rodriguez et al., “Lower numerical precision deep learning inference and training,” Intel White Paper, vol. 3, pp. 1–19, 2018.

[4] H. Alemdar, V. Leroy, A. Prost-Boucle, and F. Pétrot, “Ternary neural networks for resource-efficient ai applications,” in 2017 international joint conference on neural networks (IJCNN). IEEE, 2017, pp. 2547–2554.

[5] H. Qin, R. Gong, X. Liu, X. Bai, J. Song, and N. Sebe, “Binary neural networks: A survey,” Pattern Recognition, vol. 105, p. 107281, 2020.

[6] N. Wang, J. Choi, D. Brand, C.-Y. Chen, and K. Gopalakrishnan, “Training deep neural networks with 8-bit floating point numbers,” Advances in neural information processing systems, vol. 31, 2018.

[7] X. Sun et al., "Hybrid 8-bit floating point (hfp8) training and inference for deep neural networks," Advances in neural information processing systems, vol. 32, 2019.

[8] “Nvidia Hopper architecture in-depth,” https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/, Accessed: 2022-18-04.

[9] R. Okazaki et al., “Supercomputer Fugaku cpu a64fx realizing high performance, high-density packaging, and low power consumption,” Fujitsu Technical Review, pp. 2020–03, 2020.

[10] S. K. Lee et al., “A 7-nm four-core mixed-precision ai chip with 26.2-tflops hybrid-fp8 training, 104.9-tops int4 inference, and workload-aware throttling,” IEEE Journal of Solid-State Circuits, vol. 57, no. 1, pp. 182–197, 2021.

[11] F. Zaruba, F. Schuiki, and L. Benini, “Manticore: A 4096-core risc-v chiplet architecture for ultraefficient floating-point computing,” IEEE Micro, vol. 41, no. 2, pp. 36–42, 2020.

[12] F. Zaruba, F. Schuiki, T. Hoefler, and L. Benini, “Snitch: A tiny pseudo dual-issue processor for area and energy efficient execution of floating-point intensive workloads,” IEEE Transactions on Computers, vol. 70, no. 11, pp. 1845–1860, 2020.

[13] S. Mach, F. Schuiki, F. Zaruba, and L. Benini, “Fpnew: An open-source multiformat floating-point unit architecture for energy-proportional trans-precision computing,” IEEE Transactions on Very Large Scale Integration (VLSI) Systems, vol. 29, no. 4, pp. 774–787, 2020.

[14] J. Choquette, W. Gandhi, O. Giroux, N. Stam, and R. Krashinsky, “Nvidia a100 tensor core gpu: Performance and innovation,” IEEE Micro, vol. 41, no. 2, pp. 29–35, 2021.

[15] “Bfloat16: The secret to high performance on cloud tpus,” https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus, Accessed: 2022-18-04.

[16] A. Agrawal et al., “Dlfloat: A 16-b floating point format designed for deep learning training and inference,” in 2019 IEEE 26th Symposium on Computer Arithmetic (ARITH). IEEE, 2019, pp. 92–95.

[17] A. Nannarelli, “Variable precision 16-bit floating-point vector unit for embedded processors,” in 2020 IEEE 27th Symposium on Computer Arithmetic (ARITH). IEEE, 2020, pp. 96–102.

[18] G. Henry, P. T. P. Tang, and A. Heinecke, “Leveraging the bfloat16 artificial intelligence datatype for higher-precision computations,” in 2019 IEEE 26th Symposium on Computer Arithmetic (ARITH). IEEE, 2019, pp. 69–76.

[19] N. Brunie, “Modified fused multiply and add for exact low precision product accumulation,” in 2017 IEEE 24th Symposium on Computer Arithmetic (ARITH). IEEE, 2017, pp. 106–113.

[20] Y. Tao, G. Deyuan, F. Xiaoya, and R. Xianglong, “Three-operand floating-point adder,” in 2012 IEEE 12th International Conference on Computer and Information Technology. IEEE, 2012, pp. 192–196.

[21] J. Sohn and E. E. Swartzlander, “Improved architectures for a floating-point fused dot product unit,” in 2013 IEEE 21st Symposium on Computer Arithmetic. IEEE, 2013, pp. 41–48.

[22] J. Sohn and E. E. Swartzlander, “A fused floating-point three-term adder,” IEEE Transactions on Circuits and Systems I: Regular Papers, vol. 61, no. 10, pp. 2842–2850, 2014.

[23] B. Hickmann, J. Chen, M. Rotzin, A. Yang, M. Urbanski, and S. Avancha, "Intel Nervana neural network processor-t (nnp-t) fused floating point many-term dot product," in 2020 IEEE 27th Symposium on Computer Arithmetic (ARITH). IEEE, 2020, pp. 133-136.

[24] H. Zhang, D. Chen, and S.-B. Ko, “Efficient multiple-precision floating-point fused multiply-add with mixed-precision support,” IEEE Transactions on Computers, vol. 68, no. 7, pp. 1035–1048, 2019.

[25] W. Mao et al., “A configurable floating-point multiple-precision processing element for hpc and ai converged computing,” IEEE Transactions on Very Large Scale Integration (VLSI) Systems, vol. 30, no. 2, pp. 213–226, 2021.

[26] “Habana gaudi2 white paper,” https://habana.ai/wp-content/uploads/pdf/2021/gaudi2-whitepaper.pdf, Accessed: 2022-13-07.

[27] N. J. Higham, “The accuracy of floating point summation,” SIAM Journal on Scientific Computing, vol. 14, no. 4, pp. 783–799, 1993.

[28] J. Demmel and Y. Hida, “Accurate and efficient floating point summation,” SIAM Journal on Scientific Computing, vol. 25, no. 4, pp. 1214–1248, 2004.

---

> 来源与处理：2022 IEEE 29th Symposium on Computer Arithmetic (ARITH), pp. 1–8，用户提供 PDF，DOI: 10.1109/ARITH54963.2022.00010。经 MinerU 解析并对照 PDF 校对，使用 OpenAI 官方 API 的 gpt-6.1-sol 翻译和解读。参考文献保留原文；技术总结、通俗讲解和图表说明属于解读。

[毕业设计分类目录](../index.md) · [原文入口](https://doi.org/10.1109/ARITH54963.2022.00010)
