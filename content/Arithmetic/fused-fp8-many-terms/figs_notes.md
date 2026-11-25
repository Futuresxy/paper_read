# Fused FP8 Many-Terms Dot Product With Scaling and FP32 Accumulation 图表详解

### 图 1：带缩放与 FP32 累加的融合点积

![cb17ba91d1e9dbc7bcf0d34e0c367d30baed6d21d01c99c2eb0ac802bc7730ed.jpg](images/cb17ba91d1e9dbc7bcf0d34e0c367d30baed6d21d01c99c2eb0ac802bc7730ed.jpg)

- **图意与计算目标**：Fig. 1 展示带缩放和 FP32 累加的 **fused dot product（融合点积）**。两组 FP8 向量先计算未舍入的乘积和，再缩放并加入 FP32 累加值，**仅在最终输出时舍入**，对应论文公式：
  
  $$
  d o t \_ r e s = r n d (2 ^ {- s f} \times S o P + a c c)\tag{5}
  $$

- **数据流自上而下，各模块含义如下**：

  | 图中模块或标记 | 功能与精度要求 |
  |---|---|
  | FP8 inputs | 输入两组各含 m 个元素的向量 A、B，支持 E4M3、E5M2 及混合格式 |
  | m-way SoP (no rounding) | 计算 m 对元素的乘积并求和；乘法和求和均不进行中间舍入 |
  | conversion to extended precision FP32 | 转成 FP32 类指数、但有效数更宽的表示，保留完整 SoP 信息 |
  | scaling、$2 ^ { - s f }$ | 对整个 SoP 作二进制幂缩放；sf 为 7 位非负缩放因子 |
  | FP32 adder、FP32 acc | 将缩放后的宽精度 SoP 与 FP32 累加输入相加，最终舍入并输出 dot_res |

- **关键是“融合”，不是串接普通浮点运算单元**。图中的格式转换不等于把 SoP 提前舍入成普通 FP32；“FP32 scaled SoP”也不能理解为已经压缩到标准 FP32 有效数宽度。否则，后续相消可能放大已丢失低位的影响，破坏单次舍入语义。

- **缩放只作用于 SoP，acc 从右侧直接进入加法器**，因此它不是对“点积加累加值”的整体缩放。二进制幂缩放可主要通过指数处理实现，不应把 scaling 方框理解成通用浮点乘法器。

- **该图是功能示意，而非流水线时序图**。它更直观地对应 late accumulation 的“先 SoP、后累加”；early accumulation 则将累加相关处理分散到各周期，但实现相同运算语义。最终结果仍可能有 FP32 舍入误差，**无中间舍入不等于最终结果完全无误差**。

### 图 2：晚累加数据通路

![4735a804c01fc70e3746b3566947a5b0ff86bc82cb8328f722e0488b09901faa.jpg](images/4735a804c01fc70e3746b3566947a5b0ff86bc82cb8328f722e0488b09901faa.jpg)

- **图意与接口**：Fig. 2 展示 **FP8-DOT-LA（Dot Product with Late Accumulation）**。输入为 m 对 FP8 操作数、7-bit scaling factor 和 FP32 accumulator；先精确计算并缩放 **SoP（Sum of Products）**，最后两周期才接入 accumulator，完成融合累加。

- **流水线自上而下展开**。灰色矩形表示流水寄存器，归约树中的灰色虚线框表示可能增加的流水边界。对 m = 4、8：

  | 周期 | 主要数据通路 | 指数与累加处理 |
  |---|---|---|
  | 第1周期 | 4×4 multiplier 生成 8-bit significand；扩展为 67-bit fixed-point，经 m-to-2 reduction tree 输出 pps、ppc | 5-bit adder 求乘积指数；最大 SoP 指数转换为 excess-127 后减去 sf |
  | 第2周期 | 双加法路径求 SoP 幅值，LZA 预测前导零，normalization shifter 完成规格化 | 减去 leading-zero count，修正缩放后指数 |
  | 第3周期 | 扩展精度 SoP 进入 FP32 adder | 此时接入 FP32 accumulator |
  | 第4周期 | 完成累加及最终舍入 | 输出 FP32 结果 |

- **精确对齐是核心**：left shifter 按乘积指数将各个短 significand 放入统一的宽 fixed-point 位域，**不搜索本批乘积的最大指数**。乘积在归约时转为 68-bit 2’s complement；m = 4、8 时，pps、ppc 的宽度 k 分别为 **70、71 bits**，为求和进位保留空间。

- **双加法器与 LZA 并行提速**：左侧 k-bit adder 计算正常和；右侧通过取反、HA 和进位注入实现负和的取绝对值。2:1 mux 选择正确幅值，避免加法完成后再串接补码转换。**LZA 与加法并行**，提前提供规格化移位量。

- **“晚累加”的价值与边界**：规格化后的 SoP 保留宽 fraction，**不进行中间舍入**；末端可复用经过加宽修改的、支持 FMA 的 FP32 adder，有利于已有浮点执行单元的 CPU 集成。论文给出的 **4-cycle、3.6 GHz** 对应 **3 nm 综合实现**，不是芯片实测；更多乘积项可能需要在归约树内增加周期。

### 图 3：8 位乘积扩展为定点表示

![05563331688d4130201240ff8e44497def27c5b7a2b2925414dfad583e937dd5.jpg](images/05563331688d4130201240ff8e44497def27c5b7a2b2925414dfad583e937dd5.jpg)

- **图意与位置**：这是论文图3“8-bit products expanded to fixed-point”，说明 **Late Accumulation（LA，晚累加）**如何把不同指数的8-bit乘积，放入统一的67-bit Fixed-Point（定点）表示，使后续加法能够保留完整精度。

- **视觉元素对应关系**：

  | 图中元素 | 含义 |
  |---|---|
  | 四条横框 | 四个乘积的对齐示例，并非只能支持DOT4 |
  | 左端66、右端0 | 67-bit定点数的位编号，左侧位权更高 |
  | 灰色区 | 8-bit乘积有效数所占的位置，**不表示每一位都是1** |
  | 白色区 | 扩展后未被乘积有效位占据的位置，填0 |
  | 右侧共同指数标记 | 各行采用统一的位权参考，而非各自独立的浮点尺度 |

- **从上到下理解对齐**：第一行灰色区最靠右，对应最低乘积指数尺度；最后一行最靠左，对应最高尺度；中间两行展示中间指数情况，且有效位区间可以重叠。正文给出的指数尺度从2⁻²⁸到2³¹，相差59，因此需要 **8＋59＝67 bit**，才能完整容纳所有可能的位置，避免截断低位。

- **核心机制**：LA以由项数决定的**最大可能SoP指数**作为共同参考，而不必先找出本批乘积中的最大指数。各乘积仅根据自身指数确定放置位置，随后进入Carry-Save压缩树。图中展示的是对齐结果；具体译码与布线逻辑见图4。

- **精度与位宽边界**：67 bit是单个乘积的幅值宽度，加入符号并转为2’s complement后为68 bit；DOT4、DOT8求和分别扩展至70、71 bit。**无截断对齐保证SoP精确求和**；抵消产生的前导零随后通过规格化处理，最终在FP32累加后仅舍入一次。该图是数据表示示意，**不是时序波形或芯片实测结果**。

### 图 4：乘积对齐

![31fee0518c6c2787dfd78030f4330c323e95061690aa08c26ade6b83ccd19470.jpg](images/31fee0518c6c2787dfd78030f4330c323e95061690aa08c26ade6b83ccd19470.jpg)

- **图意与定位****：**Fig. 4 展示晚累加架构（FP8-DOT-LA）的 **Product alignment**：把每个 8-bit 乘积有效数，按其指数放入宽定点格式，为后续精确求和做准备，而不是执行浮点舍入。

- **四步数据流：**

  | 图中步骤 | 硬件操作 | 作用 |
  |---|---|---|
  | i）Construct Bitmask | 将 6-bit excess-31 乘积指数译码为 **64-bit one-hot mask** | 用唯一的“1”标记乘积位的位置，替代最大指数搜索及移位距离计算 |
  | ii）Skew Bitmask | 按乘积各位的相对位置，错开同一掩码 | 保持 8 个有效数位之间固定的位权关系 |
  | iii）Apply Bitmask | 将各乘积位复制成向量，与对应错位掩码进行 **AND** | 乘积位为 1 时保留定位标记，为 0 时清零 |
  | iv）Combine | 对每个定点输出位列执行 **8-input OR** | 合并定位后的各位，生成展开乘积 |

- **为何可以无损对齐？**正文给出乘积最大指数差为 **59**，因此采用 **67-bit fixed-point** 容纳不同指数下的完整乘积。对齐依据是固定数值坐标，而非本批输入中的最大指数，因而不必先做跨乘积比较。

- **如何理解图中符号？**红色“1”突出掩码选中的位置；底部红色“x”表示取决于输入的乘积位，**不是被丢弃或精度不确定的位**。OR 仅组合单个乘积的各位，**不负责多个乘积相加**；后者交给 carry-save reduction tree。

- **设计价值与边界：**该结构以译码、AND 和 OR 网络替代传统移位路径，图中“Replaces log2 shifter”并非指“替代 2-bit 移位器”。它只描述乘积定位，**不包含缩放、归一化或最终舍入**；本图也未单独量化该机制的面积、时序或功耗收益。

### 图 5：DOT4 与 DOT8 归约树

![8fdf9e4cbf7f9b304d79be930f1522aeb944727c9c373dacbfa563b4041714b8.jpg](images/8fdf9e4cbf7f9b304d79be930f1522aeb944727c9c373dacbfa563b4041714b8.jpg)

- **图意与位置**：该图对比晚累加微架构 FP8-DOT-LA 的 **DOT4、DOT8 reduction tree**。它将已经定点展开、对齐的多个 FP8 乘积压缩成两路输出 **pps（sum）和 ppc（carry）**，属于乘积和 SoP 的计算阶段，尚未加入 FP32 accumulator。

- **基本计算机制**：每个 **3-2 CSA（Carry-Save Adder）** 将三个输入压缩为两路，避免每层进行贯穿整个字长的进位传播。末端 pps、ppc 是冗余表示，**不是两个独立结果**；二者在下一周期相加，才得到完整 SoP。

- **结构差异**：DOT8 先并行压缩多组输入，再逐层汇合，因此不需要串行执行八次加法，但压缩路径比 DOT4 更深。下表的 CSA 数量仅统计图中明确标注的完整“3-2 CSA”方框，不包含虚线特殊单元。

  | 对比项 | DOT4 | DOT8 |
  |---|---:|---:|
  | 乘积输入 | p0–p3 | p0–p7 |
  | 完整 3-2 CSA 方框 | 2 | 6 |
  | SoP 二补码位宽 | 70 bit | 71 bit |
  | 最终输出 | pps、ppc | pps、ppc |

- **符号修正是关键细节**：图中的 **s0–s7** 对应乘积符号。负乘积的一补码还需补入“+1”才能形成二补码；这些修正量被分散注入压缩树。小型 HA 和虚线框 **“HA, CSA in 0”** 用于相关列的特殊处理，使补码转换与压缩融合，避免另设串行转换步骤。

- **时序含义**：增加输入主要带来更多压缩层级，而非显著增加位宽。作者为 DOT8 调整了前两个周期，使两种操作均达到 **3.6 GHz、4 周期延迟**；这里的四周期指完整单元，不是压缩树本身。该结果来自 **3 nm 工具综合，并非芯片实测**。作者预计 DOT16 所需的五层压缩树难以全部放入首周期，可能需要新增流水级。

### 图 6：早累加数据通路

![d3dcf8a98a41dac0fb2bb1239bae1299fcafb60579f60086019117b66fd1f1dd.jpg](images/d3dcf8a98a41dac0fb2bb1239bae1299fcafb60579f60086019117b66fd1f1dd.jpg)

- **图意与核心机制**：图6展示专用的 **FP8-DOT-EA（early accumulation）** 数据通路：并行计算 m 组 FP8 乘积，缩放后与 FP32 accumulator 相加，最后仅舍入一次。“早累加”指**从第一周期开始处理累加器**，而非第一周期就完成求和。

- **按四周期读取数据流**：

  | 周期 | 图中主要模块 | 功能 |
  |---|---|---|
  | 1 | 5-b add、4×4 mul、9b sub、8b sub、MUX | 生成乘积指数与补码有效数；计算缩放 Anchor、累加器移位距离及 major exponent |
  | 2 | right shifter、bi-directional shifter、m-to-2 reduction tree、LR aligner、CSA、adder | 完成乘积与累加器对齐，压缩并相加，得到未规格化结果 |
  | 3 | leading sign counter、sign-magnitude converter、left shifter | 并行统计前导符号位、求绝对值，再规格化并调整指数 |
  | 4 | LGS-bit detector、mantissa/exponent incrementer、result combiner | 执行 RNE 舍入，处理尾数进位并组装 FP32 结果 |

- **Anchor 替代动态最大指数搜索**：各乘积对齐到预设参考位置，无须先比较全部乘积指数。按式(7)，m 为4、8时 Anchor 分别为34、35。乘积对齐跨两周期：第一周期完成1、2、4位移位，第二周期完成8、16、32位移位，**减少中间宽数据寄存器**。

- **累加器独立对齐**：左侧根据 scaled Anchor 与 accumulator exponent 的差值决定方向；累加器指数更大时左移，更小时右移。**单个 bi-directional shifter** 配合 LR aligner，使累加器与压缩树输出 pps、ppc 进入共同位权空间，再经 CSA 和进位传播加法器求和。缩放不改变乘积之间的相对对齐。

- **精度与扩展边界**：补码运算简化有符号归约，规格化后才检测 L、G、S 位并舍入，**没有中间舍入**。图中额外虚线寄存器表示可选流水切分；更多项或更高频率可能需要增加周期。论文的四周期、3.6 GHz对应 **3 nm 综合实现**，不是芯片实测结果。

### 图 7：EA 设计中的 4×4 位乘法单元

![d9a92ad9e50b7261c4305f4d080fb10aa118307c12e749987bb8e901eb0582ab.jpg](images/d9a92ad9e50b7261c4305f4d080fb10aa118307c12e749987bb8e901eb0582ab.jpg)

- **图7展示 EA（Early Accumulation）设计中的 4×4 significand 乘法器**，数据自上而下流动。E4M3、E5M2 输入先统一为 E5M3，因此每个 significand 为4位；指数处理与后续 anchor 对齐不在本图中。

- **核心流程是“部分积压缩—条件取反—补偿加法—进位传播”**：
  
  | 图中阶段 | 主要操作 | 作用 |
  |---|---|---|
  | reduction level 0 | HA、FA 压缩前三行部分积 | 减少同权重列中的待加位 |
  | reduction level 1 | 纳入第四行部分积继续压缩 | 得到两行 carry-save 结果 |
  | inversion level | 两排 XOR 受 usm 控制 | 对两行结果分别条件取反 |
  | half reduction level | 一排 HA 再压缩并接入补偿位 | 为最终加法准备操作数 |
  | carry-propagation | 9位 carry-propagate adder，标为 Σ | 输出有符号乘积 |

- **usm 表示异号相乘，是符号转换的关键控制信号**。同号时 XOR 不改变数据；异号时同时取反两行。若两行分别为 \(x\)、\(y\)，负乘积需要计算 \(\overline{x}+\overline{y}+2\)。因此不能只取反或只补一个1；电路通过低位输入和 carry-in（cin）注入补偿。

- **关键优化是把 two’s complement 转换并入乘法收尾过程**，而不是先完成无符号乘积，再串接 incrementer 求负。这样避免增加串行转换路径；同时，在乘积尚未扩展为宽位对齐数据之前处理符号，可降低后续 reduction tree 与 accumulation 的复杂度。

- **结论边界**：作者将该结构用于改善延迟、面积和功耗；本图属于微架构示意，并非芯片实测结果，也未单独量化各级收益。

### 作者照片：David R. Lutz

![d529a67357ea1f7568bd2875ad75af0ec16b6d5c283e7d200f382af410c0f03c.jpg](images/d529a67357ea1f7568bd2875ad75af0ec16b6d5c283e7d200f382af410c0f03c.jpg)

- **图片性质与内容**：这是一张用于论文作者简介的**正面上半身肖像**。画面采用浅色背景，人物身穿蓝白格纹衬衫，构图集中于头部与肩部；不包含电路结构、实验数据或技术流程。

- **配套作者信息**：论文中与该图片相邻的简介介绍的是 **David R. Lutz（Senior Member, IEEE）**。据该简介，他于 **1996 年**获得 **The Ohio State University** 计算机科学博士学位。

- **专业背景**：论文介绍其为 **Arm CPU Engineering Group 的 Fellow**，领导面向高性能处理器、GPU 和 AI accelerator 的算术单元设计团队。其主要技术兴趣是 **floating-point microarchitecture**，曾承担八代乘法／加法单元的大部分设计与实现工作，并拥有超过 **75 项**已授权美国专利的发明人署名。

- **与论文的关系及解读边界**：该肖像用于呈现作者身份，其配套简介说明了作者在计算机算术与浮点执行单元方面的工程背景。**肖像本身不构成技术证据**，不能据此判断本文 FP8 dot product 方案的面积、功耗、时序表现或芯片实现状态。

### 作者照片：Anisha Saini

![7fb1b65d60cdf804efaccfd193de53b46a8c9c1122970c84b429299c3d32244a.jpg](images/7fb1b65d60cdf804efaccfd193de53b46a8c9c1122970c84b429299c3d32244a.jpg)

- **图片性质**：这是一张用于论文作者简介的正面头像，采用浅色背景、头肩构图。图片不包含电路结构、实验数据或性能曲线，**不属于技术图表**。

- **配套文字信息**：该图片所在位置的简介介绍的是 **Anisha Saini（Senior Member, IEEE）**。以下信息来自用户提供的论文文字，而非依据面部特征推断。

  | 项目 | 论文简介中的信息 |
  |---|---|
  | 本科学历 | 2011 年获得印度 Amity University 的 B.Tech. 学位 |
  | 硕士学历 | 2013 年获得美国 University of Southern California 的计算机体系结构 M.Sc. 学位 |
  | 任职情况 | 2019 年加入美国得克萨斯州奥斯汀的 Arm Ltd.；论文发表时任 Principal Design Engineer |
  | 主要职责 | 开发面向下一代 ARM ISA 的微体系结构与 RTL 代码，重点关注执行单元 |
  | 此前经历 | 曾在 Intel Corporation 和 Altera 担任 System on Chip Design Engineer |
  | 学术服务 | ISCAS Review Committee 成员 |

- **与论文的关系**：配套简介体现了该作者在**执行单元、微体系结构和 RTL 设计**方面的工程背景，与论文讨论的 FP8 dot product 硬件实现方向相关。但论文未在这段简介中说明她具体负责 FP8-DOT-LA 或 FP8-DOT-EA 的哪一部分，**不能据此分配个人技术贡献**。

- **解读边界**：这张肖像的作用是辅助作者介绍，不能用来判断设计性能、综合结果或功耗表现；这些技术结论应依据论文正文及相应图表。

### 作者照片：Mairin Kroes

![855543e8ab24ea9c17916948c85f4aa3e61c3b0d13ba449f37bb907a3bb95231.jpg](images/855543e8ab24ea9c17916948c85f4aa3e61c3b0d13ba449f37bb907a3bb95231.jpg)

- **图片性质**：这是一张用于论文作者简介的**人物肖像**，不是实验结果、微架构示意图或性能图表。其作用是配合作者背景介绍，不承载技术论证。

- **视觉内容**：画面采用竖幅、浅色背景和正面头肩构图，面部居中，裁切较紧；可见深色短发、少量面部胡须及部分衣领。背景简洁，没有文字、坐标、图例或其他数据元素。

- **文档配套信息**：该图片路径对应的文字是 **Mairin Kroes 的作者简介**。以下信息来自论文文字，而非依据肖像推断：
  - **教育背景**：分别于 **2017 年、2020 年**获得荷兰 **Delft University of Technology** 的学士和硕士学位。
  - **任职经历**：于 **2020 年**加入英国 Cambridge 的 **Arm Ltd.**；论文简介记载其职位为 **Senior Engineer**。
  - **专业方向**：主要关注 **functional verification（功能验证）**、**computer arithmetic（计算机算术）**及执行单元的 **microarchitecture（微架构）**开发。
  - **此前经历**：求学最后一年在爱尔兰 **Xilinx Research Labs** 工作，该机构现属 **AMD Research and Advanced Development**。

- **解读边界**：肖像本身不能说明作者在 **FP8-DOT-LA** 或 **FP8-DOT-EA** 中承担的具体设计工作，也不能证明论文的面积、时序或功耗结论；这些应以正文和相应结果表为依据。

### 作者照片：Thomas Elmer

![e8b3584dae3d03919a0622d712a86910a82e2f2b62a0782c344bcbab48aac6ef.jpg](images/e8b3584dae3d03919a0622d712a86910a82e2f2b62a0782c344bcbab48aac6ef.jpg)

- **图片性质**：这是一张作者个人肖像，采用浅色背景、正面头肩构图，人物身着灰色衬衫。它属于论文的**作者简介配图**，不是微架构示意图或实验结果图。

- **对应作者**：根据论文中与该图片配套的作者简介，该肖像对应 **Thomas Elmer**。简介记载，他于 **1988 年**获得 Rochester Institute of Technology 的 Computer Engineering 学士学位。

- **专业背景**：论文发表时，他任职于美国 Austin 的 **Arm**，担任 **Distinguished Engineer**，主要从事计算机算术逻辑与电路设计。他是 **28 项已授权专利**的独立或共同发明人，涉及算术数据通路、向量处理、脉动阵列和加密。

- **相关经历与解读边界**：作者简介还列出其参与 AWS **Inferentia** 开发、**Trainium** 早期研究，以及在 Centaur Technology 从事 **X86 ISA** 算术执行单元设计的经历。这些信息体现其算术硬件设计背景，但**不能据此确定他在本文中的具体分工**，也不能将肖像作为设计性能或芯片实测的证据。

### 作者照片：Harsha Valsaraju

![a22266325df577a86072bfab1d02cfdf2acb6931fcb4925e9c0ccd8e9e90c691.jpg](images/a22266325df577a86072bfab1d02cfdf2acb6931fcb4925e9c0ccd8e9e90c691.jpg)

- **图片性质与对应信息**：根据所提供论文的图文编排，该图片配属于 **Harsha Valsaraju** 的作者简介，是**作者肖像**，不是技术示意图、实验结果或硬件实物照片。

- **画面内容**：图片采用纵向、正面头肩构图，背景为浅色，人物居中，面部与深色长发构成主要视觉内容。画面没有文字、坐标、图例或电路结构，其用途是辅助呈现作者信息。

- **教育背景**：配套简介记载，她于 **2013 年**获得印度 **National Institute of Technology, Calicut** 的电气工程 B.Tech. 学位，于 **2018 年**获得美国 **University of Michigan, Ann Arbor** 的计算机工程 M.Sc. 学位。

- **职业背景**：据论文发表时的简介，她于 **2018 年加入 Arm Austin**，担任 CPU Engineering Team 算术团队的 **Staff Engineer**；此前曾在 **Arm Bangalore** 担任 **Verification Engineer**。

- **与论文的关联及解读边界**：她是本文共同作者，其简介所述算术团队工作背景与论文的计算机算术主题相关。但**肖像及简介不能证明个人承担了哪部分设计工作**，也不提供 FP8 点积单元的面积、时序或功耗证据；这些需要依据正文和相应技术图表分析。

### 作者照片：Javier D. Bruguera

![fe500ac7c765d1affe9f5b71fbabc24f96adebfc85bf6009f037b1812d7c312f.jpg](images/fe500ac7c765d1affe9f5b71fbabc24f96adebfc85bf6009f037b1812d7c312f.jpg)

- **图片性质**：这是一张白色背景的正面半身作者肖像，人物身穿深色上衣。它属于论文末尾的**作者简介配图**，不是微架构示意图、实验图或性能对比图。

- **对应作者**：根据所提供论文中与该图片配套的简介，该图用于介绍 **Javier D. Bruguera**。这一对应关系来自文档编排与文字说明，而非依据面部特征判断。

- **学术与工作背景**：他于 **1984 年、1989 年**分别获得西班牙 **University of Santiago de Compostela** 的学士和博士学位，并于 **1997 年**成为该校正教授。其 Arm 经历包括：**2015 年**加入英国 Cambridge 的 **ARM Ltd.**，**2016–2019 年**任职于美国 Austin 的 **ARM Inc.**，并于 **2019 年**返回 Cambridge。

- **与论文主题的联系**：作者简介列出的研究方向包括 **computer arithmetic**，以及浮点、整数和向量算法与微架构，与本文的 **FP8 dot product、FP32 accumulation** 研究主题密切相关。但**肖像及简介不能说明其具体贡献分工，也不能作为论文性能或硬件实现结果的证据**。

---

> 来源与处理：用户提供的 IEEE Transactions on Computers 75(3), 1171–1182, 2026 年 3 月正式版，DOI: 10.1109/TC.2025.3648544。经 MinerU 解析，使用 OpenAI 官方 API 的 gpt-6.1-sol 翻译和解读；参考文献保留原文，作者简介完整翻译。表 VI 恢复原文用红色标出的不确定计数。技术总结、通俗讲解和图表说明属于解读。ARITH 2024 DOT4 版独立保留。

[算术论文目录](../index.md) · [ARITH 2024 DOT4 译文](../fused-fp8-dot4/translation_notes.md) · [原文入口](https://doi.org/10.1109/TC.2025.3648544)
