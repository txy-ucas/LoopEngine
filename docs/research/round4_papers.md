# LoopEngine Round 4 论文调研：压低 host batch-4 单步延迟 + 低接受率场景不倒退

- 整理时间：2026-12-27 22:40（UTC+8）
- 目标引擎：LoopEngine（Apple Silicon 统一内存 + MLX，Ouro-1.4B，batch=1，greedy）
- 对应 Cursor 云端任务：`bc-53abd6fd-36ce-4449-ac08-dd419f28bd8b`
- 核实方式：候选论文先用 WebSearch 检索，再用 arXiv 官方 API（export.arxiv.org/api）核对标题、作者、首次提交日期和版本，并下载 PDF 用 pdftotext 读正文、图表和实验数字。下面的数字都来自论文原文或摘要；原文里没有的数字不写。已有清单 `/workspace/loop_transformer_papers.md` 中的 LoopCache、Ouro 原文和 CDB 的相关段落也重新对照了本地 PDF 文本。

---

## 0. Round 3 结果与两个新瓶颈（来自任务描述）

- Host depth 1：长 prefill **100.4 tok/s**（基线 69.2，1.45×），GSM8K **87.4**（基线 67.2，1.30×），Japan **83.7**（基线 68.5，1.22×），短对话 **74.6**（基线 68.9）。
- **rewrite 倒退**：host depth 1 只有 **67.8 tok/s**，低于基线 69.9。接受率 0.60，25 步只产出 10 个已验证 token，即每步约 0.40 个 token。
- 设备侧全量 `mx.where` 无分支展开已证伪：host wait 从 92.7% 降到 0.02%，但单步从 **6.3 ms 涨到 12.8 ms**，端到端掉到 26–36 tok/s。说明此前 92.7% 的读出时间主要是懒执行下等待 GPU 算完那 6.3 ms，不是主机本身慢。**Round 4 主路径回到 host-driven depth 1，不再把状态机塞进 `mx.where`。**

算术账：

- 基线 1 个 token（batch=1，4 loops）= 14.5 ms，即 **3.625 ms / loop**。
- Host depth 1 一步（batch=4，1 loop）= **6.3 ms**，比 batch=1 的一个 loop 多约 **2.7 ms**。
- 用这组数粗算 rewrite：若一步仍是 6.3 ms、每步 0.40 个 token，则约 15.8 ms/token，约 63 tok/s，和实测 67.8 同一量级（步时在 rewrite 上未必正好是 6.3 ms，这里只用来判断量级）。
- 若一步能回到约 4 ms，同样每步 0.40 个 token，约 10 ms/token，约 100 tok/s。若门控在低置信时退回基线的单 token 路径，rewrite 的下限就是基线本身。两条路都能让 rewrite 不再低于基线，而且可以叠加。

两个瓶颈：

1. **host batch-4 单步为什么是 6.3 ms 而不是约 4 ms，怎样压低单步循环延迟。**
2. **低接受率场景（rewrite 0.60）怎样避免倒退，甚至反超基线。**

---

## 1. 论文清单

### 1.1 本轮新核实的核心论文（5 篇）

| # | 论文 | arXiv | 首次提交 | 对应瓶颈 | 优先级 |
|---|---|---|---|---|---|
| 1 | Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers（DAS / DAS-Wave） | [2609.34538](https://arxiv.org/abs/2609.34538) | 2026-09-28 | 1 + 2：浅层起草改为读取已验证前缀的全深度 K/V，提高接受率；前缀读取仍是一份平面 | **P0（接受率）**，先做小规模对照 |
| 2 | LoopMax: Aggressive Speculative Decoding for Looped Transformers | [2612.11533](https://arxiv.org/abs/2612.11533) | 2026-12-07 | 1 + 2：浅层起草读取 final-loop 前缀 KV；用浅层连续匹配决定是否继续扩展草稿 | P1（需训练起草器，借鉴机制） |
| 3 | Draft Model Knows When to Stop: Self-Verification Speculative Decoding for Long-Form Generation（SVIP） | [2411.18462](https://arxiv.org/abs/2411.18462) | 2024-11-27（v2 2025-08-24） | 2：用草稿分布熵判断是否继续起草 | **P0（门控）** |
| 4 | AdaEDL: Early Draft Stopping for Speculative Decoding of Large Language Models via an Entropy-based Lower Bound on Token Acceptance Probability | [2410.18351](https://arxiv.org/abs/2410.18351) | 2024-10-24 | 2：熵下界 + 按目标接受率动态调整停止阈值；并回顾 max-confidence 阈值 | **P0（门控）** |
| 5 | LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers | [2611.19649](https://arxiv.org/abs/2611.19649) | 2026-11-14（v2 2026-12-15） | 2：后缀检索与浅 loop 预测合成一棵草稿树，提高接受长度 | P2（会加大 batch，本轮不实现） |

### 1.2 已有清单中本轮重新对照的文献

| 论文 | arXiv | 本轮用途 |
|---|---|---|
| LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers | [2611.24301](https://arxiv.org/abs/2611.24301) | 每步只读一个 loop 的 KV；用新旧 logit 差做置信度门控。长上下文、近似起草，短对话不是它的主场景 |
| LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers | [2609.17184](https://arxiv.org/abs/2609.17184) | 自身的 gating 只控制 depth 2 回退分支；附录按分支数预录固定 shape 的图 |
| Scaling Latent Reasoning via Looped Language Models（Ouro） | [2510.25741](https://arxiv.org/abs/2510.25741) | decode 阶段 last-step KV reuse 的原文数字 |
| Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching | [2608.09444](https://arxiv.org/abs/2608.09444) | Ouro single-slot KV 共享的负面复现 |
| Enabling Dynamic Computation in Looped LMs（Ragged KV） | [2610.09013](https://arxiv.org/abs/2610.09013) | 早退 + KV 别名；同时指出 final-depth-only 共享并不普遍成立 |

补充（不计入 5 篇）：

- WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models，[2609.23033](https://arxiv.org/abs/2609.23033)，Hyeongju Ha、Jae-Joon Kim，2026-09-19（v2 2026-09-26）。与 LoopSpec 同类的免训练 wave 式自投机，是 LoopCache 比较的对象。
- LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding，[2404.16710](https://arxiv.org/abs/2404.16710)，Mostafa Elhoushi 等，2024-04-25。早层退出起草、剩余层验证。依赖训练时的 layer dropout 和 early exit loss，Ouro 没有按这套配方训练，不能直接当免训练的部分层起草。
- SpecBound: Adaptive Bounded Self-Speculation with Layer-wise Confidence Calibration，[2604.12247](https://arxiv.org/abs/2604.12247)，Zhuofan Wen、Yang Feng，2026-04-14。摘要：用逐层温度退火抑制浅层虚高置信，并按 token 难度限制投机长度，保持与原模型输出完全一致，最高 2.33×。面向普通模型的早退自投机，作为置信度校准的补充。
- Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models，[2612.41143](https://arxiv.org/abs/2612.41143)，2026-12-24。跨 loop 复用 KV 时，读策略和写出的 cache 相互耦合；提醒任何改 KV 读取平面的实验都要核对后续写出，而不能只看单步速度。

---

## 2. 逐篇核实

### 2.1 DAS / DAS-Wave（瓶颈 1 的 KV 平面读取 + 瓶颈 2 的接受率）

- **标题**：Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers
- **链接**：https://arxiv.org/abs/2609.34538
- **作者**：Guanghao Li, Zihan Su, Hao Yu, Jinyang Jiang, Tao Ren, Zehao Li, Feng Lu, Ming Tang, Chun Yuan（清华、南方科技大学、港大、北大等）
- **日期**：2026-09-28，v1
- **核心观察**：query 和 key 比 value 更早接近最终深度的表示。浅层起草如果只读同一浅层深度的前缀，草稿质量受限。
- **方法**：
  - **DAS（Depth-Asynchronous Self-Speculation）**：把草稿计算的深度，和它读取的已验证前缀表示的深度拆开。
  - **Mature-V**：免训练。浅层 query 的前缀 K 仍用浅层深度，前缀 V 改读全深度。
  - 前缀读取深度有四种组合：Aligned (r, r)、Mature-V / Deep V (r, R)、Deep K (R, r)、Deep K/V (R, R)。跨深度读取只针对已验证前缀，这些全深度表示在验证时已经写好，不需要额外 loop。
  - **DAS-Wave**：在 Deep K/V 之上再加 carried parallel refinement（并行细化多个候选位置）和独立的全深度验证。论文称 greedy 下目标输出保持，依据是标准投机解码论证。
- **原文数字**：
  - 模型是 Huginn-0125 和三个 Raven checkpoint，R = 32，**没有 Ouro**。batch size 1，单张 NVIDIA L20X。
  - DAS-Wave 相对同栈全深度自回归的平均吞吐加速 **4.00–6.96×**。
  - 顺序自投机中，把 aligned 换成 Deep K/V：Huginn/GSM8K 上接受长度 A 从 2.80 到 4.92，加速从 1.54× 到 2.26×。
  - Mature-Spec（顺序自投机 + Deep K/V）在十六个设置上都高于普通顺序自投机。
- **对 LoopEngine 的意义**：
  - 这是「浅层起草读哪一份前缀 KV」的直接证据。若当前 depth 1 起草读的是 loop 1 平面，而验证已经写好了 loop 4 平面，可以让起草的前缀 attention 改读 loop 4 的 K/V。读取量仍是一份平面，不增加每步 KV 平面数；若因此提高 rewrite 的接受率，每步产出的 token 变多，单步 6.3 ms 就被摊薄。
  - 验证路径不改，greedy 输出仍由全深度验证决定，所以这是无损模式下的草稿质量实验。
  - 限制：论文模型是 R=32，不是 Ouro R=4；DAS-Wave 的并行细化会加大每步宽度，和当前 batch-4 已经偏慢的问题相反。Round 4 只借 Deep K/V / Mature-V 这一个读取策略，不实现 DAS-Wave 整套并行解码。
  - 和 decode_last 的区别：DAS 改的是**起草时读前缀的深度**，不是把所有 loop 的 KV 合成一份。验证仍按各 loop 自己的平面进行。

### 2.2 LoopMax（final-loop 前缀 KV + 按浅层一致性决定是否扩展）

- **标题**：LoopMax: Aggressive Speculative Decoding for Looped Transformers
- **链接**：https://arxiv.org/abs/2612.11533
- **作者**：Haiquan Lu, Zigeng Chen, Xinchao Wang（National University of Singapore）
- **日期**：2026-12-07，v1
- **方法**：
  - 复用目标模型的预训练权重和 **final-loop 前缀 KV cache**，在浅层深度并行起草多个 token。
  - 起草器是冻结的共享骨干，只训练复制出来的 attention 投影，块内双向 attention。**需要训练，不是免训练。**
  - **跨深度投机验证**：浅层先检查草稿。greedy 下，若浅层预测连续匹配达到扩展阈值（默认 k = 8），就保留匹配前缀并继续起草下一块；否则停止扩展，整块交给全深度验证。论文写明全深度验证仍决定接受哪些 token，greedy 下与目标模型完全一致。
- **原文数字**：
  - Ouro-1.4B、greedy、七个基准平均：LoopMax **8.86×**，平均接受长度 τ **13.04**；LoopSpec 3.45×，τ 3.57；DFlash 4.53×，τ 5.05。
  - Ouro-1.4B GSM8K greedy：LoopMax 9.69×，τ 14.02。MT-Bench greedy：5.76×，τ 7.03。
  - 三个模型七个基准平均加速 9.9×，平均接受长度超过 16。
  - 前缀记忆深度（Ouro-2.6B）：用最终步 R4 的前缀 KV，比用第一步 R1，加速高 18.0–48.4%，平均接受长度高 15.9–40.2%。
  - 用浅层一致性决定是否扩展，加速从无条件扩展的 9.05× 提到 11.10×。
- **对 LoopEngine 的意义**：
  - 再次支持「浅层起草读 final-loop 前缀 KV」能提高接受长度，和 DAS 的 Deep K/V 同方向。但 LoopMax 的数字包含训练过的双向块起草器，不能把 8.86× 当成 LoopEngine 改一个读取平面就能得到的加速。
  - 可借鉴的门控思想：是否继续投机，看浅层计算是否支持当前草稿，而不是每步都无条件展开分支。LoopEngine 的 depth 1 每步只有一个草稿，对应做法是：草稿置信度低时不要再挂上下一个浅层分支。
  - 训练起草器不适合作为 Round 4 的主路径。

### 2.3 SVIP（熵门控，瓶颈 2）

- **标题**：Draft Model Knows When to Stop: Self-Verification Speculative Decoding for Long-Form Generation
- **链接**：https://arxiv.org/abs/2411.18462
- **作者**：Ziyin Zhang, Jiahao Xu, Tian Liang, Xingyu Chen, Zhiwei He, Rui Wang, Zhaopeng Tu（上海交大、腾讯）
- **日期**：2024-11-27，v2 2025-08-24
- **方法**：免训练的动态草稿长度。理论和实验上都把草稿与目标的差异近似为**草稿模型的预测熵**：熵高则接受率低。停止条件是草稿熵 Hq > h。它改变的是起草多长，不改变验证规则。
- **原文数字**：相对固定草稿长度，MT-Bench、8K 上下文最高 **17%** 加速；QwQ 长文本推理最高 **22%**。熵阈值 h 从 {0.2, 0.3, 0.4, 0.5} 中选。论文还写到：长文本 greedy 时草稿和目标都容易重复，熵很低，加速比会被夸大，所以他们的实验用 temperature 1。
- **对 LoopEngine 的意义**：
  - 对应「depth 1 草稿概率低时不要盲目再开分支」。LoopEngine 是 greedy，熵和 top-1 概率高度相关，但 SVIP 自己提醒 greedy 下熵可能偏低，所以阈值必须在 edge suite 上扫，不能照搬 0.2–0.5。
  - 熵要对整个词表做 softmax 和求和。若因此多一次主机读回，会把刚省下的同步又加回来。应和草稿 token 放在同一次 eval 里读回。

### 2.4 AdaEDL（熵下界 + 动态阈值，瓶颈 2）

- **标题**：AdaEDL: Early Draft Stopping for Speculative Decoding of Large Language Models via an Entropy-based Lower Bound on Token Acceptance Probability
- **链接**：https://arxiv.org/abs/2410.18351
- **作者**：Sudhanshu Agrawal, Wonseok Jeon, Mingu Lee（Qualcomm AI Research）
- **日期**：2024-10-24，v1
- **方法**：免训练、无额外参数。用当前草稿 logits 的熵近似「该草稿被接受的期望概率」的下界；下界低于阈值 λ 就停止继续起草。λ 可以按目标接受率动态更新。
- **原文对照**：文中回顾了更简单的 **maximum confidence** 规则：草稿 top-1 概率 max p < λ 时认为不够自信，停止起草。该方法用于 Draft & Verify 和 BiLD。AdaEDL 认为它没有利用整个分布，所以改用熵。
- **原文数字**：相对固定草稿长度的投机解码高 **10%–57%**；相对其他免训练的提前停止起草方法最高高 **10%**。在较高采样温度下更稳。例子：Pythia-1B 给 Pythia-6.9B 起草时，固定长度最高 32.2 TPS（相对自回归 8%）；AdaEDL 到 46.4 TPS（56%）。
- **对 LoopEngine 的意义**：
  - top-1 概率和 top-1 与 top-2 的 margin 比全词表熵更便宜，适合先做。AdaEDL 说明熵是更完整的信号，可以作为第二候选，而不是第一步就必须上熵。
  - 动态阈值的思想可以简化成：用最近若干步的实际接受结果，决定接下来是否关闭投机。这不需要额外前向。
  - 这些数字来自独立草稿模型，不是 looped transformer，也不是 Apple Silicon。只借判据，不借加速比。

### 2.5 LoopFill（提高接受长度的后续方向，本轮不实现）

- **标题**：LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers
- **链接**：https://arxiv.org/abs/2611.19649
- **作者**：Siqi Zhu, Suozhi Huang, Yi Zhao, Jiaxuan You
- **日期**：2026-11-14，v2 2026-12-15
- **方法**：免训练。把多 token 后缀检索和浅 loop 预测放进同一棵草稿树，后缀命中可以立刻延长浅层预测，多个未来 token 一起进入流水线。共享 block 在一个 batch 里计算不同 loop 深度的候选，全深度验证保持输出分布。
- **原文数字**：Ouro-1.4B、greedy、七个基准平均加速 **5.47×**，loop 归一化平均接受长度 γ = 6.67；temperature 1.0 时为 3.21×，γ = 3.91。同表中 LoopSpec 在 Ouro-1.4B greedy 平均为 3.07×。摘要中的 5.85×（Ouro-2.6B）和 5.13×（Huginn-3.5B）不是 Ouro-1.4B 的数字。
- **对 LoopEngine 的意义**：它提高的是接受长度，但靠更宽的草稿树，会增加同一步的 batch。Round 2 已经看到 depth 2 加宽后在这台机器上变慢，Round 3 又看到 batch-4 单步已经比一个 batch=1 loop 多 2.7 ms。所以 LoopFill 留到单步延迟降下来之后再评估，本轮不实现。

### 2.6 已有文献的本轮对照

**LoopCache（2611.24301）**

- 问题：WFD 和 LoopSpec 这类 wave 式自投机，同一步里不同 loop 的 token 最多要读 R 份 KV。
- cyclic loop KV cache scheduling：第 g 个全局 step 只读一个 loop 的 KV，把每步的全前缀 KV 读取从最多 R 份降到 1 份。
- Spec Branch 用当前 cycle 的 KV 起草，是近似；KV Branch 用各 loop 自己的 KV 重算，保证验证精确。
- confidence-guided draft updating：新旧 logit 差 Δzr = zr(s) − zr(x)，只有 Δzr ≥ τ 才更新草稿。
- 实验是 8 张 A100、上下文 4K–128K。平均相对 WFD 10.25×、相对 LoopSpec 14.56×（沿用第一轮已核对的数字）。
- 对 Round 4：如果 profile 证明 2.7 ms 来自一步内读了多份 loop 平面，cyclic 单平面才值得做。但它的起草是近似的，验证要靠 KV Branch 重算。短对话里 KV 远小于权重，单平面未必能省下 2.7 ms。不要在没 profile 之前把验证路径改成近似共享。

**LoopSpec（2609.17184）**

- 原文：decoding 是 memory-bandwidth bound，batching does not introduce noticeable overhead。这是在 NVIDIA RTX PRO 6000 Blackwell、BF16 上的判断。LoopEngine 在 Apple Silicon 4-bit、batch=4 上一步 6.3 ms，对一个 batch=1 loop 的 3.625 ms，说明这句话不能直接搬过来。
- gating 只用于第二 proposal：当更深状态对第一候选的置信下降时才开回退分支。greedy 下等价于更深深度的 argmax 不等于第一草稿。depth 2 已被实测证伪，Round 4 不重新打开 depth 2。这个 gate 不能直接解决 rewrite 上 depth 1 接受率 0.60 的问题，但「只在有把握时增加分支」的原则可以用于决定是否继续 depth 1 投机。
- 附录：分支数变化时 batch size 变化，而记录下来的图要求固定输入 shape，所以按支持的 batch size 分别准备图，每步选与当前分支数匹配的图。这支持按 active batch size 1/2/3/4 分桶编译纯前向步。

**Ouro 原文 decode_last（2510.25741，Table 14）**

- Prefill 必须保留四个 recurrent step 各自的 KV；prefill 复用 KV 会让 GSM8K 掉超过 10 分。
- Decode 阶段：Full GSM8K 78.92、MATH-500 82.40；Last-step only 78.85、80.40，内存降为 1/4；First-step only 18.73、8.43；Averaged 78.73、78.52。
- 这是 decode 阶段只保留最后一轮，并且原文语境是内存。它不减少每个 token 的 loop 计算次数。

**CDB（2608.09444）与 Ragged KV（2610.09013）的反例**

- CDB 附录 E.1：Ouro single-slot 共享下 GSM8K 从 78.09% 掉到 **0.23%**，并写明无法复现 Ouro 原文的近无损共享。作者猜测原文只在 decoding 共享、prompt 仍保留按深度分开的 cache。
- Ragged KV 论文：final-depth-only 的 decode 共享不省 FLOPs，而且并不普遍成立；他们确认部分设置下性能会掉到 0。
- 结论：decode_last 不能作为默认加速开关。若只把它用于起草读取、验证仍走完整分平面 KV，输出仍由验证决定；若验证或提交路径也改成共享，必须在 GSM8K 上报告准确率，并保持 prompt 的各 loop 平面。

**Ragged KV 早退数字（2610.09013，Ouro-1.4B Table 1）**

- 固定深度 4：GSM8K pass@1 76.6，MATH500 64.2，生成任务 macro pass@1 64.2。
- Dense-Ragged，阈值 0.5：平均深度 3.05，GSM8K 75.3，MATH500 62.4，macro 62.9。
- Dense-Ragged，阈值 0.3：平均深度 2.39，GSM8K 72.4，MATH500 59.8，macro 59.5。
- 摘要：最多减少 30% FLOPs 和 KV 内存，同时保持 full-depth 表现。表中阈值 0.5 接近 full depth，阈值 0.3 有可见下降。
- 早退改变的是计算深度，输出不必与 4 loop greedy 逐 token 相同。只能作为可选模式，不能混进严格无损主路径。

---

## 3. 面向 MLX 的 Round 4 方案（按预期 ROI）

主路径：**host-driven depth 1**。不要再实现设备侧全量 `mx.where` 状态机。

### 3.1 P0：先 profile，再压低 host batch-4 单步的 6.3 ms

目标：找出多出来的约 2.7 ms 在哪里，再决定改什么。不要先改算法。

1. 在同一台机器、同一权重、同一 prompt 上，分别测：
   - 基线编译 decode 的 1 个 loop（batch=1）；
   - host depth 1 的 1 个投机步（实际 active batch = 1/2/3/4 分开记）；
   - 把投机步拆成：Python 构图、量化 GEMM、各分支 SDPA、KV 写入、采样、主机读回。
2. 核对三件事：
   - 一步里实际读了几份 loop KV 平面，写入是否按预分配容量而不是有效长度；
   - 4-bit GEMM 从 batch=1 到 batch=4 的耗时是否接近不变；
   - 投机步的 loop body 是否走了未编译路径，或每次因 shape 变化重新编译。
3. 若 loop body 未编译或 shape 不稳定：用 `mx.compile` **只编译纯前向计算 + KV 更新**，按 active batch size 1/2/3/4 各编译一份。分支选择、接受判断、是否继续投机留在 Python 主机侧。不要把状态机放进 `mx.where`，也不要把多步展开进同一个 compile。
4. 若 profile 显示一步读了多份 KV 平面，再做单平面对照：
   - 优先试 DAS / LoopMax 的做法：只改**起草**对已验证前缀的读取，改为读 final-loop（loop 4）的 K/V；验证和提交仍用各 loop 自己的平面。
   - LoopCache 的 cyclic 单平面和 decode_last 若进入验证或提交路径，就不再保证逐 token 一致，只能作为单独的近似实验，并报告 GSM8K。
5. 回报每个 active batch 的单步毫秒数，以及优化前后的拆解。

预期：如果 2.7 ms 主要是未编译、重复分发或按容量写入，这一项对所有 prompt 都有效，包括 rewrite。

### 3.2 P0：置信度门控，保证 rewrite 不低于基线

1. 在 depth 1 草稿 logits 已经算出来之后，在设备侧计算 top-1 概率和 top-1/top-2 margin。和草稿 token 一起，用同一次主机读回取回。不要为门控单独 `mx.eval`。
2. 若置信度低于阈值：不启动下一个浅层草稿分支。当前 token 继续走完剩余 loop，回到接近基线的窄 batch 路径。已提交 token 仍由全深度 greedy 验证决定。
3. 阈值在 edge suite 上扫描。验收标准：rewrite 的 tok/s **不低于同一轮测得的基线**；长 prefill、GSM8K、Japan、短对话尽量保住 Round 3 的收益。若某个阈值救了 rewrite 却明显拉低其他 prompt，就改成按最近接受率切换：连续若干步接受率低时关闭投机，接受率恢复后再打开。
4. 熵门控（SVIP / AdaEDL）作为第二候选。只有 top-1 / margin 分不开「会接受」和「会拒绝」时再测，并且同样不得增加主机同步次数。
5. 不重新启用 depth 2。

### 3.3 P1：起草读取 final-loop 前缀 KV，用来提高接受率

- 在 3.1 的 profile 之后做。对照三种起草前缀读取：当前实现、Mature-V（前缀 K 保持起草深度，前缀 V 用 loop 4）、Deep K/V（前缀 K 和 V 都用 loop 4）。
- 记录 rewrite 和其他 prompt 的接受率、每步产出 token 数、tok/s，以及 greedy 是否仍与基线逐 token 一致。
- 这是无损模式内的草稿质量实验。不要同时改验证所用的 KV 平面。

### 3.4 P2：早退单独做可选开关

- 默认模式保持严格无损 greedy，4 个 loop，输出与基线逐 token 一致。
- 早退 + Ragged KV 作为可选开关，默认关闭。打开时报告平均退出深度、tok/s，以及 GSM8K 准确率，不把它的速度和无损模式混在一张「无损加速」结论里。
- 本轮如果 3.1 和 3.2 还没测完，不要先做早退。

### 3.5 风险

- DAS 和 LoopMax 的大幅加速来自 R=32 模型或训练过的块起草器，以及更大的草稿宽度。LoopEngine 当前是 Ouro-1.4B、depth 1、batch 约 4。只移植读取策略和门控原则。
- 全量 `mx.where` 已经把单步从 6.3 ms 拉到 12.8 ms。任何「为了少一次主机判断而把控制流搬回设备侧」的改动，都要先证明单步没有变慢。
- SVIP 提醒 greedy 下熵可能偏低。阈值以本机 edge suite 为准。
- decode_last / single-slot 的文献结论互相冲突。验证路径不要默认共享 KV。

---

## 4. 可直接发给 Cursor 的 Round 4 指令草稿

见下方代码块。本次只整理草稿，没有发送给 Cursor。

```
Round 4：回到 host-driven depth 1，压低 batch-4 单步延迟，并让低接受率场景不低于基线。

背景（Round 3）：
- host depth 1：长 prefill 100.4 tok/s（基线 69.2），GSM8K 87.4（基线 67.2），Japan 83.7（基线 68.5），短对话 74.6（基线 68.9）。
- rewrite：host depth 1 为 67.8 tok/s，低于基线 69.9。接受率 0.60，25 步只产出 10 个已验证 token。
- 设备侧全量 mx.where 已证伪：host wait 92.7% → 0.02%，但单步 6.3 ms → 12.8 ms，端到端 26–36 tok/s。不要再走这条路，也不要重新启用 depth 2。
- 基线 1 token（batch=1，4 loops）= 14.5 ms，即 3.625 ms/loop。host depth 1 一步（batch=4，1 loop）= 6.3 ms，多出约 2.7 ms。

一、先 profile，再压单步延迟
1. 分别测量：基线编译 decode 的 1 个 loop（batch=1）；host depth 1 在 active batch=1/2/3/4 时的单步耗时。
2. 把投机步拆成 Python 构图、4-bit GEMM、各分支 SDPA、KV 写入、采样、主机读回，指出多出的约 2.7 ms 在哪一项。同时记录一步实际读取和写入了几份 loop KV 平面，以及写入是否按预分配容量进行。
3. 用 mx.compile 只编译纯前向计算和 KV 更新，按 active batch size 1/2/3/4 分桶。分支选择、接受判断、是否继续投机留在 Python。不要把状态机放进 mx.where，不要把多步展开进同一个 compile。
4. 只有 profile 表明一步读了多份 KV 平面时，才做单平面对照。优先只改起草对已验证前缀的读取：对照当前实现、Mature-V（前缀 K 用起草深度，前缀 V 用 loop 4）、Deep K/V（前缀 K/V 都用 loop 4）。验证和提交仍使用各 loop 自己的 KV 平面。
5. decode_last、LoopCache cyclic 单平面如果进入验证或提交路径，必须单独标记为近似实验，并在 GSM8K 上报告准确率。prompt 的各 loop 平面保持不变。不要把它们设成默认路径。

二、置信度门控，rewrite 不得低于基线
1. 在 depth 1 草稿 logits 上，于设备侧计算 top-1 概率和 top1-top2 margin，与草稿 token 在同一次主机读回中取回。不要为门控增加一次 mx.eval。
2. 低于阈值时，不启动下一个浅层草稿分支，当前 token 继续走完剩余 loop，回到窄 batch / 基线路径。已提交 token 仍由全深度 greedy 验证决定。
3. 在 edge suite 上扫描阈值。硬性标准：rewrite tok/s 不低于同一轮基线；其余 prompt 尽量保留 Round 3 的 host depth 1 收益。若固定阈值做不到，改为按最近若干步的实际接受率开关投机。
4. 若 top-1 / margin 不能区分接受与拒绝，再试熵门控。熵同样不得增加主机同步次数。

三、早退
- 默认保持严格无损 greedy，输出与基线逐 token 一致。
- 早退 + Ragged KV 只做可选开关，默认关闭。若实现，单独报告平均深度、tok/s 和 GSM8K，不与无损模式的加速混报。
- 前两部分没有测完之前不要做早退。

四、回报
- profile 拆解：多出的约 2.7 ms 的来源，以及 active batch=1/2/3/4 的单步毫秒数。
- edge suite 逐 prompt 的 tok/s：基线、Round 3 host depth 1、Round 4 编译瘦身后的 depth 1、加上门控后的 depth 1。特别列出 rewrite。
- 门控阈值、各 prompt 接受率、每步产出 token 数。
- 若做了起草前缀读取对照，列出三种读取的接受率和 tok/s。
- greedy 逐 token 一致性检查和测试数量。
- 新的首要瓶颈及证据。两部分都做完并测完再回报。
```

参考论文：
- DAS / DAS-Wave，arXiv 2609.34538：浅层起草读取已验证前缀的全深度 K/V。
- LoopMax，arXiv 2612.11533：浅层起草读取 final-loop 前缀 KV；按浅层连续匹配决定是否扩展。起草器需要训练。
- SVIP，arXiv 2411.18462：草稿熵高则停止继续起草。
- AdaEDL，arXiv 2410.18351：熵下界停止起草；并回顾 top-1 置信度阈值。
- LoopSpec，arXiv 2609.17184：按分支数准备固定 shape 的图。
- LoopCache，arXiv 2611.24301：长上下文下每步只读一个 loop 的 KV；近似起草，精确验证另走 KV Branch。
