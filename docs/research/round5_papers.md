# LoopEngine Round 5 论文调研：batch 2→3 量化悬崖、4 平面 KV 写入 / SDPA、rewrite 检索起草与在线门控

- 整理时间：2026-12-27 22:50（UTC+8）
- 目标引擎：LoopEngine（Apple Silicon 统一内存 + MLX，Ouro-1.4B，batch=1，greedy）
- 对应 Cursor 云端任务：`bc-53abd6fd-36ce-4449-ac08-dd419f28bd8b`
- 核实方式：候选先用 WebSearch 检索，再用 arXiv 官方 API（export.arxiv.org/api）和 abs 页核对标题、作者、首次提交日期与版本，并下载 PDF 用 pdftotext 读正文和表格。下面的论文数字都来自原文或摘要。Prompt Lookup Decoding 没有 arXiv 论文，只核对了作者公开的 GitHub README。MLX 量化 GEMM 的 batch 斜率来自 ml-explore/mlx 的公开 issue #3852，不是论文。
- 本文件只做调研和指令草稿，没有向 Cursor 发送任何内容。

---

## 0. Round 4 实测与三个瓶颈（来自任务描述）

Round 4（按 active batch 分桶编译 + 固定 margin=0.02 门控）10 项全部超过基线，13/13 测试通过，greedy 逐 token 一致：

| prompt | Round 4 tok/s | 基线 tok/s |
|---|---:|---:|
| short chat 0 | 83.5 | 71.7 |
| Japan | 108.6 | 70.7 |
| rewrite | 89.2（复测 91.1–92.3） | 71.7 |
| short chat 3 | 96.5 | 71.1 |
| GSM8K 0 | 84.8 | 67.7–72.6 |
| GSM8K 1 | 79.8 | 67.7–72.6 |
| GSM8K 2 | 111.6 | 67.7–72.6 |
| GSM8K 3 | 86.2 | 67.7–72.6 |
| shared prefix mean | 124.1 | 62.6 |
| long prefill | 107.4 | 74.1 |

Mature-V / Deep K/V 免训练探针在 Ouro 上已证伪（27–53 tok/s），Round 5 不再改起草时读取的前缀 KV 深度。

单步延迟随 active batch：

| active batch | 单步 | 相对上一档 | 平面数 |
|---|---:|---:|---:|
| 1 | 4.08 ms | — | 24 |
| 2 | 4.69 ms | +0.61 ms | 48 |
| 3 | 6.23 ms | **+1.54 ms** | 72 |
| 4 | 6.55 ms | +0.32 ms | 96 |

batch 1→4 总差距 2.47 ms。任务描述给出的拆分：约 1.27 ms 来自量化 GEMM/MLP 随 batch 增长，约 0.8 ms 来自跨 4 个 loop 平面、按 allocated capacity 写入的 KV，约 0.4 ms 来自额外 SDPA（构图仅 0.2 ms）。KV 写入 + SDPA 合计约 1.2 ms，接近多出延迟的一半。

三个瓶颈：

1. **batch 2→3 的量化 GEMM/MLP 悬崖（+1.54 ms）**，而 batch 3→4 只再加 0.32 ms。
2. **跨 4 平面 KV 写入与 SDPA（合计约 1.2 ms）**。
3. **固定 margin=0.02 误杀 GSM8K 1**：该 prompt 从 106.7 掉到 79.8；rewrite 仍是 25 步产出 10 个 token。

---

## 1. 论文清单

### 1.1 本轮核实的核心论文（5 篇）

| # | 论文 | arXiv | 首次提交 | 对应瓶颈 | 优先级 |
|---|---|---|---|---|---|
| 1 | LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers | [2611.19649](https://arxiv.org/abs/2611.19649) | 2026-11-14（v2 2026-12-15） | 3：免训练后缀检索与浅 loop 草稿合成；Ouro-1.4B 有单请求 greedy 数字 | **P0（检索，但只取单链、限制宽度）** |
| 2 | SAM Decoding: Speculative Decoding via Suffix Automaton | [2411.10666](https://arxiv.org/abs/2411.10666) | 2024-11-16（v3 2024-12-16） | 3：最长后缀匹配，平均 O(1) 更新与检索；按匹配长度在检索草稿和辅助草稿之间切换 | **P0（检索实现）** |
| 3 | SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications | [2411.04975](https://arxiv.org/abs/2411.04975) | 2024-11-07（v3 2025-10-07） | 3：后缀树缓存 prompt 与历史输出；草稿长度随匹配长度自适应 `MAX_SPEC = α p` | **P0（自适应宽度）** |
| 4 | Turning Trash into Treasure: Accelerating Inference of Large Language Models with Token Recycling | [2408.08696](https://arxiv.org/abs/2408.08696) | 2024-08-16（v3 2025-05-25） | 3：用解码过程中的候选 token 建邻接矩阵再检索。默认是草稿树，会加宽 batch | P2（只借单链，不建树） |
| 5 | SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths | [2405.19715](https://arxiv.org/abs/2405.19715) | 2024-05-30（v3 2025-07-11） | 3：最优候选长度是阈值策略。原文的接受概率由训练出来的预测头给出 | P1（只借阈值形式，不训练预测头） |

### 1.2 不计入 5 篇的已核实来源

| 来源 | 链接 | 用途 |
|---|---|---|
| Prompt Lookup Decoding（Apoorv Saxena，2023-11，GitHub，不是 arXiv 论文） | [apoorvumang/prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding) | 在 prompt 里做 n-gram 字符串匹配来起草。README 写明面向 input-grounded 任务（摘要、文档问答、多轮对话、代码编辑），称这类任务有 2×–4× 加速，且不改变输出质量。这是作者自述，不是同行评审数字 |
| Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware | [2607.17283](https://arxiv.org/abs/2607.17283) | Param Chordiya，2026-07-19。消费级 Apple Silicon 上，量化 Metal 后端可能把「并行」验证按接近串行的方式执行。用来提醒：加宽验证 batch 在这台机器上不一定便宜 |
| CORE-DRAFT: Cost-Reward Modeling for Draft Length Routing in Batched Speculative Decoding | [2612.06332](https://arxiv.org/abs/2612.06332) | Zezhen Ding、Zean Han、Ruihan Lin、Jiheng Zhang，2026-11-05。把草稿长度看成验证延迟与期望产出 token 的成本–收益权衡。场景是 batch size 32 的多请求 serving，不能直接搬到单请求，但「用实测步时代价除期望产出」这个比较方式可用 |
| ml-explore/mlx issue #3852，2-bit quantized_matmul loses its size advantage over 4-bit at M >= 3 | [github.com/ml-explore/mlx/issues/3852](https://github.com/ml-explore/mlx/issues/3852) | 2026-07-16 提出。给出 Metal 上 quantized_matmul 随 M 增长的实测斜率，以及 dispatch 说明。见第 3 节 |

Round 4 已经用过、本轮不重复展开：SVIP（[2411.18462](https://arxiv.org/abs/2411.18462)）和 AdaEDL（[2410.18351](https://arxiv.org/abs/2410.18351)）的熵门控。固定 margin 已经误杀 GSM8K 1，所以 Round 5 的门控应改成看滚动接受率，而不是再换一个固定置信度阈值。

---

## 2. 逐篇核实

### 2.1 LoopFill（瓶颈 3：检索草稿 + 浅 loop）

- **标题**：LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers
- **链接**：https://arxiv.org/abs/2611.19649
- **作者**：Siqi Zhu, Suozhi Huang, Yi Zhao, Jiaxuan You（UIUC、Princeton）
- **日期**：2026-11-14 首次提交，v2 2026-12-15
- **方法**：免训练。维护当前请求的 prompt 与已生成 token 的局部后缀树，以及已完成请求输出的全局后缀树。每个后缀最长检查 64 个 token。对匹配到的后缀，按后续 token 的频率乘积给延续打分，取出一小棵子树并入草稿树。节点到达浅层起草深度 d < T 时，再用 LM head 提出 top-k 子节点。全深度验证决定接受哪些 token。摘要写明 full-depth verification 保持模型的自回归输出分布。
- **原文数字（Ouro-1.4B，单请求，Table 8，greedy / temperature 0）**：
  - 七个基准平均：LoopFill 加速 η **5.47×**，loop 归一化平均接受长度 γ **6.67**；LoopSpec 3.07×，γ 3.39；SuffixDecoding 单独使用 1.91×，γ 2.09。
  - GSM8K：LoopFill 4.54×，LoopSpec 2.94×，SuffixDecoding 1.55×。
  - SpecBench：LoopFill 4.31×，LoopSpec 2.84×，SuffixDecoding 1.59×。
  - 摘要中的 5.85×（Ouro-2.6B）和 5.13×（Huginn-3.5B）不是 Ouro-1.4B 的数字。
- **和宽度有关的原文限制**：
  - 默认每请求草稿节点预算 N = 16。这是树，不是单链。
  - 在 B = 16 并发下，N 从 16 增到 64 会使吞吐相对 N = 16 下降 37%（Ouro）和 43%（Huginn）。
  - 在 B = 1、单张 L20X 上，论文写单请求可以用空闲 GPU 容量并行处理更多草稿：Huginn 在 N = 32 或 64 时比 N = 16 大约多 19% tok/s。这是数据中心 GPU 上的结论。LoopEngine 在 Apple Silicon 量化路径上，active batch 从 2 到 3 就要多付 1.54 ms，不能把「B = 1 时更宽的树更划算」直接搬过来。
  - B = 16 时，摘要类和检索增强生成里，后缀草稿贡献了 50–61% 的输出 token；翻译只有 16–18%。说明检索收益高度依赖任务是否复用已有文本。
- **对 LoopEngine 的意义**：rewrite 仍是 25 步产 10 token，符合「输出大量复用 prompt 片段」的检索场景。应实现的是 **单链** 后缀延续：只取频率最高的一条延续，并且把本步新增的验证位置限制在 active batch ≤ 2，除非实测表明加宽后的每 token 时间更低。不要实现 N = 16 的草稿树。验证仍走全深度 greedy，所以检索只改变草稿，不改变被接受的 token。

### 2.2 SAM-Decoding（瓶颈 3：最长后缀匹配）

- **标题**：SAM Decoding: Speculative Decoding via Suffix Automaton
- **链接**：https://arxiv.org/abs/2411.10666
- **作者**：Yuxuan Hu, Ke Wang, Xiaokang Zhang, Fanjin Zhang, Cuiping Li, Hong Chen, Jing Zhang
- **日期**：2024-11-16 首次提交，v3 2024-12-16。ACL 2025。
- **方法**：用后缀自动机（suffix automaton）在公共语料和当前动态文本上找**精确的最长后缀匹配**。摘要：与 n-gram 匹配不同，SAM 找到精确最长后缀匹配；自动机更新和后缀检索的平均时间复杂度为每生成步 O(1)。可以和已有起草方法结合，按匹配长度自适应选择草稿来源。匹配越长，草稿越可能被接受。辅助方法设一个固定的虚拟匹配长度阈值 `l_threshold`：匹配长度超过阈值时用 SAM 草稿，否则用辅助草稿。
- **原文数字**（Spec-Bench，Vicuna 类设置，单张 RTX A6000，不是 Apple Silicon，也不是 Ouro）：
  - PLD：平均接受 token 1.75，59.02 tok/s，1.56×。
  - SAM-Decoding：2.30，69.37 tok/s，1.84×。
  - Token Recycling：2.83，69.65 tok/s，1.84×。
  - SAM-Decoding 与 Token Recycling 结合（表中 SAM-Decoding[T]）：3.03，85.73 tok/s，2.27×。
  - 摘要：在 Spec-Bench 上比其他检索式投机解码快 18% 以上。
- **对 LoopEngine 的意义**：CPU 侧检索本身很便宜，适合作为 rewrite 的草稿来源。实现上不必先上完整后缀自动机：prompt 加已生成 token 的最长后缀匹配，用倒排或简单后缀索引即可，先验证「检索命中时每步产出是否上升」。只有当朴素匹配的 CPU 时间在 profile 里可见时，再换成 SAM。匹配长度同时可以当作「这次检索草稿值不值得占用一个 batch 槽位」的信号。

### 2.3 SuffixDecoding（瓶颈 3：按匹配长度自适应草稿长度）

- **标题**：SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications
- **链接**：https://arxiv.org/abs/2411.04975
- **作者**：Gabriele Oliaro, Zhihao Jia, Daniel Campos, Aurick Qiao（CMU、Snowflake）
- **日期**：2024-11-07 首次提交，v3 2025-10-07
- **方法**：用后缀树缓存 prompt 和之前的输出。每步按模式匹配长度自适应限制草稿 token 数，并用树里的频率统计给延续打分。自适应规则是 `MAX_SPEC(p) = α p`，其中 p 是匹配长度，α 是用户设定的最大投机系数。原文写实践中 agent 任务上 α ∈ [1, 4] 效果较好。匹配短时少起草，匹配长时才多起草。
- **原文数字**：在 SWE-Bench 和 Text-to-SQL 等 agent 负载上最高 5.3×；比 EAGLE-2/3 快 2.8×，比 Token Recycling 快 1.9×。这些是重复性强的 agent 负载，不是 Ouro，也不是 Mac。
- **LoopFill 中的对照**：Ouro-1.4B greedy 下，单独的 SuffixDecoding 七基准平均只有 1.91×，低于 LoopSpec 的 3.07×。所以检索不应替换 LoopSpec，而应在检索命中时补充 LoopSpec 的浅层草稿。
- **对 LoopEngine 的意义**：把 α p 再截断到当前允许的最大新增槽位。结合第 3 节的步时曲线，默认截断后 active batch 不超过 2；只有滚动接受率高、且实测 batch 4 的每 token 成本更低时，才允许到 4。不要让一次长匹配直接把 batch 推到 3。

### 2.4 Token Recycling（瓶颈 3：补充，默认会加宽）

- **标题**：Turning Trash into Treasure: Accelerating Inference of Large Language Models with Token Recycling
- **链接**：https://arxiv.org/abs/2408.08696
- **作者**：Xianzhen Luo, Yixuan Wang, Qingfu Zhu, Zhiming Zhang, Xuanyu Zhang, Qing Yang, Dongliang Xu
- **日期**：2024-08-16 首次提交，v3 2025-05-25
- **方法**：免训练。观察到解码过程中产生的候选 token 之后可能再次出现，把候选 token 存在邻接矩阵里，用类似 BFS 的方式构造草稿树，再用 tree attention 验证，并用新的候选更新矩阵。额外存储小于 2 MB。
- **原文数字**：摘要称各类规模 LLM 上约 2× 加速，比已有免训练方法高 30%，比一个广泛使用的训练方法高 25%。正文：SpecBench 上 7B 超过 2×；代码域冗余更高，TR 约 2.3×。翻译上 PLD 几乎没有加速，TR 仍超过 1.75×。硬件不是 Apple Silicon。
- **对 LoopEngine 的意义**：它回收的是模型自己的候选，不依赖 prompt 复用，所以对 GSM8K 这类不一定复用 prompt 的任务也可能有草稿。但它默认建树，tree attention 会增加 active batch。Round 5 若试，只取邻接矩阵中概率最高的一条单链，并遵守 batch ≤ 2 的默认上限。优先级低于 prompt / 后缀检索，因为 rewrite 的问题更像 prompt 复用。

### 2.5 SpecDec++（瓶颈 3：自适应长度的阈值形式）

- **标题**：SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths
- **链接**：https://arxiv.org/abs/2405.19715
- **作者**：Kaixuan Huang, Xudong Guo, Mengdi Wang（Princeton、清华）
- **日期**：2024-05-30 首次提交，v3 2025-07-11
- **方法**：把候选长度 K 的选择写成马尔可夫决策过程。原文的理论结论：最优策略是阈值策略，即当「出现拒绝」的概率超过阈值时，停止继续投机并转入验证。SpecDec++ 给草稿模型加一个**训练得到的**接受概率预测头，用它估计至少一个候选被拒绝的概率。
- **原文数字**：Llama-2-chat 7B 与 70B 组合。Alpaca 上 2.04×（比基线投机解码高 7.2%）；GSM8K 2.26×（高 9.4%）；HumanEval 2.23×（高 11.1%）。
- **对 LoopEngine 的意义**：可借的是「停止条件应是阈值策略」，不是预测头。LoopEngine 不能为了门控去训练。阈值的输入改成已经在同一次主机读回里拿到的信息：最近若干步的实际接受结果，以及检索匹配长度。不要再用一个固定 margin 单独决定是否投机。GSM8K 1 在无门控时接受率 1.00、曾到 106.7 tok/s，固定 margin=0.02 把它打到 79.8，说明置信度阈值和「这一步是否会被接受」并不对齐。

---

## 3. 针对 batch 2（4.69 ms）与 batch 4（6.55 ms）的定量比较

定义一步的效率为：该步提交的 token 数 / 该步毫秒数。若两种宽度提交的 token 数不同，比较的是

`tok/s(W) = 1000 × (该宽度下每步提交 token 数) / c_W`

其中实测 `c_1 = 4.08`，`c_2 = 4.69`，`c_3 = 6.23`，`c_4 = 6.55`。

相对 batch 4 的步时比例：

| 宽度 W | c_W / c_4 | 含义 |
|---|---:|---|
| 1 | 4.08 / 6.55 = 0.623 | 若 batch 1 每步提交的 token 不少于 batch 4 的 62.3%，batch 1 更快 |
| 2 | 4.69 / 6.55 = 0.716 | 若 batch 2 每步提交的 token 不少于 batch 4 的 71.6%，batch 2 更快 |
| 3 | 6.23 / 6.55 = 0.951 | batch 3 必须保住 batch 4 每步提交量的 95.1% 才不亏。batch 3 几乎和 batch 4 一样贵，**不值得作为上限** |

因此宽度策略只应在 **1、2、4** 之间切换，跳过把上限设成 3。

增量：

- 1→2：+0.61 ms，多一个位置的边际成本低。
- 2→3：+1.54 ms，是悬崖。
- 3→4：+0.32 ms。既然已经付过悬崖，从 3 加到 4 很便宜。

注意 active batch 是一步里一起推进的位置数。LoopSpec depth 1 的流水线会让不同 loop 深度的位置同处一个 batch。把上限从 4 降到 2，可能减少同一步里在飞的深度，从而减少每步提交的 token。所以上面的比例是判定条件，不是结论。必须在每个 prompt 上记录「每步提交 token 数」，再代入公式。

rewrite 的已知事实：仍是 25 步产 10 token，即每步约 0.40 个提交 token。若这些步仍按 batch 4 的 6.55 ms 计，约 16.4 ms/token，约 61 tok/s，低于实测 rewrite 89–92 tok/s。所以 Round 4 的 rewrite 步时已经不是 6.55 ms，门控很可能已经让部分步落在更窄的 batch。这个反推只说明不能假设 rewrite 仍在付 6.55 ms，不能代替分桶计时。

GSM8K 1：无固定门控时 106.7，加上 margin=0.02 后 79.8。若它的接受率确实接近 1，正确动作是保持宽流水线，而不是因为 margin 小就收窄。

### 量化 GEMM 悬崖的外部对照

ml-explore/mlx issue #3852（M4 Pro，mlx 0.32.0，group size 128）中，4-bit quantized_matmul 相对该行自己的 M=1：

- 形状 5120→17408，M=1 为 0.198 ms；M=2 为 0.99×，M=3 为 1.13×，M=4 为 1.43×。
- lm_head 形状 5120→248320，M=1 为 2.725 ms；M=2 为 1.01×，M=3 为 1.14×，M=4 为 1.47×。

这组 4-bit 数字是平滑上升，**没有**在 M=3 出现跳变。同一 issue 里 2-bit 的边际行更贵：M=2 约 1.30×，M=3 约 1.82×。issue 作者对 dispatch 的说明：该代 GPU 上 affine 在 M ≥ 2 走 `qmv_wide`，直到 `get_qmv_batch_limit`（这些维度上约 10–12）再进入 `qmm`。作者还写自己用 `mx.fast.metal_kernel` 做 skinny-M kernel，没能在任何 M 上超过 `qmv_wide`。

因此：

- 不能把 LoopEngine 的 batch 2→3 悬崖直接解释成「MLX 4-bit 在 M=3 换 kernel」。外部 4-bit 微基准不支持这个说法。
- 需要在本机、用本模型的真实线性层形状、真实 bits 和 group_size，单独测 M=1/2/3/4 的 quantized_matmul。若微基准在 M=3 也不跳，悬崖更可能来自 batch 3 时的 KV 写入、SDPA、padding，或图里额外的分支，而不是 GEMM 本身。
- 不要为了速度改 group_size 或重新量化权重，除非先证明 greedy 输出逐 token 不变。重新量化会改数值。
- 自定义 Metal GEMM 放在微基准证明现有 kernel 在 M=3 异常之后，而且外部报告显示自写 skinny-M kernel 很难超过 `qmv_wide`。

---

## 4. 0.8 ms KV 写入 + 0.4 ms SDPA 的排查点

没有检索到一篇论文专门测量「MLX 上按 allocated capacity 写 4 个 loop 平面 KV」的开销。下面是工程排查，不把未核实的 kernel 论文写成依据。已有清单里的 LoopServe 二维 KV 分页、Round 2 的 scratch 槽位，解决的是分支隔离和回滚，不是这一轮的整段 capacity 写入。

1. **确认写入是否复制整段 capacity。** 对每个 loop 平面，比较「只更新本次 active 槽位」和当前写法的耗时。若当前实现是 `cache = mx.concatenate(...)`、对整段 buffer 做 `mx.where`，或 slice 赋值后没有复用原 buffer，就可能按 capacity 而不是按有效长度付写入成本。
2. **保持 buffer 唯一引用，让更新走原地 donation。** MLX 数组不可变；若更新前还有别的引用指向同一块 KV，slice 更新会复制。检查投机分支、返回值和 Python 侧是否额外持有旧 cache。
3. **4 个平面的更新能否合成更少的提交。** 若 4 个平面是 4 次独立的小写入，先看它们是否各自触发拷贝。不要为了合并而改变每个 loop 读取自己平面的语义。Ouro 不能把 4 个 loop 的 KV 合成一份：已有复现里 single-slot 共享会让 GSM8K 从 78.09% 掉到 0.23%。
4. **只写有效槽位。** 投机失败时，未接受位置不应把整段预分配区重写一遍。回滚应移动有效长度，而不是复制 capacity。
5. **SDPA 的长度和 mask。** 检查 `mx.fast.scaled_dot_product_attention` 是否对 allocated capacity 做 attention，而不是对当前有效长度。若 K/V 带着未使用的尾部，先切到有效长度再调用。检查 mask 是否每步新建、是否按 capacity 展开。分别记录 active batch 1/2/3/4 下 SDPA 的时间，看 0.4 ms 是否随 batch 跳变，还是随 capacity 线性增长。
6. **不要先写自定义 Metal kernel。** 先用上面的对照证明 0.8 ms 确实是整段拷贝。只有确认是多次小写入或无法避免的拷贝之后，再考虑融合 KV 写入的 Metal kernel。

---

## 5. Round 5 工程优先级

默认路径必须保持 100% 无损 greedy，输出与非投机基线逐 token 一致。检索草稿和门控只决定「提出什么、这一步用多宽」，接受与否仍由全深度 greedy 验证决定。

**P0-a. 先把悬崖测清楚，再改宽度。**
- 报告 active batch 1/2/3/4 的单步时间，并拆成量化 GEMM/MLP、4 平面 KV 写入、SDPA、构图。
- 对本模型真实线性层做 M=1/2/3/4 微基准。
- 在 edge suite 上分别强制 max active batch = 1、2、4（不要把 3 当候选上限），记录每步提交 token 数和 tok/s。用第 3 节的比例判断哪个宽度更快。

**P0-b. KV 写入与 SDPA。**
- 按第 4 节排查。目标是减少那约 0.8 ms 的按 capacity 写入，以及确认 0.4 ms SDPA 是否在读无效尾部。
- 正确性：改完后 greedy 逐 token 一致。

**P0-c. 检索起草，单链，默认不越过 batch 2，除非实测允许 batch 4。**
- 实现 prompt + 已生成输出上的最长后缀匹配（PLD 的 prompt n-gram 是特例；SAM / SuffixDecoding 是更长匹配）。
- 只取一条最高频延续，不建 LoopFill 的 N=16 树，不建 Token Recycling 的 BFS 树。
- 检索命中时，用这条延续补充或替换浅层草稿；未命中时保持 Round 4 的 LoopSpec depth 1。
- 重点看 rewrite、shared prefix、long prefill。GSM8K 上若检索很少命中，不应因此变慢：未命中路径的步时必须接近 Round 4。

**P0-d. 在线门控替换固定 margin=0.02。**
- 用最近若干步的实际接受结果决定下一步宽度：接受率高则允许 batch 4；接受率低则降到 batch 2 或 1。
- 检索匹配长度长时，允许提出检索延续，但仍受宽度上限约束。
- 门控信号必须和草稿 token 在同一次主机读回中取回，不新增 `mx.eval`。
- 硬性标准：GSM8K 1 回到接近 106.7，至少明显高于 79.8；rewrite 不低于 Round 4 的 89.2；其余 prompt 不低于 Round 4。

**P1.** 若单链检索有效但 rewrite 仍受宽度限制，再比较「检索单链 + batch 4」与「检索单链 + batch 2」。Token Recycling 单链只在 prompt 检索对 GSM8K 无效时再试。

**不做：** Mature-V / Deep K/V；depth 2；把状态机放进全量 `mx.where`；默认打开早退；训练 SpecDec++ 预测头或 LoopMax 起草器；为了速度重训或重定量化权重。

---

## 6. 可直接发给 Cursor 的 Round 5 指令草稿

以下是草稿，尚未发送。

```
Round 5：LoopEngine（Ouro-1.4B，MLX，batch=1，greedy）。默认路径必须与非投机基线逐 token 一致。不要重做 Mature-V / Deep K/V，不要回到 depth 2，不要把状态机放进全量 mx.where。

当前基线是 Round 4（分桶编译 + margin=0.02）：10 项都超过基线，13/13 通过。rewrite 89.2（复测 91.1–92.3），GSM8K 1 为 79.8，而 GSM8K 1 在固定门控之前是 106.7。rewrite 仍是 25 步产 10 token。

已测单步：active batch 1/2/3/4 = 4.08 / 4.69 / 6.23 / 6.55 ms。batch 2→3 增加 1.54 ms，batch 3→4 只增加 0.32 ms。拆分：约 1.27 ms 量化 GEMM/MLP，约 0.8 ms 为 4 个 loop 平面按 allocated capacity 写 KV，约 0.4 ms 额外 SDPA。

一、先测量，再改宽度
1. 复测 active batch 1/2/3/4 的单步时间，并拆成 GEMM/MLP、KV 写入、SDPA、构图。
2. 用本模型真实线性层形状、当前 bits 和 group_size，微基准 quantized_matmul 的 M=1/2/3/4。不要先改 group_size，不要重新量化权重。外部 MLX issue #3852 的 4-bit 曲线在 M=2/3/4 是平滑的，不能预设悬崖就是 kernel 切换。
3. 在 edge suite 上分别强制 max active batch = 1、2、4。不要把 3 当作上限：6.23/6.55 = 0.951，batch 3 几乎和 batch 4 一样贵。
4. 每个 prompt 记录每步提交 token 数。判定：若 batch 2 的每步提交量 ≥ batch 4 的 71.6%，则 batch 2 更快；若 batch 1 的每步提交量 ≥ batch 4 的 62.3%，则 batch 1 更快。用实测代入，不要假设。

二、KV 写入和 SDPA
1. 检查 4 个 loop 平面的 KV 更新是否复制整段 allocated capacity。对照「只写本次有效槽位」。
2. 检查更新前是否还有别的引用指向同一块 KV，导致 slice 更新发生拷贝。回滚只移动有效长度。
3. 不要把 4 个 loop 的 KV 合成一份。Ouro 的 single-slot 共享会破坏正确性。
4. 检查 mx.fast.scaled_dot_product_attention 是否在 allocated capacity 上计算，以及 mask 是否按 capacity 展开。若是，先切到有效长度。
5. 先证明拷贝来源，再考虑自定义 Metal kernel。

三、rewrite：免训练单链检索
1. 在 prompt 和已生成 token 上做最长后缀匹配。未命中则走 Round 4 的 LoopSpec depth 1。
2. 命中时只取一条最高频延续，不建草稿树。LoopFill 默认 N=16 是树，会加大 batch。
3. 检索延续默认不得把 active batch 推到 3。是否允许到 4，由第一部分的实测决定。
4. 重点报告 rewrite、shared prefix、long prefill。检索未命中的 prompt 不得明显慢于 Round 4。

四、用在线门控替换固定 margin=0.02
1. 用最近若干步的实际接受结果选择下一步宽度，在 1、2、4 之间切换。接受率高时保持宽流水线，避免再误杀 GSM8K 1。
2. 检索匹配长度只作为是否采用检索延续的信号，并受宽度上限约束。
3. 门控信号与草稿 token 同一次主机读回，不新增 mx.eval。
4. 硬性标准：GSM8K 1 明显高于 79.8，并尽量回到 106.7；rewrite 不低于 89.2；其余 prompt 不低于 Round 4；全部 greedy 逐 token 一致。

五、回报
- batch 1/2/3/4 单步拆分，以及真实形状 quantized_matmul 微基准。
- 强制 max batch = 1/2/4 时，每个 prompt 的 tok/s 和每步提交 token 数。
- KV 写入和 SDPA 修改前后的毫秒数。
- 检索命中率、rewrite 的步数和每步提交 token 数。
- 在线门控规则，以及 GSM8K 1、rewrite 的 tok/s。
- greedy 一致性检查和测试数量。
- 新的首要瓶颈及证据。

参考：
- LoopFill, arXiv 2611.19649：免训练后缀检索 + 浅 loop。Ouro-1.4B greedy 七基准平均 5.47×。默认是树，本轮只取单链。
- SAM-Decoding, arXiv 2411.10666：精确最长后缀匹配；按匹配长度选择草稿来源。
- SuffixDecoding, arXiv 2411.04975：MAX_SPEC = α p，按匹配长度限制草稿长度。单独使用时在 Ouro-1.4B 上低于 LoopSpec，只作补充。
- Token Recycling, arXiv 2408.08696：候选 token 邻接矩阵。默认草稿树，本轮不建树。
- SpecDec++, arXiv 2405.19715：最优候选长度是阈值策略。预测头需要训练，不实现预测头。
- Prompt Lookup Decoding, Saxena 2023, GitHub：prompt 内 n-gram 匹配，面向改写、摘要、代码编辑等复用输入的任务。
```
