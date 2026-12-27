# LoopEngine Round 2 论文调研：消除主机同步读出 + 零拷贝侧分支 KV

- 整理时间：2026-12-27 21:50（UTC+8）
- 目标引擎：LoopEngine（Apple Silicon 统一内存 + MLX，Ouro-1.4B，batch=1，greedy）
- 对应 Cursor 云端任务：`bc-53abd6fd-36ce-4449-ac08-dd419f28bd8b`
- 核实方式：候选论文先用 WebSearch 检索，再用 arXiv 官方 API（export.arxiv.org/api）核对标题、作者、首次提交日期和版本，并下载 PDF 用 pdftotext 读正文。下面的数字都来自论文原文或摘要；原文里没有的数字不写。MLX 行为以 MLX 官方文档（Compilation、`mx.compile`、`mx.async_eval`）为准。

---

## 0. Round 1 结果与两个新瓶颈（来自任务描述）

- Round 1 实现了 LoopSpec（depth 1 起草），edge suite 上：短对话 70.8 → 78.7 tok/s（1.11×），GSM8K 70.7 → 82.4 tok/s（1.17×），长 prefill 72.4 → 94.0 tok/s（1.30×）。
- **瓶颈 1（首要）：主机同步读出。** 每步起草和 greedy 校验都用 `mx.eval` 把 token 读回 Python。懒执行 profile 里约 92% 的时间在等这次读出（3.74–4.50 ms/步）。
- **瓶颈 2（卡住 depth 2）：侧分支 KV 整段拷贝。** depth 2 的第二次 proposal 在多个 prompt 上把接受率提到 1.00，但侧分支要复制整段预分配容量的 KV，decode 反而变慢：Japan 87.3 → 73.5 tok/s，rewrite 降到 46.1 tok/s。

两个瓶颈其实相关：分支拷贝的代价只有在同步开销被拿掉之后才会完全显出来；反过来，如果每步仍要回主机做判断，设备侧的分支状态也没法连续推进。所以建议顺序是**先做瓶颈 2 的零拷贝分支（它是 depth 2 的正确性与性能前提，也让状态变成固定 shape、便于编译），再做瓶颈 1 的设备侧多步循环**。

---

## 1. 论文清单（6 篇）

| # | 论文 | arXiv | 首次提交 | 方向 | 优先级 |
|---|---|---|---|---|---|
| 1 | GPU-Resident Speculative Decoding for In-Browser LLM Inference with WebGPU | [2610.39761](https://arxiv.org/abs/2610.39761) | 2026-10-29 | A：设备侧循环，去掉逐步读回；同时在设备侧压缩已接受路径的 KV | **P0（两个瓶颈都覆盖）** |
| 2 | Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel | [2612.30452](https://arxiv.org/abs/2612.30452) | 2026-12-18 | A：有限种结果预先铺好，设备侧决定接受与回退 | P1 |
| 3 | LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers | [2609.17184](https://arxiv.org/abs/2609.17184) | 2026-09-15 | B：分支只复制 KV 索引，不复制 KV 数据；按分支数预录固定 shape 的图 | **P0** |
| 4 | Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation（SubTernary） | [2610.28671](https://arxiv.org/abs/2610.28671) | 2026-10-17 | B：静态 scratchpad + O(1) 写指针回滚 | **P0** |
| 5 | SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification | [2305.09781](https://arxiv.org/abs/2305.09781) | 2023-05-16（ASPLOS'24） | B：topology-aware causal mask，共享前缀不复制 | P1 |
| 6 | SwiftSpec: Ultra-Low Latency LLM Decoding by Scaling Asynchronous Speculative Decoding | [2506.11309](https://arxiv.org/abs/2506.11309) | 2025-06-12 | A+B：异步投机流水线；验证后把已接受 token 的 KV 整理到前缀、丢弃无用分支 | P2 |

补充参考（不计入 6 篇）：
- Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads，[2401.10774](https://arxiv.org/abs/2401.10774)，Tianle Cai 等，2024-01-19。tree attention 的掩码定义：每个候选 token 只能看到自己的祖先；位置编码的位置索引按树结构调整。
- PolyGraph: Plan-Buffered CUDA Graphs for Adaptive Speculative Decoding，[2610.23861](https://arxiv.org/abs/2610.23861)，Junchao Yang，2026-08-14。只录一个最大 grid 的图，每次重放前把当前 shape 写进 GPU 内存（28 字节），kernel 跳过多余 tile。对应 MLX 里「固定容量缓冲 + 设备侧有效长度」的思路。注意它是 6 页的 trace-driven 原型。
- Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware，[2607.17283](https://arxiv.org/abs/2607.17283)，Param Chordiya，2026-07-19。在消费级 Apple Silicon 笔记本上测：最好配置 1.61×（K=6）；五种配置里三种变慢，原因之一是量化 Metal 后端在 batch size 8 以下把「并行」验证按串行执行。提醒：在 Apple Silicon 上多 token / 多分支验证不一定近似免费，depth 2 的收益要实测。

---

## 2. 逐篇核实

### 2.1 GPU-Resident Speculative Decoding for In-Browser LLM Inference with WebGPU（方向 A，兼 B）

- 链接：https://arxiv.org/abs/2610.39761
- 作者：Wei Song, Yuxin Cao, Ziqi Ding, Xiao Cheng
- 日期：2026-10-29（v1）
- 问题：浏览器里每次 dispatch 有固定开销，**逐步同步读回（synchronous readback）会让 CPU 和 GPU 互相等待**，常规投机解码因此不划算。
- 机制（§3.3）：
  - 每步处理固定 N 个树节点（节点 0 是上一步产出的 token，其余是草稿树）。
  - 原本由 CPU 保存的状态——**已提交 KV 长度、有效节点数、上下文长度、终止标志**——放在一个小的 GPU buffer 里，每个 kernel 运行时读取。
  - 一步 = 树的前向（每个节点通过 bit mask 只看已提交 cache 和自己的祖先）→ 接受 kernel（从根沿树走，跟随「token 等于父节点 greedy 预测」的子节点）→ **压缩 kernel（把已接受路径的 K/V 搬到正确位置）** → 起草器写下一棵树。
  - 因为没有任何一步需要 CPU 决策，主机把 W 步编进一次提交，并**保持两个窗口同时在飞**：CPU 先提交下一个窗口，再读上一个窗口的结果（32 字节控制状态 + 每步 12 字节统计），GPU 从不等 CPU。生成的 token 写入 ring buffer，主机异步取走。
- 关键数字：
  - 微基准：WebLLM 同步循环在 Qwen2.5-0.5B 上 19.1 ms/token，同样的 kernel 连续排队不等待时 11.0 ms/token，约 8 ms 的差距是整个主机往返。
  - 工作站上，仅去掉逐步读回就把 Qwen2.5-0.5B 的延迟从 4.59 ms 降到 2.13 ms；GPU 常驻循环本身贡献 1.50–2.23×（工作站）、1.18–1.41×（笔记本 GPU）。
  - 所有投机输出与同一运行时的普通 greedy 输出逐 token 一致。
- 对 LoopEngine 的启发：这是与瓶颈 1 最直接对应的设计。MLX 没有 WebGPU 的命令缓冲窗口，但等价物是：控制状态全部做成 mx.array，一步的 draft / verify / accept / KV 更新全部写成数组运算，主机只在每 K 步用 `mx.async_eval` 提交，并在提交下一组之后才读上一组的结果。它的「压缩 kernel」也说明接受后的 KV 整理可以在设备侧完成，只搬已接受的少数 token。
- 注意：论文的绝对收益来自浏览器的高 dispatch 和 IPC 开销，不能直接当成 MLX 上的预期加速比。

### 2.2 Spec-MK（方向 A）

- 链接：https://arxiv.org/abs/2612.30452
- 作者：Wenxin Dong, Hui Xu, Mingqing Hu, Xuewu Jiao, Lin Liu
- 日期：2026-12-18（v1）
- 问题：MegaKernel 的指令布局在 launch 前固定，但「草稿是否命中、是否需要回退起草、下一步从哪里开始」要到当前计算快结束才知道。**如果分支判断放在主机上，每步都要先把验证结果读回主机，再决定分支、构造并提交下一次 launch，GPU 在此期间空闲。**
- 机制：一步的可能结果是有限的（K=3 时 4 个停止位置 × 是否回退，最多 8 种）。预先铺好一条可跳过的回退链，并按停止位置提前准备下一步输入；kernel 内的 gate 读取判定结果，决定是否执行回退链。主机在一次 launch 结束后才读判定，再 launch 下一次。
- 关键数字：单张 B200，batch=1，短上下文，每条链 3 个草稿 token，单层 EAGLE3 草稿。相对 SGLang 1.24–1.33×，相对 vLLM 1.32–1.55×（五个 workload，原始与业务微调的 Qwen3-1.7B）。业务 workload 消融中，串行 MegaKernel 基线是 SGLang 的 1.02×，融合执行再快 1.24×。
- 对 LoopEngine 的启发：核心思想可移植——**把「接受 / 拒绝 / 回退」的有限分支全部预先算出来，再用设备侧条件选择**，而不是回到 Python 分支。在 MLX 里对应 `mx.where` 在几种预先算好的状态之间选择。MegaKernel、SM 切分这些 CUDA 细节不能移植，也不需要。

### 2.3 LoopSpec（方向 B，Round 1 已实现的论文，这里只用它的 KV 管理细节）

- 链接：https://arxiv.org/abs/2609.17184
- 作者：SangLyul Cho, Langqing Cui, Sehoon Kim, Dongsu Han, Insu Han
- 日期：2026-09-15（v1）
- 附录 B「KV Cache Management」原文要点：
  - 难点是不同循环深度需要不同 KV，而且**剪掉被拒绝的分支时，必须保留其他分支仍需要的前缀 KV**。
  - 做法：每个分支、每个循环深度分别维护 KV cache。**新建分支通过复制父分支的 KV 索引（KV indices）来复用父分支的缓存前缀，而不是复制 KV 状态本身**，新 KV 单独存放。验证后保留被选中的分支及其后代，只释放其余分支不再需要的 KV。
  - CUDA Graph：起草和剪枝会改变 batch size，而每个图要求固定输入 shape。因为最大分支数可预先确定，他们**为 P、B、C 各自支持的 batch size 分别准备图**，每步选与当前分支数匹配的图。图内还负责为新 KV 分配空间并更新 KV 索引，避免额外 launch。
- 对 LoopEngine 的启发：LoopSpec 原文本来就不复制 KV 数据。Round 1 的 depth 2 侧分支复制整段预分配容量 KV，偏离了原文做法。MLX 没有分页索引，但可以用「共享只读前缀 + 每分支固定小槽位 + 分支掩码」达到同样效果（见第 3 节）。固定分支数对应固定 shape 的编译图，也与 MLX `mx.compile` 按 shape 缓存编译结果的行为一致。

### 2.4 SubTernary：Unified Graph Execution and Transactional KV Isolation（方向 B）

- 链接：https://arxiv.org/abs/2610.28671
- 标题：Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation
- 作者：Zhangdie Yuan
- 日期：2026-10-17（v1）
- 机制：Transactional KV-Cache Isolation。**投机 token 写入静态 scratchpad，回滚只做零拷贝的写指针重置**，避免动态分配。接受 m < K 个 token 时，KV 指针提交到 t + m；下一轮草稿从 t + m + 1 开始写 scratchpad 槽位，t + m 之前的 KV 在验证时已经按正确位置做了 RoPE，仍然有效；t + m 之后的陈旧条目在下一轮草稿中直接覆盖，不需要重新编号或搬数据。掩码保证已验证位置看不到陈旧 scratchpad（式 6）。
- 关键数字（CPU，Llama-3.2 3B FP16 目标 / 1B 草稿）：
  - 相对 llama.cpp 投机解码 1.35×，相对自回归 3.99×。
  - 消融：llama.cpp 双上下文投机 6.468 tok/s（2.95×）；加 Unified Graph Caching 到 7.981（3.64×）；再加 Transactional KV Isolation 到 8.733（3.99×）；再加三值 kernel 到 9.285（4.24×）。
  - 上下文 L 从 128 到 8192，llama.cpp 投机回滚延迟从 12.59 ms 升到 24.69 ms；SubTernary 的 O(1) 写指针重置在 L=8192 时为 3.74 ms。
- 对 LoopEngine 的启发：侧分支的新 KV 写进固定小 scratchpad，拒绝时只重置设备侧长度/有效位，接受时把被接受的 1–2 个 token 的 KV 提交到主 cache 的下一个位置。注意这是 CPU 推理论文，数字不能外推到 MLX；可借鉴的是机制。

### 2.5 SpecInfer（方向 B）

- 链接：https://arxiv.org/abs/2305.09781
- 作者：Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, Zhihao Jia
- 日期：2023-05-16（v4 2024-04-01，ASPLOS'24）
- 机制：把多个草稿模型的预测组织成 token tree，用 LLM 并行验证树上所有候选序列。论文指出逐条序列算 tree attention 会带来 kernel launch 开销，而且并行执行需要额外显存分别保存各自的 KV cache（cache conflict）。**topology-aware causal mask** 让树上所有 token 在一次 attention 中计算，每个 token 只注意它所代表序列上的祖先。
- 关键数字：分布式推理 1.5–2.8×，offloading 推理 2.6–3.5×，保持生成质量。
- 对 LoopEngine 的启发：depth 2 的两个候选（第一次 proposal 与第二次 proposal）共享同一前缀，本质是一棵只有两个叶子的小树。把两个候选 token 作为 2 个 query 一次前向，掩码让每个候选看到「已提交前缀 + 自己」，就不必为侧分支复制前缀 KV。位置要用候选的真实位置（两者处于同一位置时 RoPE 位置相同），不能沿用单一的 cache offset 递增。

### 2.6 SwiftSpec（方向 A + B）

- 链接：https://arxiv.org/abs/2506.11309
- 作者：Ziyi Zhang, Ziheng Jiang, Chengquan Jiang, Menghan Yu, Size Zheng, Haibin Lin, Henry Hoffmann, Xin Liu
- 日期：2025-06-12（v1）
- 机制：把投机解码流水线改成异步、分离式，让草稿开销离开关键路径；配套 parallel tree generation、tree-aware KV cache management 和低延迟融合 kernel。KV 管理（Figure 5 及正文）：每次验证后，已验证 token 的 KV 位于前缀部分，草稿树 token 的 KV 紧随其后；随后把仍可能有用的剩余子树整理到接下来的可用位置，丢弃不再有用的 KV。
- 关键数字：5 个模型家族、6 个数据集上，平均比当时最好的投机解码系统快 1.75×；在 8 张 Hopper GPU 上 Llama3-70B 达到 348 tok/s。
- 对 LoopEngine 的启发：「前缀在前、分支在后、验证后只整理存活部分」的布局，与 scratchpad 方案一致。异步分离依赖多 GPU，单机 MLX 上只能借鉴「提交与读出分离」。

---

## 3. 面向 MLX 的两步改造方案

MLX 约束（官方文档）：
- `mx.compile` 在输入 shape、维数、dtype 或输入个数变化时会重新编译；`shapeless=True` 可避免 shape 变化触发重编译，但依赖静态 shape 的计算（如写死的 reshape）会出错。因此 KV 缓冲应按固定容量分桶，已提交长度用数组传入，而不是改变缓冲 shape。
- 编译函数内部不能求值或打印数组（trace 时是 placeholder），也不能有依赖数组值的 Python 分支。所有「接受 / 拒绝 / 是否结束」必须写成 `mx.where` 等数组运算。
- `mx.async_eval` 异步提交计算，不等待结果；它是 experimental API。只有把结果转成 Python 数值（`.item()`、`tolist()`、打印）才会同步等待。

### 3.1 第一步：消除 depth 2 侧分支的整段 KV 拷贝

目标：多个候选分支共享已提交前缀 KV，只在极小的分支槽位上写新 KV；拒绝 O(1) 丢弃，接受时只写被接受的 1–2 个 token。

1. **布局**：每个 loop 平面的主 KV 仍是固定容量缓冲 `K_main, V_main`，形状如 `[1, H_kv, C, D]`，C 为容量桶（现有实现按 256 增长）。另加固定小的分支 scratch：`K_scr, V_scr`，形状 `[1, H_kv, S, D]`，S 取 4 或 8，足以放下 depth 1 与 depth 2 两个候选及其后续 1 个 token。设备侧保存 `length`（已提交长度）、每个 scratch 槽的有效位和所属分支。
2. **分支写入**：第二次 proposal 产生侧分支时，不复制主 KV。侧分支 token 的 K/V 用 slice update 写到 scratch 的固定槽位（例如槽 2、3），第一次 proposal 的分支写槽 0、1。写入位置由设备侧整数数组给出。
3. **注意力**：验证时 query 是固定数量的候选（depth 2 时 2 个，必要时加上各自的后续 token）。两种实现，先做简单的：
   - **拼接法**：`K_all = mx.concatenate([K_main, K_scr], axis=2)`。拼接会生成一份新数组，但它的长度是 C + S，只发生在验证这一次前向里；要确认它比「复制整段容量给每个分支」便宜，并用 profile 验证。配合固定形状的加性掩码：主 cache 中位置 ≥ `length` 的槽位屏蔽，scratch 中只允许同一分支的槽位。
   - **两段式法（零额外拷贝）**：分别对主 cache 和 scratch 计算 attention，同时返回 log-sum-exp，再按 online softmax 合并：`o = (e^{l1} o1 + e^{l2} o2) / (e^{l1} + e^{l2})`。MLX 没有公开的 split-KV 接口时需要自己写这几步数组运算，或者写 Metal kernel。只有拼接法在 profile 中仍占明显比例时再做。
4. **位置编码**：两个候选若处于同一序列位置，RoPE 位置都等于 `length`（或该候选的真实位置），由设备侧 `length` 推出，不能依赖 Python 整数 offset。
5. **提交与回滚**：
   - 接受第一次 proposal：把它（以及验证产生的下一个 token）的 KV 从 scratch 槽 gather 出来，写到主 cache 的 `length`、`length+1` 处；`length` 加上接受数。
   - 接受第二次 proposal：同样只搬侧分支那 1–2 个 token。
   - 都拒绝：主 cache 不动，`length` 不变；scratch 的有效位清零，下一轮直接覆盖（SubTernary 的做法）。
   - 搬运量是「每个 loop 平面 × 1–2 个 token × K 和 V」，与上下文长度和容量无关。
6. **正确性检查**：depth 2 零拷贝路径与当前 depth 2 拷贝路径、以及非投机 greedy 基线，在 edge suite 全部 prompt 上逐 token 一致；记录每个 prompt 的接受率和 tok/s，确认 Japan、rewrite 不再因分支而变慢。

### 3.2 第二步：把 draft / verify / rollback 的标量控制流留在设备侧

目标：把每步 `mx.eval` 读回降为每 K 步一次，并且读出不阻塞下一步提交。

1. **状态全部数组化**：`token`、`length`、各 loop 平面 KV、scratch、分支有效位、proposal 记录（草稿 token 及其分布，如果用到）、`finished` 标志、输出 ring buffer 及其写指针，全部是 mx.array。
2. **一步函数 `spec_step(state) -> state`**：内部完成浅 loop 起草、（可选）depth 2 第二次 proposal 及 gating、深 loop 验证、greedy 比较、接受长度计算、KV 提交或丢弃、输出写入 ring buffer、更新 `length`。所有分支用 `mx.where` 选择预先算出的结果（Spec-MK 的「有限结果预先铺好」）。生成结束后，`finished` 为真时该步不再改变状态、不再写输出，这样固定步数循环不会污染结果。
3. **固定 K 步展开**：`chunk` 在 Python 里循环调用 K 次 `spec_step`（K 为常数，例如 4 或 8），整体 `mx.compile`。因为 K 固定、缓冲 shape 固定，编译结果可复用。容量桶变化时才换编译版本。
4. **双缓冲提交**：
   ```
   mx.async_eval(state_next, ring_next)
   # 构建再下一组的图（只依赖数组，不读数值）
   tokens = ring_prev          # 这时才把上一组结果取回 Python
   ```
   主机在读取上一组之前先提交下一组，GPU 不因读出而空等（对应 GPU-resident 论文的两个窗口在飞）。
5. **停止条件**：EOS 和最大长度写进 `finished`。主机每 K 步检查一次已取回的 ring buffer，可能多算不到 K 步，截断即可。
6. **测量**：分别报告 K=1、2、4、8 的 tok/s，以及 profile 中等待读出的时间占比；确认输出与 Round 1 逐 token 一致。若 K 增大后收益饱和，说明瓶颈已转移到计算本身，再看多 token 验证在 MLX 上是否近似串行（参考 Lossless but Not Free 的观察）。

### 3.3 风险

- 编译图里若仍有任何 Python 侧依赖数组值的判断（例如根据长度决定是否扩容），会重新引入同步或报错。扩容应放在 chunk 边界，由主机根据已取回的 `length` 决定。
- 拼接法可能引入一次 C + S 长度的拷贝；统一内存下这仍是内存带宽，需实测。
- depth 2 的第二次 proposal 本身有计算成本；接受率 1.00 只说明候选更容易被接受，不代表端到端更快。零拷贝后要重新测端到端 tok/s。
- 上述论文的加速比都来自不同硬件（WebGPU 浏览器、B200、CPU、H100/Hopper），只用来说明机制有效，不能当作 LoopEngine 的预期收益。

---

## 4. 可直接发给 Cursor 的 Round 2 指令草稿

见本次回报正文；同一份草稿附在下方。

```
Round 2 目标：在 Round 1 LoopSpec（depth 1）的基础上，先解决 depth 2 侧分支 KV 整段拷贝，再把每步 mx.eval 主机同步降到每 K 步一次。保持 Ouro-1.4B、batch=1、greedy，输出必须与非投机 greedy 基线逐 token 一致。

一、零拷贝分支 KV（先做）
1. 每个 loop 平面保留固定容量主 KV，另加固定小 scratch KV（S=4 或 8 个槽）。depth 2 第二次 proposal 的侧分支不得复制主 KV，只把新 token 的 K/V 写进 scratch 的固定槽位。
2. 验证时让候选共享主前缀：先实现 concatenate(主 KV, scratch) + 分支掩码（屏蔽主 cache 中 >= length 的位置，以及不属于本分支的 scratch 槽）。如果 profile 显示拼接仍贵，再做两段式 attention（分别算主 cache 与 scratch，用 log-sum-exp 合并）。
3. 候选的 RoPE 位置由设备侧 length 推出；同一位置的两个候选使用相同位置。
4. 接受时只把被接受的 1–2 个 token 的 KV 从 scratch 写入主 cache 的 length 处；拒绝时只清 scratch 有效位，下一轮覆盖。
5. 参考：LoopSpec 附录 B（新分支复制 KV 索引而不是 KV 状态）、SubTernary arXiv 2610.28671（静态 scratchpad + O(1) 指针回滚）、SpecInfer arXiv 2305.09781（topology-aware causal mask）。

二、设备侧多步循环（后做）
1. 把 token、length、KV、scratch、分支状态、finished、输出 ring buffer 全部做成 mx.array。
2. 写一个 spec_step(state) -> state，内部完成起草、depth 2 proposal 与 gating、验证、greedy 比较、KV 提交或丢弃、写 ring buffer；所有分支用 mx.where，不用 Python if 读取数组值。finished 后的步不改变状态。
3. 固定 K 步在函数内展开并 mx.compile；KV 容量按桶固定，扩容只在 chunk 边界由主机决定。
4. 每 K 步 mx.async_eval 一次；先提交下一组，再读取上一组的 ring buffer（双缓冲）。
5. 参考：GPU-Resident Speculative Decoding arXiv 2610.39761（控制状态放设备侧、接受与 KV 压缩在设备侧、两个提交窗口在飞）、Spec-MK arXiv 2612.30452（有限结果预先铺好，设备侧选择）。

三、回报
- edge suite 上：基线、Round 1 depth 1、Round 2 depth 1、Round 2 depth 2 的 tok/s，逐 prompt 列出，特别是 Japan 和 rewrite。
- K=1/2/4/8 的 tok/s，以及 profile 中等待主机读出的时间占比。
- 逐 token 一致性检查结果、测试数量。
- 新的首要瓶颈及证据。不要停在只完成其中一部分；两部分都做完并测完再回报。
```
