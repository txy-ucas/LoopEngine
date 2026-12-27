# Loop Transformer 推理引擎优化：论文调研（给 LoopEngine / Cursor 云端任务用）

- 整理时间：2026-12-27 21:30（UTC+8）
- 目标引擎：LoopEngine（Apple Silicon 统一内存 + MLX，支持 Ouro 与 Huginn），对应 Cursor 云端任务 `bc-53abd6fd-36ce-4449-ac08-dd419f28bd8b`
- 核实方式：每篇都通过 arXiv 官方 API（export.arxiv.org/api）核对了标题、作者、首次提交日期和版本，并下载 PDF 用 pdftotext 读了正文、图表和实验数字。下面的数字都来自论文原文；没有在原文里找到的数字不写。
- 说明：Canvas「LoopEngine optimization study」只写了四个方向名（Continuous Depth Batching、Ragged KV、LoopServe、pipelined self-speculation for looped transformers），没有给链接。下面第 1–4 篇就是这四个方向对应的原始论文。

---

## 0. LoopEngine 当前状态（来自云端任务记录）

**已经做到的：**

- 基线分支 `cursor/loop-mac-engine-bd8b`：MLX 引擎，支持 Ouro / Huginn 权重加载；KV 策略有 full、decode_last、ring、residual8（q8 基底加 int8 残差）；实现了 radix tree 前缀复用，共享前缀的后续请求首 token 时间从约 0.086 s 降到 0.044 s（只省 prefill，不提高 decode）。
- 端侧基线 `data/edge_suite.json`（batch=1，greedy）：追平前 LoopEngine 短对话约 21 tok/s，长 prefill 后约 7 tok/s；mlx-lm 0.32.2 约 70 tok/s；llama.cpp（ouro-arch 分支，Metal）约 3 tok/s。
- 最新分支 `cursor/catch-up-mlx-decode-bd8b`：Ouro-1.4B 单 token decode 改成每个 loop 平面一个 4D KV cache（按 256 token 增长），编译 decode step（cache 缓冲作为显式输入输出），decode 循环用 `mx.async_eval` 在设备侧采样。edge suite 上短对话 **70.3 tok/s**（mlx-lm 71.2），长 prefill 后 **73.0 tok/s**（mlx-lm 69.5）。9 个测试通过，编译路径与 eager logits 一致。
- Huginn 路径仍是 eager，没有编译。
- 旁路分支上的 IO 研究（未并入主引擎）：这台虚拟 M5 Pro 上清缓存后 MTLIO 比后台 `pread` 慢；冷 KV 页建议 64 KiB `pread`；能常驻就常驻，权重放得下时不要做 layer streaming。

**已经追平 mlx-lm 之后，最缺的是 loop 模型自己的优化（目前都还没做）：**

1. 单请求 batch=1 下摊薄「每个 token 把约 807 MB 4-bit 权重读 4 遍」的成本：浅 loop 起草、深 loop 一次验证多个 token（自投机）。
2. 长上下文下的二维 KV 读取成本：Ouro bf16 全量 KV 约 768 KiB/token（CDB 论文 Table 4 同样给出 Ouro r=4 为 768 KiB/token）。现有 `kv_int8` 先反量化回浮点再做 attention，省存储但不省读取带宽。
3. 早退：退出判断里的 `mx.eval` 会切开 loop；早退省下的 loop 还没有和 KV 策略（ragged alias）配合。
4. 多请求时按 loop step 组 batch（depth batching），目前仍是单请求。
5. Huginn 的编译 decode 路径。

---

## 1. 论文清单（7 篇）

| # | 论文 | arXiv | 首次提交 | 方向 | 对 LoopEngine 的优先级 |
|---|---|---|---|---|---|
| 1 | Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching | [2608.09444](https://arxiv.org/abs/2608.09444) | 2026-08-10（v2 2026-09-25） | 早退 + loop step 级 batching | P2（多请求时） |
| 2 | Enabling Dynamic Computation in Looped LMs（Ragged KV） | [2610.09013](https://arxiv.org/abs/2610.09013) | 2026-10-06 | 早退所需的 KV 别名 | P2 |
| 3 | LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity | [2612.20507](https://arxiv.org/abs/2612.20507) | 2026-12-13 | loop step 级 serving 系统、二维 KV 分页 | P3（设计参考） |
| 4 | LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers | [2609.17184](https://arxiv.org/abs/2609.17184) | 2026-09-15 | 流水线自投机 | **P0** |
| 5 | LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers | [2611.24301](https://arxiv.org/abs/2611.24301) | 2026-11-18 | 长上下文自投机的 KV 流量 | P1（长上下文） |
| 6 | ResidualQuant: KV Cache Quantization for Looped Transformers with 2-Bit Residuals | [2610.10381](https://arxiv.org/abs/2610.10381) | 2026-10-07（v2 2026-10-29） | 跨 loop 残差 KV 量化 | P1（长上下文） |
| 7 | Enabling DRAM- and Energy-Efficient Pipelined Self-Speculative Decoding of Looped Transformers on an Edge GPU | [2612.34918](https://arxiv.org/abs/2612.34918) | 2026-12-21 | 端侧单用户、共享 KV + 自投机 | P2（需微调，先读结论） |

---

### 1. Continuous Depth Batching（CDB）

- **标题**：Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching
- **链接**：https://arxiv.org/abs/2608.09444
- **作者**：Kristian Schwethelm, Daniel Rueckert, Georgios Kaissis
- **日期**：2026-08-10 首次提交，v2 2026-09-25
- **核心问题**：不同 token 需要的 loop 数不同，无法放进 vLLM 这类要求统一前向的 batch。
- **机制**：
  - 在 loop step 之间重新组 batch（continuous depth batching）。
  - 把 loop 部分和非 loop 边界阶段（embedding、LM head、Huginn 的 prelude/coda）放进不同的优先队列调度。
  - 两种模式：**refill** 在 token 退出后立刻用新 token 补位；**no-refill** 等整批都退出后再跑 coda。refill 引入最小 coda batch 大小 K，攒够 K 个退出才跑 coda。
  - 提前预测哪些 token 会退出，异步准备下一批，把 GPU 空闲降到接近零。
  - 深度感知 KV：depth-indexed cache 每个 loop 一份；**last-exited cache** 在退出时把最终 KV 复制到被跳过的更深槽位；**shared cache** 每个物理层只留一个槽位。
- **关键数字**（单张 80 GB H100）：
  - Ouro 1.4B：refill 吞吐为 full-depth continuous batching（CB）的 1.32–1.53×，达到估计上限的 96–99%。
  - Huginn 3.5B：no-refill 最好，为 CB 的 1.30–1.37×，达到上限的 83–96%。
  - 没有早退时，CDB 仍保留 CB 吞吐的 95–99%，调度开销很小。
  - prefill 占 GPU 时间的 3.7–36%，所以只按 decode FLOPs 估计会高估端到端加速。
  - KV 共享（GSM8K，固定深度，Table 4）：Ouro full 78.09%，first-then-shared 72.40%，single-slot 0.23%（崩溃）；Huginn full 30.93%，single-slot 32.52%，first-then-shared 32.83%。single-slot 让 Ouro cache 缩小 4×，Huginn 缩小 8.5×。
- **对 LoopEngine 的启发**：
  - Ouro 边界很轻，适合 refill；Huginn 的 coda 贵，适合攒批或 no-refill。这和 Canvas 里的判断一致，论文给了实测支持。
  - batch=1 时 refill 没有意义，但「退出判断留在设备侧、不在 loop 之间同步」这条对单请求同样适用。
  - KV 共享对 Ouro 和 Huginn 的影响相反，不能共用一套默认 cache 策略。

### 2. Ragged KV

- **标题**：Enabling Dynamic Computation in Looped LMs
- **链接**：https://arxiv.org/abs/2610.09013
- **作者**：Aayush Mishra, Arnau Padrés Masdemont, Victor Conchello Vendrell, Jordi Ros Giralt, Arash Behboodi, Fabio Valerio Massoli
- **日期**：2026-10-06
- **核心问题**：Ouro 虽然训练了早退，但每个 loop 深度都要有自己的 KV。token 提前退出后，后面的 token 在更深 loop 上找不到它的 KV，所以实际仍要跑满全部 loop，早退省不下计算。
- **机制**：Ragged KV，即「best-available cache」。token 在深度 e 退出后，把它深度 e 的 KV 当作最终值；之后的 token 在深度 d 读取历史 token i 的 KV 时，取深度 b_i = min(d, e_i) 的那一份（论文式 7）。物理上用类似 vLLM 的页表做逻辑到物理的别名，不复制数据。两种模式：**Dense-Ragged**（prefill 跑满深度，只在 decode 用 ragged）和 **ETE-Ragged**（prefill 也用 ragged）。另外提出 ragged-aware 训练和早退先验的修正。
- **关键数字**：
  - 最多减少 30% 的 FLOPs 和 KV 内存，同时保持 full-depth 性能；在 Ouro 上不需要再训练。
  - Ouro-1.4B（Table 1，生成任务 pass@1 宏平均）：fixed depth 2 为 35.8，depth 4 为 64.2；Dense-Ragged 阈值 0.3 时平均 decode 深度 2.39，pass@1 59.5；阈值 0.5 时平均深度 3.05，pass@1 62.9。
  - GSM8K pass@1：fixed depth 4 为 76.6，Dense-Ragged 0.5 为 75.3（平均深度 3.05）。
- **对 LoopEngine 的启发**：
  - 如果要做早退，KV 必须支持「更深逻辑槽位别名到退出步」，否则早退不省计算。MLX 里可以用每个 (位置) 记录退出深度，再在 attention 前按 min(d, e_i) 选平面；单请求下也可以直接让更深 loop 读退出步的平面。
  - 论文的内存节省依赖分页别名。LoopEngine 现在是每平面独立的 4D 连续 cache，别名可以先做成「读取时选平面」，不必先上分页。
  - 先用 Dense-Ragged（prefill 保留全部平面），因为 Ouro 原文说 prefill 阶段共享 KV 会掉 10 个点以上（见第 8 节）。

### 3. LoopServe

- **标题**：LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity
- **链接**：https://arxiv.org/abs/2612.20507
- **作者**：Sukmin Cho, Jihoon Kim, Seungjae Moon, Sangjin Choi, Youngjin Kwon
- **日期**：2026-12-13
- **核心问题**：现有 serving 系统只在 token 边界调度。朴素的精确 step batching 会因为控制、执行、内存三类 bubble 耦合而损失 36–76% 的 GPU 时间。
- **机制**：
  - 在不变的 Token Layer 下面加一个 token 内部的 **Step Layer**；模型通过声明式的 loop specification 绑定策略（注意：LoopServe 里这个 API 也叫 “LoopSpec”，和下面第 4 篇的 LoopSpec 论文不是一回事）。
  - 单一写入者、host 持有的统一 Step State；专门的 host Control Core；按 bucket 分发 wave；零拷贝二维 KV 转换。
  - 二维 KV：逻辑 2D block table 映射到 16-token 物理块，支持引用计数别名和 O(1) 投机回滚。退出时安装零拷贝的 step-e 别名。
  - 支持的 KV 策略：per-loop、ragged、last-loop、cyclic、SWA。论文 Table 1：Ouro 用 per-loop (alias)，Huginn 用 ragged / cyclic。
- **关键数字**（H100 80 GB，基于 vLLM v0.17.0，四个 LoopLM 家族）：
  - active-kernel GPU 时间提升到 77–90%。
  - per-request depth 下，相对未修改的 fixed-depth vLLM 容量几何平均 1.69×；iso-accuracy 早退下稠密模型 1.38–1.80×。
  - 相同自适应条件下，请求速率几何平均比 loop-sglang 高 2.0×，比打补丁的 vLLM 高 2.7×。
  - 接入精确自适应自投机后，相对 fixed-depth vLLM 容量几何平均 1.55×。
  - 16-token 分配在 1.6 M 个 GSM8K 退出 token 上多出 14–46 个百分点的 full-Dmax 碎片；copy-on-exit 会丢掉二维 KV 节省，每个请求最多复制 636 MB。FA3 page-size-1 与 page-size-16 相差在 1.6%（2–4 K）和 1.1–3.9%（16–32 K）以内。
- **对 LoopEngine 的启发**：
  - 主要是服务端多请求设计。LoopEngine 当前是端侧 batch=1，短期收益有限。
  - 可借鉴的是抽象：把「当前 step、退出深度、二维 KV 映射」放进一个统一状态，KV 策略（full / decode_last / ragged / ring）用声明式配置切换，避免每种策略写一套循环。
  - 退出时用别名而不是复制（copy-on-exit 有复制开销）。

### 4. LoopSpec（流水线自投机）

- **标题**：LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers
- **链接**：https://arxiv.org/abs/2609.17184 ；代码 https://github.com/kaist-flexml-lab/loopspec
- **作者**：SangLyul Cho, Langqing Cui, Sehoon Kim, Dongsu Han, Insu Han
- **日期**：2026-09-15
- **核心问题**：looped transformer 每个 token 在每个 recurrent depth 都要重新读取同一组权重，decode 受内存带宽限制，延迟高于参数量相近的普通模型。
- **机制**：
  - 不训练。从较浅的 recurrent state 直接得到 draft token。
  - 流水线执行：未来 token 的起草和当前 token 的验证重叠，同一次权重读取同时推进多个处于不同深度的 token。
  - 可选的第二个更深 proposal depth，用 residual 分布做回退；greedy 和 sampling 下都保持无损。
  - 给出最优 proposal depth 的闭式解。
  - KV：每个分支单独维护 KV，避免覆盖其他分支还需要的 KV。
- **关键数字**（SGLang，RTX PRO 6000 Blackwell，BF16）：
  - 最多 6.83× 加速。
  - Ouro 家族（R=4）最高 3.36×；Ouro-1.4B 在 GSM8K 上 proposal depth 1 为 2.64×，depth 1,2 为 2.85×。
  - Ouro-1.4B-Thinking 约 2.05–2.70×。
  - 更深的 Raven 家族（R=32）峰值 5.88–6.83×。
- **对 LoopEngine 的启发**：
  - 这是 batch=1 端侧 decode 最直接的加速来源：一次权重读取服务多个 token。LoopEngine 已经追平 mlx-lm 的逐 token 路径，下一步要超过 mlx-lm，靠的就是这一类方法。
  - 实现要点：把「不同 token 处于不同 loop」的若干分支合成一个小 batch 过同一组权重；每个分支的 KV 写入要能在拒绝时回滚。
  - 论文在短到中等上下文的推理/代码基准上测。长上下文时流水线同一步要读多个 loop 的 KV，收益会下降，见第 5 篇。
  - 论文数字来自 NVIDIA GPU + BF16，不能直接当成 Mac 上的预期加速比，需要在 edge suite 上实测。

### 5. LoopCache（长上下文自投机）

- **标题**：LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers
- **链接**：https://arxiv.org/abs/2611.24301 ；代码 https://github.com/zZzZ9zZ9/LoopCache
- **作者**：Zizhuo Fu, Haochen Huang, Shengxuan Qiu, Linye Wei, Ziyu Tang, Runsheng Wang, Meng Li（北京大学）
- **日期**：2026-11-18
- **核心问题**：WaveFront Decoding（WFD）和 LoopSpec 这类 wave 式自投机，把处于不同 loop 的 token 放进同一步，一步最多要读 R 倍的 KV；长上下文下这部分流量会抵消加速，甚至比普通自回归更慢。另外它们只在固定 loop 起草，忽略中间预测变化。
- **机制**：
  - confidence-guided dynamic draft updating：按置信度在中间 loop 动态更新 draft。
  - **cyclic loop KV cache scheduling**：第 g 个全局 step 只读 loop c(g) = 1 + ((g−1) mod R) 的 KV，所有活跃 token 共用这一份长前缀 KV，把每步不同的全前缀 KV 读取从最多 R 份降到 1 份。
  - 分成 Spec Branch（近似，用当前 cycle 的 KV 起草）和 KV Branch（从最近的完整 KV 周期开始，按 loop 1..R 用各自的 KV 重算，保证验证精确、无损）。
  - 只给少数对 loop 敏感的浅层保留独立 KV，提高接受率。
- **关键数字**（8 张 A100，上下文 4K–128K）：平均相对 WFD 10.25×、相对 LoopSpec 14.56×；相对普通自回归（AR）5.12×、相对 draft-then-verify（DtV）2.52×。
- **对 LoopEngine 的启发**：
  - 如果实现 LoopSpec，长上下文要监控每步 KV 读取量；上下文变长后，流水线同一步读多份 KV 会成为瓶颈。
  - cyclic 调度的思路可以借鉴，但它依赖「起草阶段允许近似、验证阶段重算」。在 MLX 上实现成本较高，放在 LoopSpec 跑通之后。
  - 注意这些加速比是长上下文、多 GPU 环境下相对其他投机方法的数字，和端侧短对话不是同一场景。

### 6. ResidualQuant（跨 loop 残差 KV 量化）

- **标题**：ResidualQuant: KV Cache Quantization for Looped Transformers with 2-Bit Residuals
- **链接**：https://arxiv.org/abs/2610.10381
- **作者**：Heejun Kim, Junyoung Lee, SangLyul Cho, Dongsu Han, Insu Han, Sehoon Kim
- **日期**：2026-10-07 首次提交，v2 2026-10-29
- **核心问题**：KV cache 随 loop 数线性增长；普通 KV 量化在很低比特下精度下降明显。
- **机制**：利用不同 loop 的 KV 高度相似。以**最后一个 loop 的 KV 为参考（anchor）**，其余 loop 只存低比特残差；加上最小二乘残差缩放、旋转量化、按 loop 的 INT4/INT2 混合精度。
- **关键数字**：
  - Ouro-1.4B 直接 INT2（group size 32）MATH500 只有 27.8%；ResidualQuant 混合精度到 76.0%，BF16 基线 75.0%，理论 KV 存储减少 80.7%。
  - 在几乎相同内存预算下，比旋转量化基线最多高 13.0% 准确率。
  - RTX 5090、16k 上下文：固定 batch decode 吞吐最多 3.66×；最多 8× 更大 batch，峰值吞吐最多 5.38×。
  - 评测模型：Ouro-1.4B、Ouro-2.6B、Huginn-3.5B。
- **对 LoopEngine 的启发**：
  - LoopEngine 已经有 residual8（q8 基底加 int8 残差）的设计，方向一致，但读取时如果先重建成浮点，就省不了带宽。要拿到速度收益，attention 必须在 kernel 内完成「anchor + 反量化残差」。MLX 没有现成的这种 kernel，可以先评估用 `mx.fast` 或自定义 Metal kernel 的成本；如果做不到融合，量化只能省内存，不能提速。
  - 残差以最后一轮为参考，和 decode_last 保留最后一轮的做法兼容：最后一轮本身可以单独用较高精度保存。

### 7. 端侧 GPU 上的共享 KV + 流水线自投机

- **标题**：Enabling DRAM- and Energy-Efficient Pipelined Self-Speculative Decoding of Looped Transformers on an Edge GPU
- **链接**：https://arxiv.org/abs/2612.34918
- **作者**：Stef Cuyckens, Robin Geens, Chao Fang, Marian Verhelst（KU Leuven）
- **日期**：2026-12-21
- **核心问题**：单用户端侧 decode 受 DRAM 限制；流水线自投机让一次权重读取服务多个 token，但每个 loop 各有一份 KV，超过短上下文后 KV 占了大部分 DRAM 访问和容量。
- **机制**：
  1. 短微调，让已有 looped 模型在所有 loop 共用一份 KV，不增加权重。
  2. 早期 loop 用更少的 KV 比特，配合早退（只有 token 跳过后续 loop 时，少比特才省访问）。
  3. 所有 loop 读取同一个选出的 KV 子集，而不是各 loop 子集的并集。
  4. 能量感知的投机控制器，只起草能省下多于自身开销的额外 token。
- **关键数字**（Jetson AGX Thor，32K 上下文，四个 looped 模型）：相对 LoopCache，每个接受 token 的能量降低 2.0–3.5×，DRAM 容量降低 2.4–3.1×；五个推理和代码任务上相对原 BF16 模型平均精度只降 0.1–1.3%。共享 cache 下 Ouro-1.4B 在 32K 比当时最优少用 3.1× DRAM 容量。
- **对 LoopEngine 的启发**：
  - 场景最接近：单用户、端侧、统一的内存瓶颈。结论是短上下文先解决权重重读（自投机），长上下文 KV 成为主成本，这与 LoopEngine 自己的估算一致。
  - 共享 KV 需要微调，LoopEngine 不能直接套用；而且 CDB 论文测到 Ouro 在 single-slot 共享下 GSM8K 崩溃到 0.23%。所以这条只作为长期方向，不作为近期实现。
  - 「按上下文长度决定是否多起草几个 token」的控制器思路，可以用于 LoopSpec 在长短上下文之间切换。

---

## 2. 补充核实的相关文献（不计入上面 7 篇，供交叉参考）

| 论文 | arXiv | 日期 | 一句话 |
|---|---|---|---|
| Scaling Latent Reasoning via Looped Language Models（Ouro） | [2510.25741](https://arxiv.org/abs/2510.25741) | 2025-10-29 | §5.4.2：prefill 阶段复用 KV 会掉 10 个点以上（GSM8K）；decode 阶段 last-step reuse 在 GSM8K 78.92→78.85，MATH-500 82.40→80.40，内存降 4×；first-step reuse 崩溃到 18.73。 |
| Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach（Huginn） | [2502.05171](https://arxiv.org/abs/2502.05171) | 2025-02-07 | Huginn 原始论文；模型卡提供 KV-cache sharing（如 `compress-s16`，后一轮覆盖前面的 cache）。 |
| Recency Is the Wrong Axis: A Negative Result on Windowed Deepest-Plane KV Caching in Looped Language Models | [2610.34436](https://arxiv.org/abs/2610.34436) | 2026-10-25 | 负面结果：Ouro-1.4B 上 24 道 GSM8K，full cache 完成 23 道，只保留最近窗口全平面、其余共享最深平面的 RIPE 最多完成 2 道。提示不要把 prompt 部分也换成最深平面。 |
| Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models | [2612.41143](https://arxiv.org/abs/2612.41143) | 2026-12-24 | 前缀缓存必须按 KV 策略的等价类做 key，否则会静默出错；class-keyed prefix 在 8K、8 token 回复时把 serving 时间减半。与 LoopEngine 的 radix tree 直接相关。 |
| LoopKV: Loop-Aware KV Cache Compression for Serving Looped Transformers | [2611.04137](https://arxiv.org/abs/2611.04137) | 2026-11-03 | 按 (loop, layer) 单元离线选择 4-bit、2-bit 或复用最后一轮 KV；Ouro-1.4B 上比均匀 4-bit 少存 35% KV。 |
| LoopVQ: Sub 1-bit KV Cache Quantization for Looped Transformers | [2611.05304](https://arxiv.org/abs/2611.05304) | 2026-11-03 | 跨 loop 联合向量量化，0.5 bit/element；SGLang 中 32K 上下文 decode 延迟接近减半。 |
| Shallow Queries, Mature Values: Depth-Asynchronous Self-Speculation for Looped Transformers | [2609.34538](https://arxiv.org/abs/2609.34538) | 2026-09-28 | 浅层 query 读取 full-depth 前缀 value；DAS-Wave 相对 full-depth 自回归 4.00–6.96× 吞吐。 |
| Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation | [2507.10524](https://arxiv.org/abs/2507.10524) | 2025-07-14 | 训练时就带 router 的递归深度，recursion-wise KV cache 只存仍活跃 token 的 KV；需要专门训练的模型，不能直接用于 Ouro/Huginn。 |
| Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA | [2410.20672](https://arxiv.org/abs/2410.20672) | 2024-10-28 | 提出 Continuous Depth-wise Batching（理论分析 2–3×），是 CDB 的前身。 |

---

## 3. 针对 LoopEngine 的落地建议与优先级

前提：edge suite 是 batch=1、greedy、端侧；decode 已追平 mlx-lm（约 70 tok/s）。下面按「先单请求、先短上下文」排序。

**P0 — LoopSpec 式流水线自投机（单请求短上下文）**
- 依据：第 4 篇。Ouro R=4 上最高 3.36×，且不需要训练、无损。
- 做法：浅 loop（Ouro 用 depth 1，必要时加 depth 2 作为第二次 proposal）起草；把处于不同 loop 的多个 token 合成小 batch，一次读权重；验证失败时回滚对应分支 KV。
- 验收：edge suite 短对话 decode tok/s 相对当前 70.3 的提升，并检查 greedy 输出与非投机路径逐 token 一致。
- 风险：分支 KV 管理复杂；MLX 编译路径要求固定形状，需要为不同分支数准备固定形状。

**P1 — 长上下文 KV 读取**
- 先把 decode_last 当作近似路径单独评估：Ouro 原文报告 decode 阶段 last-step reuse 几乎无损，但 CDB 论文无法复现 single-slot 共享，LoopEngine 早期 decode_last 也曾出现后续 token 发散。必须在 GSM8K 上测准确率，而不只看速度；并且 prompt 的各 loop 平面要保留（补充文献里的负面结果 2610.34436 和 Ouro 原文都指向 prompt 侧共享有风险）。
- 量化：参考 ResidualQuant，以最后一轮为 anchor 存残差；只有在 attention 内融合反量化时才可能提速。先做 microbenchmark 比较「读取压缩 KV + kernel 内重建」和「先反量化成浮点」。

**P2 — 早退 + Ragged KV（单请求也能省 loop 计算）**
- 把退出判断留在设备侧，去掉 loop 之间的 `mx.eval`。
- 退出后跳过该 token 剩余 loop，并用 min(d, e_i) 别名让后续 token 在更深 loop 读到 KV。先用 Dense-Ragged。
- 多请求时再考虑 CDB 的 refill / no-refill：Ouro 用 refill，Huginn 攒 coda batch。

**P3 — 工程整理与 Huginn**
- 借鉴 LoopServe 的统一 step state 和声明式 KV 策略，把 full / decode_last / ragged / ring 统一到一个接口。
- radix tree 前缀缓存的 key 要包含 loop 数和 KV 策略，避免不同策略之间错误复用。
- Huginn 编译 decode 路径；Huginn 对 KV 共享不敏感甚至更好（CDB Table 4），可以用 ring / single-slot。

**暂不做**：SSD 分层和 GPU 辅助 IO。权重和当前测试的 KV 都在内存里，旁路测量也显示这台机器上 MTLIO 不如后台 `pread`。

---

## 4. 可直接发给 Cursor 云端任务的指令草稿

```
LoopEngine 的 decode 已经追平 mlx-lm（短对话 70.3 tok/s）。下一步做 loop 模型自己的优化。附件 loop_transformer_papers.md 是核实过的论文调研，请先读第 0、1、3 节。

1. 首选实现 LoopSpec（arXiv 2609.17184）式的流水线自投机，目标是 batch=1 短上下文：Ouro 用浅 loop depth 1 起草（可选 depth 2 第二次 proposal），把处于不同 loop 的多个 token 合成小 batch 过同一组权重，验证失败时回滚分支 KV。greedy 下输出必须与当前非投机路径逐 token 一致。
2. 长上下文：单独评估 decode_last，但保留 prompt 的全部 loop 平面，并在 GSM8K 子集上报告准确率，不要只报速度。KV 量化参考 ResidualQuant（arXiv 2610.10381），先测 attention 内融合反量化是否真的减少读取时间。
3. 早退：退出判断留在设备侧，配合 Ragged KV（arXiv 2610.09013）的 min(d, exit_i) 别名，先用 Dense-Ragged。
4. 多请求 depth batching（CDB, arXiv 2608.09444；LoopServe, arXiv 2612.20507）和 SSD 分层暂不做。
5. 所有加速比都在 data/edge_suite.json 上与当前 70.3 / 73.0 tok/s 对比，论文里的 GPU 数字只作参考。
```
