既然要极简，我们就把目标锁定在：**实现一个支持 Tensor Parallel (TP) 的自定义 Transformer Block，并验证其与单卡串行计算的结果一致性。**

以下是为你量身定制的《**极简版 V-DistInfer 实战计划书**》。

---

## 📖 项目概览：V-DistInfer (Minimalist TP)

**核心目标**：在 21 天内，手动实现 Transformer 的张量并行分片逻辑，并在双卡 V100S 上完成性能对标。
**技术栈**：PyTorch, `torch.distributed` (NCCL), Python.

---

## 🛠️ 第一周：核心算子实现 (逻辑闭环)

**目标：** 在本地环境（哪怕是 CPU 或单块 GPU）实现并行矩阵乘法逻辑。

1. **环境准备**：
* 理解 `torch.distributed.init_process_group`。
* 学会使用 `torchrun --nproc_per_node=2` 启动双进程模拟。


2. **算子编写**：
* **ColumnParallelLinear**：实现权重按列切分，输出 `[Batch, Out/2]`。
* **RowParallelLinear**：实现权重按行切分，输入 `[Batch, In/2]`，并在 Forward 最后一行加入 `dist.all_reduce`。


3. **等价性校验 (The Unit Test)**：
* 随机初始化一个大的 `nn.Linear(1024, 1024)`。
* 手动将其权重切分给 Rank 0 和 Rank 1。
* 对比 `并行计算结果` 与 `原始单卡结果` 的 `L1 Loss`，确保误差为 0。



---

## 🚀 第二周：极简 Block 组装 (云端双卡)

**目标：** 租用 V100S，跑通一个完整的并行层。

1. **构建 ParallelBlock**：
* 将 `Column` 和 `Row` 算子组合成一个 MLP 层。
* 仿照 Llama 结构，实现一个简单的 **ParallelAttention**（每个 Rank 负责一半的 Query/Key/Value Heads）。


2. **在线分片加载 (Online Sharding)**：
* 编写一个 `ShardManager`：主进程加载一个小模型（如 GPT-2 或 TinyLlama）到内存，然后利用 `dist.scatter` 或直接按 Rank 索引分发权重。
* **避坑指南**：不要碰磁盘分片，全在内存里做，代码量减少 70%。


3. **跑通 Forward/Backward**：
* 在双卡 V100S 上执行一次前向传播，观察 NCCL 后台通信是否正常。



---

## 📊 第三周：性能 Benchmark 与 简历包装

**目标：** 拿到量化数据，完成项目结项。

1. **性能压测**：
* 对比 **单卡直接跑** vs **双卡 TP 跑** 同一个模型的 Latency。
* 改变隐藏层维度（如从 1024 增加到 8192），观察通信开销随宽度的变化规律。


2. **简历亮点萃取**：
* **技术点 A**：手动实现 Row/Column Parallel 算子，深入掌握 Tensor Parallel 减少显存压力的底层原理。
* **技术点 B**：基于 NCCL 的 `all_reduce` 通信优化，理解计算与通信的重叠（Overlap）可能性。
* **技术点 C**：在 V100S (32GB) 环境下解决超宽 Hidden Dimension 模型的并行计算问题。


3. **文档化**：写一份 500 字的 README，贴上一张你亲手画的并行数据流向图。

---