# V-DistInfer: Minimalist Tensor Parallelism Demo

极简版张量并行 (Tensor Parallelism) 实现，专注于数据流动与并行计算逻辑。

## 📁 项目结构

```
distribute-demo/
├── main.py                 # 入口：初始化分布式环境 + 运行 ParallelBlock
├── run.sh                  # 启动脚本：torchrun --nproc_per_node=2
├── parallel/
│   ├── __init__.py
│   ├── distributed.py      # 分布式工具：获取 rank/world_size，all_reduce
│   ├── column_parallel_linear.py   # 列切分线性层 (输入全量，输出切半)
│   └── row_parallel_linear.py      # 行切分线性层 (输入切半，输出全量，末行 all_reduce)
├── layers/
│   ├── __init__.py
│   ├── parallel_mlp.py     # MLP = ColumnParallelLinear → RowParallelLinear
│   ├── parallel_attention.py   # 自注意力：QKV 切半，Attention 输出 all-reduce
│   └── parallel_block.py   # 一个 Transformer Block：MLP + Attention + Residual
├── utils/
│   ├── __init__.py
│   └── shard_manager.py    # 权重分发：从主进程加载模型，按 rank 分发切分后的权重
└── test/
    ├── __init__.py
    └── test_equivalence.py # 单元测试：对比单卡 vs 双卡结果，确保 L1 Loss = 0
```

## 🔄 数据流动与 TP 执行入口

### 单卡基线 (Baseline)
```
Input [B, H] 
→ Linear(H, H) [1024, 1024] 
→ Output [B, H]
```

### 双卡 Tensor Parallel (TP=2) 数据流向图

```
                          Input [B, H]
                    ┌──────────┴──────────┐
                    │                     │
              Rank 0 (GPU 0)        Rank 1 (GPU 1)
                    │                     │
                    ▼                     ▼
┌─────────────────────────────────────────────────────────┐
│           ColumnParallelLinear (无通信)                 │
│  W0 [H, H/2]              W1 [H, H/2]                  │
│  y0 = x @ W0.T           y1 = x @ W1.T                 │
│  Output: [B, H/2]        Output: [B, H/2]              │
└─────────────────────────────────────────────────────────┘
                    │                     │
                    ▼                     ▼
              [B, H/2]               [B, H/2]
                    │                     │
                    ▼                     ▼
┌─────────────────────────────────────────────────────────┐
│           RowParallelLinear (末尾 all-reduce)           │
│  W0 [H/2, H]             W1 [H/2, H]                   │
│  z0 = y0 @ W0.T         z1 = y1 @ W1.T                 │
│        ↓                        ↓                       │
│  [B, H] ──all_reduce──► [B, H] ◄──all_reduce── [B, H]  │
│        └─────────────────┬─────────────────┘            │
│                         ▼                               │
│              Final Output [B, H]                        │
└─────────────────────────────────────────────────────────┘
```

### 关键通信点

| 位置 | 操作 | 通信类型 | 原因 |
|------|------|---------|------|
| 1 | ColumnParallelLinear 输出 | 无 | 每个 rank 独立计算部分输出 |
| 2 | RowParallelLinear 末尾 | `all_reduce` | 聚合各 rank 的部分结果得到完整输出 |

## 🔥 核心实现细节

### 1. ColumnParallelLinear (parallel/column_parallel_linear.py)
```python
class ColumnParallelLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        
        # 权重按列切分：完整输入 -> 切半输出
        # 每个 rank 持有 out_features / world_size 列
        self.weight = nn.Parameter(torch.randn(out_features // self.world_size, in_features))
    
    def forward(self, x):
        # 本地计算：y = x @ W.T
        output = F.linear(x, self.weight)
        return output  # 无需通信，切半输出直接传给 RowParallel
```

### 2. RowParallelLinear (parallel/row_parallel_linear.py)
```python
class RowParallelLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        
        # 权重按行切分：切半输入 -> 完整输出
        # 每个 rank 持有 in_features / world_size 行
        self.weight = nn.Parameter(torch.randn(out_features, in_features // self.world_size))
    
    def forward(self, x):
        # 输入已是切半的 [B, H/2]
        output = F.linear(x, self.weight)
        
        # 关键：所有 rank 的结果需要 all-reduce 聚合
        dist.all_reduce(output, op=dist.ReduceOp.SUM)
        return output  # [B, H] 完整输出
```

### 3. ParallelMLP (layers/parallel_mlp.py)
```python
class ParallelMLP(nn.Module):
    def __init__(self, hidden_size, inter_size):
        super().__init__()
        # ColumnParallel: up-projection
        self.dense_h_to_4h = ColumnParallelLinear(hidden_size, inter_size)
        # RowParallel: down-projection (输入是 all-reduce 后的结果)
        self.dense_4h_to_h = RowParallelLinear(inter_size, hidden_size)
    
    def forward(self, x):
        # x [B, H] -> up [B, 4H] -> down [B, H]
        x = self.dense_h_to_4h(x)
        x = F.gelu(x)
        x = self.dense_4h_to_h(x)
        return x
```

### 4. ParallelAttention (layers/parallel_attention.py)
```python
class ParallelAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # QKV 统一用 ColumnParallel：每个 rank 计算一半的 head
        self.query = ColumnParallelLinear(hidden_size, hidden_size)
        self.key   = ColumnParallelLinear(hidden_size, hidden_size)
        self.value = ColumnParallelLinear(hidden_size, hidden_size)
        
        # 输出投影用 RowParallel
        self.dense = RowParallelLinear(hidden_size, hidden_size)
    
    def forward(self, x):
        # x [B, H] -> Q/K/V 各 [B, H/2]
        q = self.query(x).view(B, self.num_heads // 2, self.head_dim)
        k = self.key(x).view(B, self.num_heads // 2, self.head_dim)
        v = self.value(x).view(B, self.num_heads // 2, self.head_dim)
        
        # Attention 计算 (本地)
        attn_output = scaled_dot_product_attention(q, k, v)
        attn_output = attn_output.flatten(2)
        
        # RowParallel 输出投影 + all-reduce
        output = self.dense(attn_output)
        return output
```

### 5. ParallelBlock (layers/parallel_block.py)
```python
class ParallelTransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, inter_size):
        super().__init__()
        self.attention = ParallelAttention(hidden_size, num_heads)
        self.mlp = ParallelMLP(hidden_size, inter_size)
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
    
    def forward(self, x):
        # Pre-LN 结构
        residual = x
        x = self.input_layernorm(x)
        x = self.attention(x)  # RowParallel 会做 all-reduce
        x = residual + x
        
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)  # RowParallel 会做 all-reduce
        x = residual + x
        return x
```

## 🚀 启动方式

```bash
# 双卡并行运行
torchrun --nproc_per_node=2 main.py

# 或指定 GPU
torchrun --nproc_per_node=2 --master_addr=localhost --master_port=29500 main.py
```

## ✅ 验证正确性

运行单元测试，确保并行计算结果与单卡基线完全一致：
```bash
python -m test.test_equivalence
```

期望输出：`L1 Loss = 0.0` (允许浮点误差 < 1e-6)

## 📊 性能对比 (可选)

```python
# 测量单卡延迟 vs 双卡延迟
import time

# 单卡
start = time.time()
baseline_output = baseline_model(input)
baseline_time = time.time() - start

# 双卡 (TP=2)
start = time.time()
tp_output = tp_model(input)
tp_time = time.time() - start
```

## 📝 关键点总结

| 层级 | 操作 | 权重切分方式 | 通信时机 |
|------|------|-------------|---------|
| ColumnParallelLinear | y = xW | 按 **列** 切 W (out_features/2) | 无通信 |
| RowParallelLinear | y = xW | 按 **行** 切 W (in_features/2) | Forward 末尾 all-reduce |
| ParallelAttention | QKV 投影 | 每个 rank 计算一半 head | 最后一个 Dense 层 all-reduce |
| ParallelBlock | Block 级 | 组合多个并行层 | 在 MLP 和 Attention 输出处 |

## 🔧 依赖

- PyTorch >= 2.0
- torch.distributed (NCCL backend)
- Python >= 3.8