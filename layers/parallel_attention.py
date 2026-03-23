import torch
import torch.nn as nn
import torch.nn.functional as F
from parallel import ColumnParallelLinear, RowParallelLinear


class ParallelAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        self.query = ColumnParallelLinear(hidden_size, hidden_size)
        self.key = ColumnParallelLinear(hidden_size, hidden_size)
        self.value = ColumnParallelLinear(hidden_size, hidden_size)
        
        self.dense = RowParallelLinear(hidden_size, hidden_size, input_is_parallel=True)
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        
        q = q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_output = F.scaled_dot_product_attention(q, k, v)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.hidden_size)
        
        output = self.dense(attn_output)
        
        return output