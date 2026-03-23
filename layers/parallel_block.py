import torch
import torch.nn as nn
from .parallel_mlp import ParallelMLP
from .parallel_attention import ParallelAttention


class ParallelTransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, inter_size):
        super().__init__()
        self.attention = ParallelAttention(hidden_size, num_heads)
        self.mlp = ParallelMLP(hidden_size, inter_size)
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
    
    def forward(self, x):
        residual = x
        x = self.input_layernorm(x)
        x = self.attention(x)
        x = residual + x
        
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = residual + x
        
        return x