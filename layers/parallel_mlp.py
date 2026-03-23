import torch
import torch.nn as nn
import torch.nn.functional as F
from parallel import ColumnParallelLinear, RowParallelLinear


class ParallelMLP(nn.Module):
    def __init__(self, hidden_size, inter_size):
        super().__init__()
        self.dense_h_to_4h = ColumnParallelLinear(hidden_size, inter_size)
        self.dense_4h_to_h = RowParallelLinear(inter_size, hidden_size, input_is_parallel=True)
    
    def forward(self, x):
        x = self.dense_h_to_4h(x)
        x = F.gelu(x)
        x = self.dense_4h_to_h(x)
        return x