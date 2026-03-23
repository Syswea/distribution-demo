import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from .distributed import get_rank, get_world_size, all_reduce


class RowParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, input_is_parallel=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.input_is_parallel = input_is_parallel
        
        self.world_size = get_world_size()
        self.rank = get_rank()
        
        self.in_features_per_partition = in_features // self.world_size
        
        self.weight = nn.Parameter(
            torch.randn(out_features, self.in_features_per_partition)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
    
    def forward(self, x):
        if not self.input_is_parallel:
            x = x.chunk(self.world_size, dim=-1)[self.rank]
        
        output = F.linear(x, self.weight, self.bias)
        
        if self.world_size > 1:
            all_reduce(output)
        
        return output