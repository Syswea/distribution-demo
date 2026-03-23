import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from .distributed import get_rank, get_world_size


class ColumnParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, gather_output=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gather_output = gather_output
        
        self.world_size = get_world_size()
        self.rank = get_rank()
        
        self.out_features_per_partition = out_features // self.world_size
        
        self.weight = nn.Parameter(
            torch.randn(self.out_features_per_partition, in_features)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features_per_partition))
        else:
            self.register_parameter('bias', None)
    
    def forward(self, x):
        output = F.linear(x, self.weight, self.bias)
        
        if self.gather_output and self.world_size > 1:
            output_list = [torch.zeros_like(output) for _ in range(self.world_size)]
            dist.all_gather(output_list, output)
            output = torch.cat(output_list, dim=-1)
        
        return output