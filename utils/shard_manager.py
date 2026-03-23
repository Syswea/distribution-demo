import torch
import torch.nn as nn
import torch.distributed as dist
from parallel import get_rank, get_world_size


class ShardManager:
    def __init__(self):
        self.rank = get_rank()
        self.world_size = get_world_size()
    
    def shard_linear(self, original_weight, original_bias=None):
        if self.world_size == 1:
            return nn.Parameter(original_weight), nn.Parameter(original_bias) if original_bias is not None else None
        
        weight = original_weight.chunk(self.world_size, dim=0)[self.rank]
        
        if original_bias is not None:
            bias = original_bias.chunk(self.world_size, dim=0)[self.rank]
        else:
            bias = None
        
        return nn.Parameter(weight), nn.Parameter(bias) if bias is not None else None
    
    def shard_column_linear(self, original_weight, original_bias=None):
        if self.world_size == 1:
            return nn.Parameter(original_weight), nn.Parameter(original_bias) if original_bias is not None else None
        
        weight = original_weight.T.chunk(self.world_size, dim=0)
        weight = weight[self.rank].T.contiguous()
        
        if original_bias is not None:
            bias = original_bias.chunk(self.world_size, dim=0)[self.rank]
        else:
            bias = None
        
        return nn.Parameter(weight), nn.Parameter(bias) if bias is not None else None
    
    def shard_row_linear(self, original_weight, original_bias=None):
        if self.world_size == 1:
            return nn.Parameter(original_weight), nn.Parameter(original_bias) if original_bias is not None else None
        
        weight = original_weight.T.chunk(self.world_size, dim=1)
        weight = weight[self.rank].T.contiguous()
        
        return nn.Parameter(weight), nn.Parameter(original_bias) if original_bias is not None else None