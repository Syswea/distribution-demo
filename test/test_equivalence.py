import torch
import torch.nn as nn
import torch.distributed as dist
import os


def test_column_parallel_equivalence():
    from parallel import ColumnParallelLinear
    
    hidden_size = 1024
    batch_size = 4
    
    torch.manual_seed(42)
    
    baseline = nn.Linear(hidden_size, hidden_size)
    
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    
    weight_slice = baseline.weight.data.T.chunk(world_size, dim=0)[rank].T.contiguous()
    bias_slice = baseline.bias.data.chunk(world_size, dim=0)[rank] if baseline.bias is not None else None
    
    parallel = ColumnParallelLinear(hidden_size, hidden_size)
    parallel.weight.data = weight_slice
    if bias_slice is not None:
        parallel.bias.data = bias_slice
    
    x = torch.randn(batch_size, hidden_size)
    
    baseline_out = baseline(x)
    parallel_out = parallel(x)
    
    if world_size > 1:
        parallel_out_list = [torch.zeros_like(parallel_out) for _ in range(world_size)]
        dist.all_gather(parallel_out_list, parallel_out)
        parallel_out_gathered = torch.cat(parallel_out_list, dim=-1)
    else:
        parallel_out_gathered = parallel_out
    
    loss = torch.abs(baseline_out - parallel_out_gathered).mean().item()
    
    if rank == 0:
        print(f"ColumnParallelLinear L1 Loss: {loss}")
        assert loss < 1e-5, f"Loss {loss} too large"
        print("PASSED!")


def test_row_parallel_equivalence():
    from parallel import RowParallelLinear
    
    hidden_size = 1024
    batch_size = 4
    
    torch.manual_seed(42)
    
    baseline = nn.Linear(hidden_size, hidden_size)
    
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    
    weight_slice = baseline.weight.data.T.chunk(world_size, dim=1)[rank].T.contiguous()
    
    parallel = RowParallelLinear(hidden_size, hidden_size)
    parallel.weight.data = weight_slice
    if baseline.bias is not None:
        parallel.bias.data = baseline.bias.data
    
    x = torch.randn(batch_size, hidden_size)
    
    x_slice = x.chunk(world_size, dim=-1)[rank]
    
    baseline_out = baseline(x)
    parallel_out = parallel(x)
    
    loss = torch.abs(baseline_out - parallel_out).mean().item()
    
    if rank == 0:
        print(f"RowParallelLinear L1 Loss: {loss}")
        assert loss < 1e-5, f"Loss {loss} too large"
        print("PASSED!")


def test_mlp_equivalence():
    from layers import ParallelMLP
    
    hidden_size = 1024
    inter_size = 4096
    batch_size = 4
    
    torch.manual_seed(42)
    
    baseline_mlp = nn.Sequential(
        nn.Linear(hidden_size, inter_size),
        nn.GELU(),
        nn.Linear(inter_size, hidden_size)
    )
    
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    
    parallel_mlp = ParallelMLP(hidden_size, inter_size)
    
    with torch.no_grad():
        w1_slice = baseline_mlp[0].weight.data.T.chunk(world_size, dim=0)[rank].T.contiguous()
        b1_slice = baseline_mlp[0].bias.data.chunk(world_size, dim=0)[rank]
        parallel_mlp.dense_h_to_4h.weight.data = w1_slice
        parallel_mlp.dense_h_to_4h.bias.data = b1_slice
        
        w2_slice = baseline_mlp[2].weight.data.T.chunk(world_size, dim=1)[rank].T.contiguous()
        parallel_mlp.dense_4h_to_h.weight.data = w2_slice
        parallel_mlp.dense_4h_to_h.bias.data = baseline_mlp[2].bias.data
    
    x = torch.randn(batch_size, hidden_size)
    
    baseline_out = baseline_mlp(x)
    parallel_out = parallel_mlp(x)
    
    if world_size > 1:
        parallel_out_list = [torch.zeros_like(parallel_out) for _ in range(world_size)]
        dist.all_gather(parallel_out_list, parallel_out)
        parallel_out_gathered = torch.cat(parallel_out_list, dim=-1)
    else:
        parallel_out_gathered = parallel_out
    
    loss = torch.abs(baseline_out - parallel_out_gathered).mean().item()
    
    if rank == 0:
        print(f"ParallelMLP L1 Loss: {loss}")
        assert loss < 1e-5, f"Loss {loss} too large"
        print("PASSED!")


if __name__ == "__main__":
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
    
    rank = dist.get_rank() if dist.is_initialized() else 0
    
    if rank == 0:
        print("=" * 50)
        print("Testing ColumnParallelLinear...")
        print("=" * 50)
    test_column_parallel_equivalence()
    
    if rank == 0:
        print("=" * 50)
        print("Testing RowParallelLinear...")
        print("=" * 50)
    test_row_parallel_equivalence()
    
    if rank == 0:
        print("=" * 50)
        print("Testing ParallelMLP...")
        print("=" * 50)
    test_mlp_equivalence()
    
    if rank == 0:
        print("=" * 50)
        print("ALL TESTS PASSED!")
        print("=" * 50)