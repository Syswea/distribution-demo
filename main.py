import torch
import torch.distributed as dist
import os
import sys


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        
        return rank, world_size, local_rank
    return 0, 1, 0


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    rank, world_size, local_rank = setup_distributed()
    
    if rank == 0:
        print(f"World Size: {world_size}")
        print(f"Rank: {rank}, Local Rank: {local_rank}")
    
    hidden_size = 1024
    num_heads = 8
    inter_size = 4096
    batch_size = 4
    seq_len = 16
    
    from layers import ParallelTransformerBlock
    
    model = ParallelTransformerBlock(
        hidden_size=hidden_size,
        num_heads=num_heads,
        inter_size=inter_size
    )
    
    if torch.cuda.is_available():
        model = model.cuda(local_rank)
    
    x = torch.randn(batch_size, seq_len, hidden_size)
    if torch.cuda.is_available():
        x = x.cuda(local_rank)
    
    if rank == 0:
        print(f"Input shape: {x.shape}")
    
    output = model(x)
    
    if rank == 0:
        print(f"Output shape: {output.shape}")
        print("Forward pass completed successfully!")
    
    if world_size > 1:
        dist.barrier()
    
    cleanup()
    
    if rank == 0:
        print("Done!")


if __name__ == "__main__":
    main()