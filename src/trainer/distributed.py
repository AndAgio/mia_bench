"""Helpers for training on several GPUs with DDP; each does nothing outside DDP."""
import os
import torch
from typing import Tuple
try:
    import torch.distributed as dist
except Exception:
    dist = None


# TODO: Restructure everything into a single class.
# Issue URL: https://github.com/AndAgio/mia_bench/issues/8
# assignees: AndAgio

# ---- DDP setup/teardown ----
def get_ddp_info() -> Tuple[bool, int, int]:
    """Return whether DDP is running, this process's rank and the number of processes."""
    try:
        if dist.is_available() and dist.is_initialized():
            return True, dist.get_rank(), dist.get_world_size()
    except Exception:
        pass
    return False, 0, 1


def maybe_init_ddp(use_ddp: bool, device: str = 'cpu', backend: str = "nccl"):
    """
    Initialize DDP only if requested and not already initialized.
    Returns: (rank, world_size, local_rank, device)
    """
    if use_ddp and not ddp_ready() and device != 'cpu':
        dist.init_process_group(backend=backend)
    is_available, rank, world = get_ddp_info()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available() and device != 'cpu':
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    elif hasattr(torch, "mps") and torch.backends.mps.is_available() and device != 'cpu':
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return rank, world, local_rank, device


def maybe_cleanup_ddp():
    """End the DDP process group, if one is running."""
    if ddp_ready():
        dist.destroy_process_group()


def ddp_ready() -> bool:
    """Return whether a DDP process group is running."""
    return (dist is not None) and dist.is_available() and dist.is_initialized()


def is_rank0() -> bool:
    """Return whether this process is rank 0, which writes files; always true outside DDP."""
    return (not ddp_ready()) or dist.get_rank() == 0


def ddp_barrier() -> None:
    """Wait for every DDP rank; nothing outside DDP."""
    if ddp_ready():
        dist.barrier()

def ddp_broadcast_flag(flag: bool, device: torch.device) -> bool:
    """Return rank 0's flag on every rank; outside DDP, the flag itself."""
    if not ddp_ready():
        return flag
    tensor = torch.tensor([int(flag)], device=device)
    dist.broadcast(tensor, src=0)
    return bool(tensor.item())
