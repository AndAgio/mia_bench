import os
import torch
from torch.distributed import init_process_group, destroy_process_group
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


def prepare_dataloader(dataset: Dataset, batch_size: int):
    """Return a loader that gives each DDP process its part of the dataset. Unused: DDP training uses
    src/trainer/distributed.py."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=True,
        shuffle=False,
        sampler=DistributedSampler(dataset)
    )


def ddp_setup():
    """Join the DDP process group over NCCL and pick this process's GPU. Unused: DDP training uses
    src/trainer/distributed.py."""
    init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))