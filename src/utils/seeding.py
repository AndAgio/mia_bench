"""Seeding of the random generators."""
import hashlib
import random
import numpy as np
import torch


def seed_everything(seed: int):
    """Seed Python, NumPy and PyTorch (CPU, CUDA and MPS), and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    # cuDNN flags (safe even if CUDA is not available):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def purpose_seed(seed: int, purpose: str) -> int:
    """Return a seed made from the run's seed and a purpose, such as 'shadow models'.

    Models built for different purposes from one --seed start from different weights: a shadow model of the target's
    architecture does not start from the target's weights, which the attacker cannot know.
    """
    digest = hashlib.sha256(f'{seed}:{purpose}'.encode()).digest()
    return int.from_bytes(digest[:4], 'big')


def seed_for(seed: int, purpose: str):
    """Seed the random generators for a purpose (purpose_seed), e.g. right before building a model, so that the
    model starts from the same weights in every run with this seed, whatever ran before it in the process."""
    seed_everything(purpose_seed(seed, purpose))
