"""The device that --device names."""
import torch


def resolve_device(device):
    """Return the torch device that a --device value names: the GPU of that index with CUDA ('1' is cuda:1), MPS on
    a Mac without CUDA, and the CPU for 'cpu' or without either. A torch device is returned as it is."""
    if isinstance(device, str):
        if torch.cuda.is_available() and device != 'cpu':
            device = torch.device(f'cuda:{device}')
        elif torch.backends.mps.is_available() and device != 'cpu':
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    return device
