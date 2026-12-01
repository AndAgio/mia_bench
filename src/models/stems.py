"""Helpers shared by the models adapted from torchvision: the input stem for small images, and no in-place ReLUs."""
from typing import Sequence

import torch.nn as nn

# Images at most this large on each side keep their resolution in the stem: a 3x3 convolution of stride 1 and no
# max-pool, as the CIFAR versions of these networks do. Larger images keep the ImageNet stem, which divides their
# side by 4 before the first stage.
SMALL_IMAGE_SIZE = 64


def is_small_image(im_size: Sequence[int]) -> bool:
    """Return whether images of this size get the small-image stem."""
    return max(im_size) <= SMALL_IMAGE_SIZE


def no_inplace_relu(model: nn.Module) -> nn.Module:
    """Turn every in-place module of the model (ReLU, ReLU6, SiLU, dropout) into an out-of-place one, and return it.

    The library's other models compute out of place: in-place activations overwrite tensors that differential
    privacy's per-sample gradients and feature hooks read.
    """
    for module in model.modules():
        if getattr(module, 'inplace', False):
            module.inplace = False
    return model
