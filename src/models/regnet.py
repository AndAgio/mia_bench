"""RegNetY-400MF (Radosavovic et al., CVPR 2020), torchvision's implementation with a stem fit to the input size."""
from typing import Sequence

import torch
import torch.nn as nn
from torchvision.models import regnet_y_400mf

from .stems import is_small_image, no_inplace_relu


class RegNetY400MF(nn.Module):
    """RegNetY-400MF: a network from the RegNet design space, with squeeze-and-excitation, of about 400 MFLOPs.

    Small images (see stems.SMALL_IMAGE_SIZE) start with a 3x3 convolution of stride 1 instead of 2.
    """
    def __init__(self, channel: int = 3, num_classes: int = 10, im_size: Sequence[int] = (32, 32)):
        """Build the network for images with this many channels and this size, and this many classes."""
        super().__init__()
        self.name = 'regnety_400mf'
        network = regnet_y_400mf(num_classes=num_classes)
        stride = 1 if is_small_image(im_size) else 2
        network.stem[0] = nn.Conv2d(channel, 32, kernel_size=3, stride=stride, padding=1, bias=False)
        self.network = no_inplace_relu(network)

    def feature(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features that the classifier reads, without gradients."""
        with torch.no_grad():
            return self._pooled(x)

    def _pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features of a batch."""
        n = self.network
        return n.avgpool(n.trunk_output(n.stem(x))).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits of a batch."""
        return self.network.fc(self._pooled(x))
