"""ResNeXt-50 32x4d (Xie et al., CVPR 2017), torchvision's implementation with a stem fit to the input size."""
from typing import Sequence

import torch
import torch.nn as nn
from torchvision.models import resnext50_32x4d

from .stems import is_small_image, no_inplace_relu


class ResNeXt50(nn.Module):
    """ResNeXt-50 with 32 groups of width 4: bottleneck blocks of 3, 4, 6 and 3.

    Small images (see stems.SMALL_IMAGE_SIZE) start with a 3x3 convolution of stride 1 and no max-pool, as in the
    CIFAR version of the network; larger ones keep the ImageNet stem.
    """
    def __init__(self, channel: int = 3, num_classes: int = 10, im_size: Sequence[int] = (32, 32)):
        """Build the network for images with this many channels and this size, and this many classes."""
        super().__init__()
        self.name = 'resnext50'
        network = resnext50_32x4d(num_classes=num_classes)
        if is_small_image(im_size):
            network.conv1 = nn.Conv2d(channel, 64, kernel_size=3, stride=1, padding=1, bias=False)
            network.maxpool = nn.Identity()
        else:
            network.conv1 = nn.Conv2d(channel, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.network = no_inplace_relu(network)

    def feature(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features that the classifier reads, without gradients."""
        with torch.no_grad():
            return self._pooled(x)

    def _pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features of a batch."""
        n = self.network
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        return n.avgpool(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits of a batch."""
        return self.network.fc(self._pooled(x))
