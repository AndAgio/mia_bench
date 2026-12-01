"""DenseNet121 (Huang et al., CVPR 2017), torchvision's implementation with a stem fit to the input size."""
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import densenet121

from .stems import is_small_image, no_inplace_relu


class DenseNet121(nn.Module):
    """DenseNet-121: growth rate 32 and dense blocks of 6, 12, 24 and 16 layers.

    Small images (see stems.SMALL_IMAGE_SIZE) start with a 3x3 convolution of stride 1 and no max-pool, as in the
    CIFAR version of the network; larger ones keep the ImageNet stem.
    """
    def __init__(self, channel: int = 3, num_classes: int = 10, im_size: Sequence[int] = (32, 32)):
        """Build the network for images with this many channels and this size, and this many classes."""
        super().__init__()
        self.name = 'densenet121'
        network = densenet121(num_classes=num_classes)
        features = network.features
        if is_small_image(im_size):
            features.conv0 = nn.Conv2d(channel, 64, kernel_size=3, stride=1, padding=1, bias=False)
            features.pool0 = nn.Identity()
        else:
            features.conv0 = nn.Conv2d(channel, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.features = no_inplace_relu(features)
        self.classifier = network.classifier

    def feature(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features that the classifier reads, without gradients."""
        with torch.no_grad():
            return self._pooled(x)

    def _pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features of a batch."""
        return F.adaptive_avg_pool2d(F.relu(self.features(x)), 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits of a batch."""
        return self.classifier(self._pooled(x))
