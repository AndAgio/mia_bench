"""MobileNetV2 (Sandler et al., CVPR 2018), torchvision's implementation with a stem fit to the input size."""
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2

from .stems import is_small_image, no_inplace_relu


class MobileNetV2(nn.Module):
    """MobileNetV2: inverted residual blocks with linear bottlenecks, at width 1.0.

    Small images (see stems.SMALL_IMAGE_SIZE) start with a 3x3 convolution of stride 1 instead of 2.
    """
    def __init__(self, channel: int = 3, num_classes: int = 10, im_size: Sequence[int] = (32, 32)):
        """Build the network for images with this many channels and this size, and this many classes."""
        super().__init__()
        self.name = 'mobilenet_v2'
        network = mobilenet_v2(num_classes=num_classes)
        stride = 1 if is_small_image(im_size) else 2
        network.features[0][0] = nn.Conv2d(channel, 32, kernel_size=3, stride=stride, padding=1, bias=False)
        self.network = no_inplace_relu(network)

    def feature(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features that the classifier reads, without gradients."""
        with torch.no_grad():
            return self._pooled(x)

    def _pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features of a batch."""
        return F.adaptive_avg_pool2d(self.network.features(x), 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits of a batch."""
        return self.network.classifier(self._pooled(x))
