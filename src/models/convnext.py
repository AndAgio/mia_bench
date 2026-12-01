"""ConvNeXt-Tiny (Liu et al., CVPR 2022), torchvision's implementation with a stem fit to the input size."""
from typing import Sequence

import torch
import torch.nn as nn
from torchvision.models import convnext_tiny

from .stems import is_small_image, no_inplace_relu


class ConvNeXtTiny(nn.Module):
    """ConvNeXt-Tiny: a convolutional network modernised after vision transformers, with stages of 3, 3, 9 and 3 blocks.

    Its ImageNet stem cuts the image into 4x4 patches. Small images (see stems.SMALL_IMAGE_SIZE) start with a 3x3
    convolution of stride 1 instead, so that the last stage still sees a 4x4 map of a 32x32 image.
    """
    def __init__(self, channel: int = 3, num_classes: int = 10, im_size: Sequence[int] = (32, 32)):
        """Build the network for images with this many channels and this size, and this many classes."""
        super().__init__()
        self.name = 'convnext_tiny'
        network = convnext_tiny(num_classes=num_classes)
        if is_small_image(im_size):
            network.features[0][0] = nn.Conv2d(channel, 96, kernel_size=3, stride=1, padding=1)
        else:
            network.features[0][0] = nn.Conv2d(channel, 96, kernel_size=4, stride=4)
        self.network = no_inplace_relu(network)

    def feature(self, x: torch.Tensor) -> torch.Tensor:
        """Return the normalised pooled features that the classifier's linear layer reads, without gradients."""
        with torch.no_grad():
            return self._pooled(x)

    def _pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled and normalised features of a batch."""
        n = self.network
        return n.classifier[1](n.classifier[0](n.avgpool(n.features(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits of a batch."""
        return self.network.classifier[2](self._pooled(x))
