"""ShuffleNetV2 1.0x (Ma et al., ECCV 2018), torchvision's implementation with a stem fit to the input size."""
from typing import Sequence

import torch
import torch.nn as nn
from torchvision.models import shufflenet_v2_x1_0

from .stems import is_small_image, no_inplace_relu


class ShuffleNetV2(nn.Module):
    """ShuffleNetV2 at width 1.0: stages of 4, 8 and 4 units with 116, 232 and 464 channels.

    Small images (see stems.SMALL_IMAGE_SIZE) start with a 3x3 convolution of stride 1 and no max-pool, as in the
    CIFAR version of the network; larger ones keep the ImageNet stem.
    """
    def __init__(self, channel: int = 3, num_classes: int = 10, im_size: Sequence[int] = (32, 32)):
        """Build the network for images with this many channels and this size, and this many classes."""
        super().__init__()
        self.name = 'shufflenet_v2'
        network = shufflenet_v2_x1_0(num_classes=num_classes)
        stride = 1 if is_small_image(im_size) else 2
        network.conv1 = nn.Sequential(nn.Conv2d(channel, 24, kernel_size=3, stride=stride, padding=1, bias=False),
                                      nn.BatchNorm2d(24), nn.ReLU())
        if is_small_image(im_size):
            network.maxpool = nn.Identity()
        self.network = no_inplace_relu(network)

    def feature(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features that the classifier reads, without gradients."""
        with torch.no_grad():
            return self._pooled(x)

    def _pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features of a batch."""
        n = self.network
        x = n.maxpool(n.conv1(x))
        x = n.conv5(n.stage4(n.stage3(n.stage2(x))))
        return x.mean(dim=(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits of a batch."""
        return self.network.fc(self._pooled(x))
