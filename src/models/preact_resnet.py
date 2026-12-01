"""PreActResNet-18 (He et al., ECCV 2016): a ResNet whose blocks normalize and activate before each convolution."""
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stems import is_small_image


class PreActBlock(nn.Module):
    """A pre-activation basic block: BN-ReLU-conv twice, with an identity or 1x1 shortcut."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        """Build the block, with a 1x1 shortcut when its stride or width changes the input's shape."""
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.shortcut = None
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the block's output; the shortcut takes the pre-activated input, as in the paper."""
        out = F.relu(self.bn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + shortcut


class PreActResNet18(nn.Module):
    """PreActResNet-18: pre-activation basic blocks, two per stage, with 64, 128, 256 and 512 channels.

    Small images (see stems.SMALL_IMAGE_SIZE) start with a 3x3 convolution of stride 1, as in the CIFAR version of the
    network; larger ones start with a 7x7 convolution of stride 2 and a max-pool, as ImageNet ResNets do.
    """
    def __init__(self, channel: int = 3, num_classes: int = 10, im_size: Sequence[int] = (32, 32)):
        """Build the network for images with this many channels and this size, and this many classes."""
        super().__init__()
        self.name = 'preact_resnet18'
        if is_small_image(im_size):
            self.stem = nn.Conv2d(channel, 64, kernel_size=3, stride=1, padding=1, bias=False)
        else:
            self.stem = nn.Sequential(nn.Conv2d(channel, 64, kernel_size=7, stride=2, padding=3, bias=False),
                                      nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
        stages, in_channels = [], 64
        for out_channels, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            stages.append(nn.Sequential(PreActBlock(in_channels, out_channels, stride),
                                        PreActBlock(out_channels, out_channels, 1)))
            in_channels = out_channels
        self.stages = nn.Sequential(*stages)
        self.bn = nn.BatchNorm2d(512)
        self.fc = nn.Linear(512, num_classes)

    def feature(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features that the classifier reads, without gradients."""
        with torch.no_grad():
            return self._pooled(x)

    def _pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pooled features of a batch, after the final batch normalization and ReLU."""
        x = F.relu(self.bn(self.stages(self.stem(x))))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits of a batch."""
        return self.fc(self._pooled(x))
