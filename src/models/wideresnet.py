"""WideResNets (Zagoruyko and Komodakis, BMVC 2016): the CIFAR networks, and the ImageNet ones of depth 50 and 101."""
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import EmbeddingRecorder
from torchvision.models import resnet, wide_resnet50_2, wide_resnet101_2
from .stems import is_small_image, no_inplace_relu


# Acknowledgement to
# https://github.com/xternalz/WideResNet-pytorch

class BasicBlock(nn.Module):
    """The pre-activation residual block of the CIFAR WideResNets, with optional dropout."""
    def __init__(self, in_planes, out_planes, stride, dropRate=0.0):
        """Build the block, from in_planes to out_planes, with the given stride."""
        super(BasicBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.droprate = dropRate
        self.equalInOut = (in_planes == out_planes)
        self.convShortcut = (not self.equalInOut) and nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride,
                                                                padding=0, bias=False) or None

    def forward(self, x):
        """Return the output of the module."""
        if not self.equalInOut:
            x = self.relu1(self.bn1(x))
        else:
            out = self.relu1(self.bn1(x))
        out = self.relu2(self.bn2(self.conv1(out if self.equalInOut else x)))
        if self.droprate > 0:
            out = F.dropout(out, p=self.droprate, training=self.training)
        out = self.conv2(out)
        return torch.add(x if self.equalInOut else self.convShortcut(x), out)


class NetworkBlock(nn.Module):
    """A stage of nb_layers blocks, the first with the given stride."""
    def __init__(self, nb_layers, in_planes, out_planes, block, stride, dropRate=0.0):
        """Build the stage."""
        super(NetworkBlock, self).__init__()
        self.layer = self._make_layer(block, in_planes, out_planes, nb_layers, stride, dropRate)

    def _make_layer(self, block, in_planes, out_planes, nb_layers, stride, dropRate):
        """Return the blocks of the stage."""
        layers = []
        for i in range(int(nb_layers)):
            layers.append(block(i == 0 and in_planes or out_planes, out_planes, i == 0 and stride or 1, dropRate))
        return nn.Sequential(*layers)

    def forward(self, x):
        """Return the output of the module."""
        return self.layer(x)


class WideResNet_32x32(nn.Module):
    """A CIFAR WideResNet of depth 6n + 4 and width widen_factor: three stages and an average over the whole last
    feature map.

    Small images (up to stems.SMALL_IMAGE_SIZE pixels a side) start with a 3x3 convolution of stride 1, as on CIFAR.
    With imagenet_stem, for larger images, the network starts with the first layers of the ImageNet ResNets
    instead: a 7x7 convolution of stride 2, batch normalization, ReLU and a 3x3 max-pooling of stride 2, which divide
    the side by 4 before the CIFAR stages. No paper defines this variant.
    """
    def __init__(self, depth, num_classes, channel=3, widen_factor=1, drop_rate=0.0, record_embedding=False,
                 no_grad=False, imagenet_stem=False):
        """Build the network for images with this many channels, with num_classes outputs."""
        super(WideResNet_32x32, self).__init__()
        self.name = 'wideresnet_{}_{}'.format(depth, widen_factor)
        nChannels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        assert ((depth - 4) % 6 == 0)
        n = (depth - 4) / 6
        block = BasicBlock
        # 1st conv before any network block
        if imagenet_stem:
            self.conv1 = nn.Sequential(nn.Conv2d(channel, nChannels[0], kernel_size=7, stride=2, padding=3,
                                                 bias=False),
                                       nn.BatchNorm2d(nChannels[0]), nn.ReLU(inplace=False),
                                       nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
        else:
            self.conv1 = nn.Conv2d(channel, nChannels[0], kernel_size=3, stride=1,
                                   padding=3 if channel == 1 else 1, bias=False)
        # 1st block
        self.block1 = NetworkBlock(n, nChannels[0], nChannels[1], block, 1, drop_rate)
        # 2nd block
        self.block2 = NetworkBlock(n, nChannels[1], nChannels[2], block, 2, drop_rate)
        # 3rd block
        self.block3 = NetworkBlock(n, nChannels[2], nChannels[3], block, 2, drop_rate)
        # global average pooling and classifier
        self.bn1 = nn.BatchNorm2d(nChannels[3])
        self.relu = nn.ReLU(inplace=False)
        self.fc = nn.Linear(nChannels[3], num_classes)
        self.nChannels = nChannels[3]

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.bias.data.zero_()

        self.embedding_recorder = EmbeddingRecorder(record_embedding)
        self.no_grad = no_grad

    def get_last_layer(self):
        """Return the classifier."""
        return self.fc

    def forward(self, x):
        """Return the logits of a batch."""
        with torch.set_grad_enabled(not self.no_grad):
            out = self.conv1(x)
            out = self.block1(out)
            out = self.block2(out)
            out = self.block3(out)
            out = self.relu(self.bn1(out))
            # A window as large as the map: the 8x8 average at 32 pixels, the whole map for larger small images.
            out = F.avg_pool2d(out, out.shape[-2:])
            out = out.view(-1, self.nChannels)
            out = self.embedding_recorder(out)
        return self.fc(out)
    
    def feature(self, x):
        """Return the pooled features that the classifier reads, without gradients."""
        with torch.no_grad():
            out = self.conv1(x)
            out = self.block1(out)
            out = self.block2(out)
            out = self.block3(out)
            out = self.relu(self.bn1(out))
            # A window as large as the map: the 8x8 average at 32 pixels, the whole map for larger small images.
            out = F.avg_pool2d(out, out.shape[-2:])
            out = out.view(-1, self.nChannels)
        return out


def WideResNet(arch: str, channel: int, num_classes: int, im_size, record_embedding: bool = False,
               no_grad: bool = False, pretrained: bool = False):
    """Return the WideResNet arch for images of this size: the ImageNet ones (WideResNet-50-2 and 101-2) for any
    size, and the CIFAR ones, with the ImageNet first layers and a warning beyond small images.
    """
    arch = arch.lower()
    if arch in ("wrn502", "wrn1012"):
        # The ImageNet WideResNets, with bottleneck blocks: their depth is not of the CIFAR form 6n + 4.
        net = WideResNetBottleneck(50 if arch == "wrn502" else 101, channel, num_classes, im_size)
    else:
        depth, width = {"wrn168": (16, 8), "wrn2810": (28, 10), "wrn282": (28, 2)}[arch]
        imagenet_stem = not is_small_image(im_size)
        if imagenet_stem:
            warnings.warn(f"WideResNet-{depth}-{width} is a CIFAR network: for {im_size[0]}x{im_size[1]} images it "
                          f"starts with the first layers of the ImageNet ResNets, a variant that no paper defines. "
                          f"wideresnet_50_2 and wideresnet_101_2 are the WideResNets designed for ImageNet.")
        net = WideResNet_32x32(depth, num_classes, channel, width, imagenet_stem=imagenet_stem)
    return net


class WideResNetBottleneck(nn.Module):
    """WideResNet-50-2 or 101-2 (Zagoruyko and Komodakis, BMVC 2016): ResNet-50 or 101 with bottlenecks twice as wide,
    torchvision's implementation with a stem fit to the input size.

    Small images (see stems.SMALL_IMAGE_SIZE) start with a 3x3 convolution of stride 1 and no max-pool, as CIFAR
    networks do; larger ones keep the ImageNet stem.
    """
    def __init__(self, depth: int, channel: int = 3, num_classes: int = 10, im_size=(32, 32)):
        """Build the network of this depth, 50 or 101, for images with this many channels and this size."""
        super().__init__()
        self.name = f'wideresnet_{depth}_2'
        network = {50: wide_resnet50_2, 101: wide_resnet101_2}[depth](num_classes=num_classes)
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

    def get_last_layer(self) -> nn.Module:
        """Return the classifier."""
        return self.network.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits of a batch."""
        return self.network.fc(self._pooled(x))


def WRN168(channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False,
           pretrained: bool = False):
    """Return a WideResNet-16-8."""
    return WideResNet("wrn168", channel, num_classes, im_size, record_embedding, no_grad, pretrained)


def WRN2810(channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False,
            pretrained: bool = False):
    """Return a WideResNet-28-10."""
    return WideResNet("wrn2810", channel, num_classes, im_size, record_embedding, no_grad, pretrained)


def WRN282(channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False,
           pretrained: bool = False):
    """Return a WideResNet-28-2."""
    return WideResNet('wrn282', channel, num_classes, im_size, record_embedding, no_grad, pretrained)


def WRN502(channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False,
           pretrained: bool = False):
    """Return a WideResNet-50-2."""
    return WideResNet("wrn502", channel, num_classes, im_size, record_embedding, no_grad, pretrained)


def WRN1012(channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False,
            pretrained: bool = False):
    """Return a WideResNet-101-2."""
    return WideResNet("wrn1012", channel, num_classes, im_size, record_embedding, no_grad, pretrained)
