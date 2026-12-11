"""VGG-11 to 19 (Simonyan and Zisserman, ICLR 2015), for small images and for 224x224 ones."""
import torch
import torch.nn as nn
from torch import set_grad_enabled, flatten, Tensor
import torch.nn.functional as F
from .utils import EmbeddingRecorder
from .stems import is_small_image
from torchvision.models import vgg

# Acknowledgement to
# https://github.com/kuangliu/pytorch-cifar,
# https://github.com/BIGBALLON/CIFAR-ZOO,

cfg_vgg = {
    'vgg11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'vgg13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'vgg16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'vgg19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}


class VGG_32x32(nn.Module):
    """VGG for small images (up to stems.SMALL_IMAGE_SIZE pixels a side): the convolutional stages, a global
    average pooling and a linear classifier.
    """
    def __init__(self, vgg_name, channel, num_classes, record_embedding=False, no_grad=False):
        """Build the network vgg_name for images with this many channels, with num_classes outputs."""
        super(VGG_32x32, self).__init__()
        self.name = vgg_name
        self.channel = channel
        self.features = self._make_layers(cfg_vgg[vgg_name])
        self.classifier = nn.Linear(512 if vgg_name != 'VGGS' else 128, num_classes)

        self.embedding_recorder = EmbeddingRecorder(record_embedding)
        self.no_grad = no_grad

    def forward(self, x):
        """Return the logits of a batch."""
        with set_grad_enabled(not self.no_grad):
            x = self.features(x)
            # A 1x1 map at 28 and 32 pixels; larger small images leave more to average.
            x = F.adaptive_avg_pool2d(x, 1)
            x = x.view(x.size(0), -1)
            x = self.embedding_recorder(x)
            x = self.classifier(x)
        return x
    
    def feature(self, x):
        """Return the pooled features that the classifier reads, without gradients."""
        with torch.no_grad():
            x = self.features(x)
            x = F.adaptive_avg_pool2d(x, 1)
            x = x.view(x.size(0), -1)
        return x

    def get_last_layer(self):
        """Return the classifier."""
        return self.classifier

    def _make_layers(self, cfg):
        """Return the convolutional stages of a configuration of cfg_vgg."""
        layers = []
        in_channels = self.channel
        for ic, x in enumerate(cfg):
            if x == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layers += [nn.Conv2d(in_channels, x, kernel_size=3, padding=3 if self.channel == 1 and ic == 0 else 1),
                            nn.BatchNorm2d(x),
                            nn.ReLU(inplace=False)]
                in_channels = x
        layers += [nn.AvgPool2d(kernel_size=1, stride=1)]
        return nn.Sequential(*layers)


class VGG_224x224(vgg.VGG):
    """VGG for 224x224 images: torchvision's network, with its three fully connected layers."""
    def __init__(self, vgg_name: str, channel: int, num_classes: int, record_embedding: bool = False,
                 no_grad: bool = False, **kwargs):
        """Build the network vgg_name for images with this many channels, with num_classes outputs."""
        features = vgg.make_layers(cfg_vgg[vgg_name], True)
        super(VGG_224x224, self).__init__(features, num_classes, **kwargs)
        self.name = vgg_name
        self.embedding_recorder = EmbeddingRecorder(record_embedding)
        if channel != 3:
            self.features[0] = nn.Conv2d(channel, 64, kernel_size=3, padding=1)
        self.fc = self.classifier[-1]
        self.classifier[-1] = self.embedding_recorder
        self.classifier.add_module("fc", self.fc)

        self.no_grad = no_grad

    def get_last_layer(self):
        """Return the classifier."""
        return self.fc

    def forward(self, x: Tensor) -> Tensor:
        """Return the logits of a batch."""
        with set_grad_enabled(not self.no_grad):
            x = self.features(x)
            x = self.avgpool(x)
            x = flatten(x, 1)
            x = self.classifier(x)
            return x
    
    def feature(self, x):
        """Return the pooled convolutional features, which the fully connected layers read, without gradients."""
        with torch.no_grad():
            x = self.features(x)
            x = self.avgpool(x)
            x = flatten(x, 1)
        return x


def VGG(arch: str, channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False,
        pretrained: bool = False):
    """Return the VGG arch for images of this size: the small-image network up to stems.SMALL_IMAGE_SIZE pixels
    a side, torchvision's for 224x224 (with ImageNet weights if pretrained).
    """
    arch = arch.lower()
    if pretrained:
        if im_size[0] != 224 or im_size[1] != 224:
            raise NotImplementedError("torchvison pretrained models only accept inputs with size of 224*224")
        net = VGG_224x224(vgg_name=arch, channel=3, num_classes=1000,
                        record_embedding=record_embedding, no_grad=no_grad)

        from torch.hub import load_state_dict_from_url
        state_dict = load_state_dict_from_url(vgg.model_urls[arch], progress=True)
        net.load_state_dict(state_dict)

        if channel != 3:
            net.features[0] = nn.Conv2d(channel, 64, kernel_size=3, padding=1)

        if num_classes != 1000:
            net.fc = nn.Linear(4096, num_classes)
            net.classifier[-1] = net.fc

    elif is_small_image(im_size):
        net = VGG_32x32(arch, channel, num_classes=num_classes, record_embedding=record_embedding, no_grad=no_grad)
    elif im_size[0] == 224 and im_size[1] == 224:
        net = VGG_224x224(vgg_name=arch, channel=channel, num_classes=num_classes,
                        record_embedding=record_embedding, no_grad=no_grad)
    else:
        raise NotImplementedError(f"VGG takes images of at most 64 pixels a side, or of 224x224, not "
                                  f"{tuple(im_size)}.")
    return net


def VGG11(channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False, pretrained: bool = False):
    """Return a VGG-11 for images of this size."""
    return VGG("vgg11", channel, num_classes, im_size, record_embedding, no_grad, pretrained)


def VGG13(channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False, pretrained: bool = False):
    """Return a VGG-13 for images of this size."""
    return VGG('vgg13', channel, num_classes, im_size, record_embedding, no_grad, pretrained)


def VGG16(channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False, pretrained: bool = False):
    """Return a VGG-16 for images of this size."""
    return VGG('vgg16', channel, num_classes, im_size, record_embedding, no_grad, pretrained)


def VGG19(channel: int, num_classes: int, im_size, record_embedding: bool = False, no_grad: bool = False, pretrained: bool = False):
    """Return a VGG-19 for images of this size."""
    return VGG('vgg19', channel, num_classes, im_size, record_embedding, no_grad, pretrained)
