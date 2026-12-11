"""The benchmark's architectures, built by name for a dataset's inputs and classes."""
from .resnet import ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
from .vgg import VGG11, VGG13, VGG16, VGG19
from .mobilenetv3 import MobileNetV3Small, MobileNetV3Large
from .wideresnet import WRN168, WRN282, WRN2810, WRN502, WRN1012
from .inceptionv3 import InceptionV3
from .vit import ViT
from .densenet import DenseNet121
from .resnext import ResNeXt50
from .shufflenetv2 import ShuffleNetV2
from .preact_resnet import PreActResNet18
from .efficientnet import EfficientNetB0
from .regnet import RegNetY400MF
from .convnext import ConvNeXtTiny
from .mobilenetv2 import MobileNetV2
from .tabular_mlp import TabularMLP
from typing import Tuple


def get_model(model_name: str, im_channels: int = 3, num_classes: int = 10, im_size: Tuple[int, ...] = (32,32), logger: callable = None):
    """Return the architecture model_name built for inputs of im_channels channels (the number of features for
    the tabular MLP) and size im_size, with num_classes outputs; an unknown name raises a ValueError.
    """
    printer_func = print if logger is None else logger.print_it
    printer_func('Setting up model "{}"...'.format(model_name))
    # Setup model
    if model_name == 'resnet18':
        model = ResNet18(channel=im_channels, num_classes=num_classes)
    elif model_name == 'resnet34':
        model = ResNet34(channel=im_channels, num_classes=num_classes)
    elif model_name == 'resnet50':
        model = ResNet50(channel=im_channels, num_classes=num_classes)
    elif model_name == 'resnet101':
        model = ResNet101(channel=im_channels, num_classes=num_classes)
    elif model_name == 'resnet152':
        model = ResNet152(channel=im_channels, num_classes=num_classes)
    elif model_name == 'wideresnet_16_8':
        model = WRN168(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'wideresnet_28_2':
        model = WRN282(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'wideresnet_28_10':
        model = WRN2810(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'wideresnet_50_2':
        model = WRN502(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'wideresnet_101_2':
        model = WRN1012(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'vgg11':
        model = VGG11(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'vgg13':
        model = VGG13(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'vgg16':
        model = VGG16(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'vgg19':
        model = VGG19(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'mobile_small':
        model = MobileNetV3Small(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'mobile_large':
        model = MobileNetV3Large(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'inception_v3':
        model = InceptionV3(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'densenet121':
        model = DenseNet121(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'resnext50':
        model = ResNeXt50(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'shufflenet_v2':
        model = ShuffleNetV2(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'preact_resnet18':
        model = PreActResNet18(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'efficientnet_b0':
        model = EfficientNetB0(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'regnety_400mf':
        model = RegNetY400MF(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'convnext_tiny':
        model = ConvNeXtTiny(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'mobilenet_v2':
        model = MobileNetV2(channel=im_channels, num_classes=num_classes, im_size=im_size)
    elif model_name == 'vit':
        model = ViT(pretrained=True, in_channels=im_channels, num_classes=num_classes, image_size=im_size)
    elif model_name == 'tabular_mlp':
        model = TabularMLP(input_dim=im_channels, num_classes=num_classes, hidden_dims=[1024, 512, 256])
    else:
        raise ValueError(f'Unknown model "{model_name}": choose among '
                         f'{", ".join(ARCHITECTURES + TABULAR_ARCHITECTURES)}.')
    return model


ARCHITECTURES = ['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152',
                    'wideresnet_16_8', 'wideresnet_28_2', 'wideresnet_28_10', 'wideresnet_50_2', 'wideresnet_101_2',
                    'vgg11', 'vgg13', 'vgg16', 'vgg19',
                    'mobile_small', 'mobile_large',
                    'inception_v3',
                    'densenet121', 'resnext50', 'shufflenet_v2', 'preact_resnet18',
                    'efficientnet_b0', 'regnety_400mf', 'convnext_tiny', 'mobilenet_v2',
                    'vit']

TABULAR_ARCHITECTURES = ['tabular_mlp']