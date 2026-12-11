"""The architectures: every input shape and features (the torchvision ones and PreActResNet-18 also at 224 pixels
and without in-place ops), the WideResNets' sizes, the tabular MLP's features and unknown names."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import ARCHITECTURES, get_model


class Quiet:
    """A logger that prints nothing."""
    def print_it(self, *args, **kwargs):
        pass


NEW_ARCHITECTURES = ['densenet121', 'resnext50', 'shufflenet_v2', 'preact_resnet18', 'efficientnet_b0',
                     'regnety_400mf', 'convnext_tiny', 'mobilenet_v2']
# FashionMNIST, CIFAR, Tiny ImageNet and ImageNet inputs.
SHAPES = [(1, (28, 28)), (3, (32, 32)), (3, (64, 64)), (3, (224, 224))]


class NewArchitectureTests(unittest.TestCase):
    def test_every_new_architecture_is_listed(self):
        self.assertTrue(set(NEW_ARCHITECTURES) <= set(ARCHITECTURES))

    def test_each_runs_on_every_dataset_shape_with_its_features(self):
        for name in NEW_ARCHITECTURES:
            for channels, size in SHAPES:
                with self.subTest(architecture=name, channels=channels, size=size):
                    model = get_model(name, im_channels=channels, num_classes=7, im_size=size, logger=Quiet()).eval()
                    x = torch.randn(1, channels, *size)
                    with torch.no_grad():
                        logits, features = model(x), model.feature(x)
                    self.assertEqual(logits.shape, (1, 7))
                    self.assertEqual(features.dim(), 2)

    def test_small_images_keep_their_resolution_in_the_stem(self):
        for name in NEW_ARCHITECTURES:
            with self.subTest(architecture=name):
                model = get_model(name, im_channels=3, num_classes=10, im_size=(32, 32), logger=Quiet())
                first = next(m for m in model.modules() if isinstance(m, torch.nn.Conv2d))
                self.assertEqual(first.stride, (1, 1))
                big = get_model(name, im_channels=3, num_classes=10, im_size=(224, 224), logger=Quiet())
                first = next(m for m in big.modules() if isinstance(m, torch.nn.Conv2d))
                self.assertGreater(first.stride[0], 1)

    def test_no_module_computes_in_place(self):
        for name in NEW_ARCHITECTURES:
            with self.subTest(architecture=name):
                model = get_model(name, im_channels=3, num_classes=10, im_size=(32, 32), logger=Quiet())
                self.assertFalse([m for m in model.modules() if getattr(m, 'inplace', False)])


# Every architecture takes the small images.
SMALL_SHAPES = [(1, (28, 28)), (3, (32, 32)), (3, (64, 64))]
CIFAR_WIDERESNETS = ['wideresnet_16_8', 'wideresnet_28_2', 'wideresnet_28_10']


class EveryArchitectureTests(unittest.TestCase):
    def test_each_runs_on_the_small_images_with_its_features(self):
        for name in ARCHITECTURES:
            for channels, size in SMALL_SHAPES:
                with self.subTest(architecture=name, channels=channels, size=size):
                    model = get_model(name, im_channels=channels, num_classes=7, im_size=size, logger=Quiet()).eval()
                    x = torch.randn(1, channels, *size)
                    with torch.no_grad():
                        logits, features = model(x), model.feature(x)
                    self.assertEqual(logits.shape, (1, 7))
                    self.assertEqual(features.dim(), 2)

    def test_the_imagenet_wideresnets_take_imagenet_images(self):
        for name in ('wideresnet_50_2', 'wideresnet_101_2'):
            with self.subTest(architecture=name):
                model = get_model(name, im_channels=3, num_classes=7, im_size=(224, 224), logger=Quiet()).eval()
                with torch.no_grad():
                    self.assertEqual(model(torch.randn(1, 3, 224, 224)).shape, (1, 7))

    def test_the_cifar_wideresnets_take_imagenet_images_with_a_warning(self):
        for name in CIFAR_WIDERESNETS:
            with self.subTest(architecture=name):
                with self.assertWarnsRegex(UserWarning, 'no paper defines'):
                    model = get_model(name, im_channels=3, num_classes=7, im_size=(224, 224), logger=Quiet()).eval()
                # The ImageNet first layers divide the side by 4 before the CIFAR stages.
                self.assertEqual(model.conv1[0].stride, (2, 2))
                with torch.no_grad():
                    self.assertEqual(model(torch.randn(1, 3, 224, 224)).shape, (1, 7))

    def test_the_tabular_mlp_has_features(self):
        model = get_model('tabular_mlp', im_channels=12, num_classes=3, im_size=None, logger=Quiet()).eval()
        x = torch.randn(4, 12)
        self.assertEqual(model(x).shape, (4, 3))
        self.assertEqual(model.feature(x).shape, (4, 256))
        self.assertIs(model.get_last_layer(), model.classifier)

    def test_an_unknown_architecture_is_refused_with_the_choices(self):
        with self.assertRaisesRegex(ValueError, 'resnet18'):
            get_model('resnet19', logger=Quiet())


if __name__ == '__main__':
    unittest.main()
