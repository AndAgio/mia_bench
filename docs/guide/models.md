# Models

`--defender_model` sets the architecture of the target model, and `--attacker_model` that of the models the attacker
trains, such as its shadow models. Unset, both are {{default_tabular_model}} on the tabular datasets and
{{default_image_model}} on the image datasets. The image architectures:

```{include} ../_generated/architectures.md
```

The tabular datasets take `tabular_mlp`, an MLP with hidden layers of {{tabular_mlp_layers}}, and the image datasets
any other architecture (see [Datasets](datasets.md)). Every network is built for its dataset: its number of input
channels, of classes and, for most, its image size.

## Image sizes

Small images, up to {{small_image_size}} pixels a side (Fashion-MNIST, CIFAR-10 and -100, SVHN, CINIC-10, GTSRB, Tiny
ImageNet), keep their full resolution in the first layers, as in the CIFAR versions of these networks. ImageNet's
224×224 images go through the ImageNet versions, whose first layers reduce the resolution early: the networks adapted
from torchvision divide the side by 4 before their first stage. The ResNets keep the CIFAR first layers at every size,
which makes them costly at 224×224.

`wideresnet_50_2` and `wideresnet_101_2` are the WideResNets designed for ImageNet, built on ResNet-50 and
ResNet-101. The CIFAR WideResNets (16-8, 28-2 and 28-10) were designed for 32×32 images only. On larger images they
start with the first layers of the ImageNet ResNets: a 7×7 convolution of stride 2, batch normalization, ReLU and a
3×3 max-pooling of stride 2, which divide the side by 4 before the CIFAR stages, so that a 224×224 image reaches them
at 56×56. This is our choice, a variant that no paper defines, and building such a network prints a warning that says
so. For results comparable with the literature on ImageNet, use the ImageNet WideResNets.

ViT starts from ImageNet weights, which it downloads, and adapts its position embeddings to the image size.

## Features

Each model has `feature()`, which returns, without gradients, the features that its classifier reads: the pooled output
of the last convolutional stage, the class token's representation for ViT, the last hidden layer for the tabular MLP.
The neural attack with features (`neural_feat`, see [Neural attack](../attacks/neural.md)) reads them.

## Adding a model

1. Write the network in `src/models`, as a `torch.nn.Module` with `forward()`, which returns the logits, and
   `feature()`. A network adapted from torchvision can take its first layers from the image size with `is_small_image`
   and turn off its in-place operations with `no_inplace_relu`, both in `src/models/stems.py`: in-place operations
   break the per-sample gradients of differential privacy and the hooks that read features.
2. Build it by name in `get_model` and add the name to `ARCHITECTURES` (or `TABULAR_ARCHITECTURES`), in
   `src/models/__init__.py`, and to the choices of `--defender_model` and `--attacker_model` in
   `src/utils/settings.py`.
3. `tests/test_models.py` then checks it on every small image size, with its features.
