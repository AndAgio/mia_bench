"""ResNet-18 to 152 (He et al., CVPR 2016), in the CIFAR form, for images of any size."""
import torch
import torch.nn as nn
from torch.autograd import Variable

class BasicBlock(nn.Module):
    """Basic Block for resnet 18 and resnet 34

    """

    #BasicBlock and BottleNeck block
    #have different output size
    #we use class attribute expansion
    #to distinct
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        """Build the block, from in_channels to out_channels, with the given stride."""
        super().__init__()

        #residual function
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels * BasicBlock.expansion, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * BasicBlock.expansion)
        )

        #shortcut
        self.shortcut = nn.Sequential()

        #the shortcut output dimension is not the same with residual function
        #use 1*1 convolution to match the dimension
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion)
            )

    def forward(self, x):
        """Return the output of the module."""
        return nn.ReLU(inplace=False)(self.residual_function(x) + self.shortcut(x))

class Bottleneck(nn.Module):
    """Residual block for resnet over 50 layers

    """
    expansion = 4
    def __init__(self, in_channels, out_channels, stride=1):
        """Build the block, from in_channels to out_channels times 4, with the given stride."""
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, stride=stride, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels * Bottleneck.expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels * Bottleneck.expansion),
        )

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels * Bottleneck.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * Bottleneck.expansion, stride=stride, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels * Bottleneck.expansion)
            )

    def forward(self, x):
        """Return the output of the module."""
        return nn.ReLU(inplace=False)(self.residual_function(x) + self.shortcut(x))

class ResNet(nn.Module):

    """A ResNet in the CIFAR form: a 3x3 first convolution of stride 1 and no max-pool, whatever the image size,
    then four stages and a global average pooling.
    """
    def __init__(self, block, num_block, channel=3, num_classes=100):
        """Build the network of these blocks, with num_block blocks in each of the four stages."""
        super().__init__()
        blk = block(1,1)
        if type(blk) is BasicBlock:
            if num_block == [2,2,2,2]:
                self.name = "resnet18"
            elif num_block == [3,4,6,3]:
                self.name = "resnet34"
            else:
                raise ValueError('Wrong config for ResNet!')
        elif type(blk) is Bottleneck:
            if num_block == [3,4,6,3]:
                self.name = "resnet50"
            elif num_block == [3,4,23,3]:
                self.name = "resnet101"
            elif num_block == [3,8,36,3]:
                self.name = "resnet152"
            else:
                raise ValueError('Wrong config for ResNet!')
        else:
            print(type(blk))
            raise ValueError('Could not understand type of block...')

        self.in_channels = 64

        self.conv1 = nn.Sequential(
            nn.Conv2d(channel, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False))
        #we use a different inputsize than the original paper
        #so conv2_x's stride is 1
        self.conv2_x = self._make_layer(block, 64, num_block[0], 1)
        self.conv3_x = self._make_layer(block, 128, num_block[1], 2)
        self.conv4_x = self._make_layer(block, 256, num_block[2], 2)
        self.conv5_x = self._make_layer(block, 512, num_block[3], 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """make resnet layers(by layer i didnt mean this 'layer' was the
        same as a neuron netowork layer, ex. conv layer), one layer may
        contain more than one residual block

        Args:
            block: block type, basic block or bottle neck block
            out_channels: output depth channel number of this layer
            num_blocks: how many blocks per layer
            stride: the stride of the first block of this layer

        Return:
            return a resnet layer
        """

        # we have num_block blocks per layer, the first block
        # could be 1 or 2, other blocks would always be 1
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x):
        """Return the logits of a batch."""
        output = self.conv1(x)
        output = self.conv2_x(output)
        output = self.conv3_x(output)
        output = self.conv4_x(output)
        output = self.conv5_x(output)
        output = self.avg_pool(output)
        # Poisson sampling in DP-SGD can produce an empty batch. Flatten the
        # known feature dimensions without inferring an ambiguous [0, -1].
        output = output.flatten(1)
        output = self.fc(output)

        return output

    def feature(self, x):
        """Return the pooled features that the classifier reads, without gradients."""
        with torch.no_grad():
            output = self.conv1(x)
            output = self.conv2_x(output)
            output = self.conv3_x(output)
            output = self.conv4_x(output)
            output = self.conv5_x(output)
            output = self.avg_pool(output)
            output = output.flatten(1)
        return output


def ResNet18(channel=3, num_classes=10):
    """Return a ResNet-18."""
    return ResNet(BasicBlock, [2,2,2,2], channel, num_classes)

def ResNet34(channel=3, num_classes=10):
    """Return a ResNet-34."""
    return ResNet(BasicBlock, [3,4,6,3], channel, num_classes)

def ResNet50(channel=3, num_classes=10):
    """Return a ResNet-50."""
    return ResNet(Bottleneck, [3,4,6,3], channel, num_classes)

def ResNet101(channel=3, num_classes=10):
    """Return a ResNet-101."""
    return ResNet(Bottleneck, [3,4,23,3], channel, num_classes)

def ResNet152(channel=3, num_classes=10):
    """Return a ResNet-152."""
    return ResNet(Bottleneck, [3,8,36,3], channel, num_classes)

def test_resnet():
    """Print the output shape of a ResNet-50 on one CIFAR image, a check by hand."""
    net = ResNet50()
    y = net(Variable(torch.randn(1,3,32,32)))
    print(y.size())

# test_resnet()
