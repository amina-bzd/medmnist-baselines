"""ResNet models adapted to small medical images."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import resnet18, resnet50


def build_model(name: str, in_channels: int, num_classes: int, size: int = 28) -> nn.Module:
    """ResNet-18/50 from torchvision, trained from scratch.

    For 28x28 inputs the stem is changed the usual way for tiny images (as in
    CIFAR ResNets and the MedMNIST code): a 3x3 stride-1 first convolution and no
    max-pooling, so the feature maps are not shrunk to nothing.
    """
    builders = {"resnet18": resnet18, "resnet50": resnet50}
    if name not in builders:
        raise ValueError(f"Unknown model {name!r}")
    net = builders[name](weights=None, num_classes=num_classes)
    if size <= 32:
        net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
    elif in_channels != 3:
        net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    return net


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
