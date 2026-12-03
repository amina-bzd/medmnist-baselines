import pytest
import torch

from medmnist_baselines.model import build_model, count_parameters


@pytest.mark.parametrize("in_channels,num_classes", [(1, 2), (3, 7)])
def test_output_shape_28(in_channels, num_classes):
    model = build_model("resnet18", in_channels, num_classes, size=28).eval()
    with torch.no_grad():
        out = model(torch.randn(4, in_channels, 28, 28))
    assert out.shape == (4, num_classes)


def test_small_input_stem():
    model = build_model("resnet18", 1, 2, size=28)
    assert model.conv1.kernel_size == (3, 3) and model.conv1.stride == (1, 1)
    assert isinstance(model.maxpool, torch.nn.Identity)


def test_large_input_keeps_imagenet_stem():
    model = build_model("resnet18", 1, 2, size=224)
    assert model.conv1.kernel_size == (7, 7) and model.conv1.stride == (2, 2)
    assert model.conv1.in_channels == 1


def test_resnet18_parameter_count():
    # ~11.2M for ResNet-18 with a 7-class head
    assert 11.0e6 < count_parameters(build_model("resnet18", 3, 7)) < 11.3e6


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("vgg16", 3, 7)
