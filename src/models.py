import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18

VARIANTS = ("plain", "blurpool", "blurinput")


def make_model(variant: str = "plain") -> nn.Module:
    """Build an untrained model mapping float32 [N, 1, H, W] to logits [N, 10].

    plain      ResNet-18 from scratch with a one-channel first layer.
    blurpool   The same network with every stride-2 step anti-aliased (BlurPool).
    blurinput  The plain network behind a fixed blur of the input image. The blur
               is BlurPool's filter without the downsampling, so comparing it with
               blurpool separates "blur inside the network" from "blur the picture".
    All three have exactly the same trainable parameters.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model variant {variant!r}. Expected one of {VARIANTS}.")

    model = resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(
        in_channels=1,
        out_channels=64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False,
    )
    if variant == "blurpool":
        return _antialias(model)
    if variant == "blurinput":
        return BlurredInput(model)
    return model


def reflect_pad(x, pad: int):
    """Reflect-pad the last two dimensions of x by pad pixels on every side.

    Gives the same result as F.pad(x, (pad,) * 4, mode="reflect"), but it is
    built from slicing, so its backward pass also works under
    torch.use_deterministic_algorithms(True) on CUDA. The built-in reflection
    padding has no deterministic backward on CUDA and would raise an error there.
    """
    if pad == 0:
        return x
    x = torch.cat([x[..., :, 1:pad + 1].flip(-1), x, x[..., :, -pad - 1:-1].flip(-1)], dim=-1)
    return torch.cat([x[..., 1:pad + 1, :].flip(-2), x, x[..., -pad - 1:-1, :].flip(-2)], dim=-2)


class BlurPool(nn.Module):
    """Blur and halve the spatial dimensions of float32 [N, C, H, W].

    Anti-aliased downsampling from Zhang, "Making Convolutional Networks
    Shift-Invariant Again" (ICML 2019). Each channel is blurred with a fixed
    3x3 binomial filter ([1, 2, 1] / 4 in each direction, reflected edges) and
    then every other pixel is kept. The filter is not learned, so BlurPool adds
    no trainable parameters. stride=1 blurs without downsampling.
    """

    def __init__(self, channels: int, stride: int = 2):
        super().__init__()
        self.channels = channels
        self.stride = stride
        taps = torch.tensor([1.0, 2.0, 1.0])
        kernel = torch.outer(taps, taps)
        kernel = kernel / kernel.sum()
        self.register_buffer(
            "kernel", kernel.expand(channels, 1, 3, 3).clone(), persistent=False
        )

    def forward(self, x):
        return F.conv2d(reflect_pad(x, 1), self.kernel, stride=self.stride, groups=self.channels)

    def extra_repr(self):
        return f"channels={self.channels}, stride={self.stride}"


class BlurredInput(nn.Module):
    """Blur each input image with BlurPool's filter (no downsampling), then run model.

    The blur is part of the model, so it happens in training and in every
    evaluation, and a saved model always knows to blur its own input.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.blur = BlurPool(1, stride=1)
        self.model = model

    def forward(self, x):
        return self.model(self.blur(x))


def _antialias(model: nn.Module) -> nn.Module:
    """Replace every stride-2 step in a torchvision ResNet-18 with an anti-aliased one.

    Follows Zhang (2019). The blur always comes after the nonlinearity and
    before the next layer, and every feature map keeps its original size.
      Stem:      conv1 (stride 2) + maxpool (3x3, stride 2) becomes
                 conv1 (stride 1) + BlurPool + maxpool (2x2, stride 1) + BlurPool.
      Blocks:    a stride-2 3x3 conv runs at stride 1, and BlurPool runs after
                 its ReLU, right before the block's second conv.
      Shortcuts: BlurPool runs before the 1x1 conv, which runs at stride 1.
    """
    model.conv1.stride = (1, 1)
    channels = model.conv1.out_channels
    model.maxpool = nn.Sequential(
        BlurPool(channels),
        nn.MaxPool2d(kernel_size=2, stride=1),
        BlurPool(channels),
    )
    for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
        for block in layer:
            if block.conv1.stride == (2, 2):
                block.conv1.stride = (1, 1)
                block.conv2 = nn.Sequential(BlurPool(block.conv1.out_channels), block.conv2)
            if block.downsample is not None and block.downsample[0].stride == (2, 2):
                shortcut = block.downsample[0]
                shortcut.stride = (1, 1)
                block.downsample[0] = nn.Sequential(BlurPool(shortcut.in_channels), shortcut)
    return model
