from torch import nn
from torchvision.models import resnet18


def make_model(variant: str = "plain") -> nn.Module:
    """Build an untrained model mapping float32 [N, 1, H, W] to logits [N, 10]."""
    if variant == "blurpool":
        raise NotImplementedError("The BlurPool variant is owned by Person 2.")
    if variant != "plain":
        raise ValueError(f"Unknown model variant {variant!r}. Expected 'plain' or 'blurpool'.")

    model = resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(
        in_channels=1,
        out_channels=64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False,
    )
    return model


class BlurPool(nn.Module):
    """Blur and halve the spatial dimensions of float32 [N, C, H, W]."""

    def forward(self, x):
        raise NotImplementedError
