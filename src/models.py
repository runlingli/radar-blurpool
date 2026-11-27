from torch import nn


def make_model(variant: str = "plain") -> nn.Module:
    """Build an untrained model mapping float32 [N, 1, H, W] to logits [N, 10]."""
    raise NotImplementedError


class BlurPool(nn.Module):
    """Blur and halve the spatial dimensions of float32 [N, C, H, W]."""

    def forward(self, x):
        raise NotImplementedError
