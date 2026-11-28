import torch


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Augment a float32 [N, 1, H, W] batch in [0, 1], preserving its format."""
    raise NotImplementedError
