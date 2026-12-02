import math

import torch
from torchvision.transforms.functional import gaussian_blur


def lowpass(x, sigma: float):
    """Gaussian blur of float32 [N, 1, H, W] images. Sigma is in pixels."""
    if x.ndim != 4 or x.shape[1] != 1 or x.dtype != torch.float32:
        raise ValueError("Expected float32 images with shape [N, 1, H, W].")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative.")
    if sigma == 0:
        return x.clone()

    radius = math.ceil(3 * sigma)
    if radius >= min(x.shape[-2:]):
        raise ValueError("Filter radius must be smaller than the image dimensions.")
    # torchvision uses reflected padding, avoiding a dark border around the image.
    return gaussian_blur(x, kernel_size=2 * radius + 1, sigma=sigma)


def highpass(x, sigma: float):
    """Keep the signed detail removed by lowpass, without clipping or rescaling."""
    return x - lowpass(x, sigma)
