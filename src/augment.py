import torch

from .models import reflect_pad

MAX_SHIFT = 8      # pixels in each direction, about 6% of a 128x128 image
NOISE_STD = 0.05   # standard deviation of the added noise, on the [0, 1] pixel scale


def augment_batch(images, generator, max_shift: int = MAX_SHIFT, noise_std: float = NOISE_STD):
    """Randomly shift each image and add Gaussian noise. Training only.

    images is float32 [N, 1, H, W] in [0, 1]. generator is a torch.Generator on
    the same device as images, so the same seed gives the same augmentations.
    Each image moves by a whole number of pixels, up to max_shift in each
    direction. Edges are reflected, so no black borders appear that the real
    test images don't have. Returns a new tensor of the same shape in [0, 1].
    """
    n, _, height, width = images.shape
    padded = reflect_pad(images, max_shift)
    offsets = torch.randint(
        0, 2 * max_shift + 1, (n, 2), generator=generator, device=images.device
    ).tolist()
    shifted = torch.stack([
        padded[i, :, top:top + height, left:left + width]
        for i, (top, left) in enumerate(offsets)
    ])
    noise = torch.randn(shifted.shape, generator=generator, device=images.device) * noise_std
    return (shifted + noise).clamp_(0.0, 1.0)
