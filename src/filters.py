def lowpass(x, sigma: float):
    """Gaussian-blur float32 [N, 1, H, W] images in [0, 1] with sigma in pixels.

    Preserve shape, dtype, and range. Shared with Person 2.
    """
    raise NotImplementedError


def highpass(x, sigma: float):
    """Subtract lowpass(x, sigma) from x and keep signed values in [-1, 1].

    Use the same input, shape and dtype contract as lowpass.
    """
    raise NotImplementedError
