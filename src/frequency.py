import numpy as np


def radial_spectrum(images, window=True):
    """Return frequencies and one radial power curve per image [N, H, W]."""
    images = np.asarray(images, dtype=np.float64)
    if images.ndim != 3 or len(images) == 0 or min(images.shape[-2:]) < 4:
        raise ValueError("Expected a nonempty batch of images [N, H, W], H and W >= 4.")
    if not np.isfinite(images).all():
        raise ValueError("Images must contain finite values.")

    height, width = images.shape[-2:]
    centered = images - images.mean(axis=(1, 2), keepdims=True)
    # The window reduces the artificial edge where the FFT repeats the image.
    taper = np.outer(np.hanning(height), np.hanning(width)) if window else np.ones((height, width))
    fft = np.fft.fftshift(np.fft.fft2(centered * taper, norm="ortho"), axes=(-2, -1))
    power = np.abs(fft) ** 2 / np.mean(taper ** 2)

    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.hypot(fy[:, None], fx[None, :])
    bin_width = 1 / min(height, width)
    rings = np.floor(radius / bin_width).astype(int)
    # Skip DC and use complete rings below the axis Nyquist frequency.
    bins = np.arange(1, min(height, width) // 2)
    curves = np.stack([power[:, rings == ring].mean(axis=1) for ring in bins], axis=1)
    frequencies = (bins + 0.5) * bin_width
    return frequencies, curves


def class_average(values, labels):
    """Give each represented class equal weight, regardless of image count."""
    labels = np.asarray(labels)
    return np.stack([values[labels == label].mean(axis=0)
                     for label in np.unique(labels)]).mean(axis=0)
