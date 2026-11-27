import torch


def load_sample(split: str, root: str) -> torch.utils.data.Dataset:
    """Load a split from png_images/decibel.

    Each sample is a float32 image [1, 128, 128] in [0, 1] and a label 0–9.
    """
    raise NotImplementedError
