import numpy as np
from torch import nn

EPOCHS = None
LR = None
BATCH_SIZE = None


def set_seed(seed: int) -> None:
    """Seed torch, NumPy, and random with an integer in [0, 2**32 - 1]."""
    raise NotImplementedError


def train(model, train_set, augment: bool = False, seed: int = 0, input_filter=None) -> nn.Module:
    """Return the final model.

    Samples contain float32 images [1, H, W] in [0, 1] and int64 labels 0–9.
    input_filter preserves batch shape and dtype and may return signed values.
    """
    raise NotImplementedError


def evaluate(model, test_set, input_filter=None) -> tuple[float, np.ndarray, np.ndarray]:
    """Return fractional accuracy and int64 predictions and labels in dataset order."""
    raise NotImplementedError
