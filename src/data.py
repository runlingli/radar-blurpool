import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import TensorDataset

CLASSES = ['2s1', 'bmp2', 'btr70', 'm1', 'm2', 'm35', 'm548', 'm60', 't72', 'zsu23']

_SPLITS = {
    "sim_train": ("synth", {14, 15, 16}),
    "sim_17": ("synth", {17}),
    "real_17": ("real", {17}),
}
_ELEVATION = re.compile(r"(?:^|_)elevDeg_(\d+)(?:_|\.)")


def load_sample(split: str, root: str) -> torch.utils.data.Dataset:
    """Load a split from png_images/decibel.

    Return sorted float32 images [N, 1, 128, 128] in [0, 1] and int64
    labels [N] indexed by CLASSES in a TensorDataset.
    """
    if split not in _SPLITS:
        raise ValueError(f"Unknown split {split!r}. Expected one of {tuple(_SPLITS)}.")

    domain, elevations = _SPLITS[split]
    domain_dir = Path(root) / domain
    if not domain_dir.is_dir():
        raise FileNotFoundError(f"Expected SAMPLE decibel domain directory: {domain_dir}")

    images = []
    labels = []
    for path in sorted(domain_dir.glob("*/*.png")):
        match = _ELEVATION.search(path.name)
        if match is None:
            raise ValueError(f"Missing elevation in SAMPLE filename: {path}")
        if int(match.group(1)) not in elevations:
            continue

        label = CLASSES.index(path.parent.name)
        with Image.open(path) as image:
            if image.mode != "L" or image.size != (128, 128):
                raise ValueError(
                    f"Expected a 128×128 mode L PNG at {path}, "
                    f"got size {image.size} and mode {image.mode!r}."
                )
            pixels = np.array(image, dtype=np.float32)
        images.append(torch.from_numpy(pixels).div_(255))
        labels.append(label)

    if not images:
        raise ValueError(f"No matching PNGs for split {split!r} under {domain_dir}.")

    return TensorDataset(torch.stack(images).unsqueeze(1), torch.tensor(labels, dtype=torch.long))
