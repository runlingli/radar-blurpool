import os
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .augment import augment_batch

EPOCHS = 30
LR = 1e-3
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4


def set_seed(seed: int) -> None:
    """Seed torch, NumPy, and random with an integer in [0, 2**32 - 1]."""
    # Set CUBLAS_WORKSPACE_CONFIG before CUDA initializes cuBLAS.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def train(model, train_set, augment: bool = False, seed: int = 0, input_filter=None) -> nn.Module:
    """Return the final model. Seed before creating it to reproduce weights.

    Samples contain float32 images [1, H, W] in [0, 1] and int64 labels 0–9.
    input_filter preserves batch shape and dtype and may return signed values.
    augment=True randomly shifts each training image and adds noise
    (src/augment.py) before input_filter runs. Evaluation is never augmented.
    """
    set_seed(seed)

    loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    # A separate generator for augmentation keeps the batch order identical to
    # the matching augment=False run with the same seed.
    aug_generator = torch.Generator(device=device).manual_seed(seed) if augment else None
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    model.train_losses = []
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if augment:
                images = augment_batch(images, aug_generator)
            if input_filter is not None:
                images = input_filter(images)

            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        scheduler.step()
        epoch_loss = total_loss / len(train_set)
        model.train_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{EPOCHS} - train loss: {epoch_loss:.6f}")

    return model


def evaluate(model, test_set, input_filter=None) -> tuple[float, np.ndarray, np.ndarray]:
    """Return fractional accuracy and int64 predictions and labels in dataset order."""
    if len(test_set) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    device = next(model.parameters()).device
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            if input_filter is not None:
                images = input_filter(images)
            predictions.append(model(images).argmax(dim=1).cpu())
            targets.append(labels)

    preds = torch.cat(predictions).numpy()
    labels = torch.cat(targets).numpy()
    return float(np.mean(preds == labels)), preds, labels
