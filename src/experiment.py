from datetime import date
from pathlib import Path

import numpy as np
import torch

from .logging_utils import log_run
from .models import make_model
from .train import EPOCHS, LR, evaluate, set_seed, train


def run_experiment(variant, augment, seed, train_set, sim17, real17, csv_path, save_dir,
                   input_filter=None, filter_name="", role="P1", notes=""):
    """Train one run, evaluate both 17-degree test sets, log it, and save artifacts."""
    csv_path = Path(csv_path)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if input_filter is not None and not filter_name:
        filter_name = getattr(input_filter, "__name__", "filter")

    run_id = f"{variant}-aug{int(augment)}-s{seed}"
    if input_filter is not None:
        run_id = f"{run_id}-{filter_name}"

    set_seed(seed)
    model = make_model(variant)
    model = train(model, train_set, augment=augment, seed=seed, input_filter=input_filter)

    acc_sim17, sim17_preds, sim17_labels = evaluate(model, sim17, input_filter=input_filter)
    acc_real17, real17_preds, real17_labels = evaluate(model, real17, input_filter=input_filter)
    gap = acc_sim17 - acc_real17

    log_run(
        csv_path,
        version=variant,
        augment=int(augment),
        seed=seed,
        acc_sim17=acc_sim17,
        acc_real17=acc_real17,
        epoch=EPOCHS,
        lr=LR,
    )

    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, save_dir / f"{run_id}.pt")
    np.savez(
        save_dir / f"{run_id}.npz",
        sim17_preds=sim17_preds,
        sim17_labels=sim17_labels,
        real17_preds=real17_preds,
        real17_labels=real17_labels,
        train_losses=np.asarray(getattr(model, "train_losses", []), dtype=float),
    )

    return {"run_id": run_id, "acc_sim17": acc_sim17, "acc_real17": acc_real17, "gap": gap}
