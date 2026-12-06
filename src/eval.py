"""
Evaluation metrics and the shared result format (owner: Person 3).

Every training run writes one results/{run}.json through save_results, and
scripts/make_tables.py reads those files. All accuracies are percentages
in [0, 100].
"""

import json
from pathlib import Path

import numpy as np
import torch

NUM_CLASSES = 10


def run_name(model, frac, seed, tag=None):
    """Shared name for W&B runs, checkpoints and result files."""
    name = f"{model}_f{frac}_s{seed}"
    return f"{name}_{tag}" if tag else name


def compute_metrics(labels, preds, num_classes=NUM_CLASSES):
    """
    Accuracy, per-class accuracy and confusion matrix.

    confusion_matrix[t][p] counts samples of true class t predicted as p.
    A class with no samples gets per-class accuracy None.
    """
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    if labels.ndim != 1 or labels.shape != preds.shape or labels.size == 0:
        raise ValueError("labels and preds must be non-empty 1-D, same length")
    for values in (labels, preds):
        if values.min() < 0 or values.max() >= num_classes:
            raise ValueError(f"class ids must be in [0, {num_classes - 1}]")

    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (labels, preds), 1)

    totals = matrix.sum(axis=1)
    per_class = [
        100.0 * int(matrix[c, c]) / int(totals[c]) if totals[c] else None
        for c in range(num_classes)
    ]
    return {
        "accuracy": 100.0 * int(np.trace(matrix)) / labels.size,
        "per_class_acc": per_class,
        "confusion_matrix": matrix.tolist(),
    }


@torch.no_grad()
def evaluate(model, loader, device="cpu", num_classes=NUM_CLASSES):
    """Run the model over a loader and return compute_metrics(...)."""
    was_training = model.training
    model.to(device)
    model.eval()
    labels, preds = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        preds.append(logits.argmax(dim=1).cpu())
        labels.append(targets)
    # Restore the mode, so calling this inside a training loop is safe.
    model.train(was_training)
    return compute_metrics(
        torch.cat(labels).numpy(), torch.cat(preds).numpy(), num_classes
    )


def save_results(*, model, frac, seed, val_acc, test_metrics, num_params,
                 epochs, train_time_sec, config, tag=None,
                 results_dir="results", overwrite=False):
    """
    Write results/{run}.json and return its path.

    val_acc:      validation accuracy (%) of the selected checkpoint.
    test_metrics: dict returned by evaluate() on the test set.
    config:       the configuration actually used (JSON serialisable).
    tag:          required for ablations, e.g. "augbasic" or "patch8".
    An existing file is never replaced unless overwrite=True.
    """
    if not 0 <= val_acc <= 100:
        raise ValueError(f"val_acc must be a percentage, got {val_acc}")
    if tag is not None and not (tag.isascii() and tag.isalnum()):
        raise ValueError(f"tag must be letters and digits only, got {tag!r}")

    run = run_name(model, frac, seed, tag)
    record = {
        "run": run,
        "model": model,
        "frac": int(frac),
        "seed": int(seed),
        "tag": tag,
        "val_acc": float(val_acc),
        "test_acc": float(test_metrics["accuracy"]),
        "per_class_acc": test_metrics["per_class_acc"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "num_params": int(num_params),
        "epochs": int(epochs),
        "train_time_sec": float(train_time_sec),
        "config": config,
    }
    # Serialise first: a bad config must not leave a half-written file.
    text = json.dumps(record, indent=2, allow_nan=False)

    path = Path(results_dir) / f"{run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w" if overwrite else "x", encoding="utf-8") as file:
        file.write(text)
    return path
