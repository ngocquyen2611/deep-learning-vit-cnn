"""
Error-analysis utilities: confusion matrix, top-error pairs, sample grid.

Owner: Người 1

Public API
----------
compute_predictions    – run model on a DataLoader, return preds + probs.
plot_confusion_matrix  – plot & save a confusion matrix.
analyze_top_errors     – find the k most-confused class pairs.
save_error_samples     – save a grid of misclassified images.
generate_error_report  – JSON report of per-class accuracy & top errors.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


# ------------------------------------------------------------------ #
#  Prediction collection                                               #
# ------------------------------------------------------------------ #

def compute_predictions(model, dataloader, device="cpu"):
    """
    Collect predictions, true labels, and softmax probabilities.

    Returns:
        all_preds  – np.ndarray (N,)
        all_labels – np.ndarray (N,)
        all_probs  – np.ndarray (N, C)
    """
    model.eval()
    model.to(device)

    preds_list, labels_list, probs_list = [], [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds_list.append(logits.argmax(1).cpu().numpy())
            labels_list.append(labels.numpy())
            probs_list.append(probs.cpu().numpy())

    return (
        np.concatenate(preds_list),
        np.concatenate(labels_list),
        np.concatenate(probs_list),
    )


# ------------------------------------------------------------------ #
#  Confusion matrix                                                    #
# ------------------------------------------------------------------ #

def plot_confusion_matrix(
    all_labels,
    all_preds,
    class_names=None,
    normalize=True,
    save_path=None,
):
    """
    Plot (and optionally save) a confusion matrix.

    Args:
        all_labels:  (N,) true labels.
        all_preds:   (N,) predicted labels.
        class_names: list of class names (default CIFAR-10).
        normalize:   if True, show row-wise percentages.
        save_path:   path string to save figure.

    Returns:
        cm – raw confusion matrix, np.ndarray (C, C).
    """
    if class_names is None:
        class_names = CIFAR10_CLASSES
    C = len(class_names)

    cm = np.zeros((C, C), dtype=np.int64)
    for t, p in zip(all_labels, all_preds):
        cm[t, p] += 1

    display = cm.astype(float) / (cm.sum(1, keepdims=True) + 1e-9) * 100 if normalize else cm
    fmt = ".1f" if normalize else "d"

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(display, cmap="Blues")

    ax.set(
        xticks=range(C), yticks=range(C),
        xlabel="Predicted", ylabel="True",
        title="Confusion matrix" + (" (%)" if normalize else ""),
    )
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    thresh = display.max() / 2
    for i in range(C):
        for j in range(C):
            v = display[i, j]
            ax.text(
                j, i, f"{v:{fmt}}", ha="center", va="center",
                color="white" if v > thresh else "black", fontsize=8,
            )

    plt.colorbar(im, ax=ax)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[errors] confusion matrix → {save_path}")

    plt.close(fig)
    return cm


# ------------------------------------------------------------------ #
#  Top-error pairs                                                     #
# ------------------------------------------------------------------ #

def analyze_top_errors(all_labels, all_preds, class_names=None, top_k=5):
    """
    Return the *top_k* most-confused (true → pred) class pairs.

    Returns:
        list of dicts with keys:
        ``true_class``, ``pred_class``, ``true_name``, ``pred_name``, ``count``.
    """
    if class_names is None:
        class_names = CIFAR10_CLASSES

    errs = Counter()
    for t, p in zip(all_labels, all_preds):
        if t != p:
            errs[(int(t), int(p))] += 1

    return [
        {
            "true_class": t, "pred_class": p,
            "true_name": class_names[t], "pred_name": class_names[p],
            "count": c,
        }
        for (t, p), c in errs.most_common(top_k)
    ]


# ------------------------------------------------------------------ #
#  Misclassified-sample grid                                           #
# ------------------------------------------------------------------ #

def save_error_samples(
    images_tensor,
    all_labels,
    all_preds,
    class_names=None,
    num_samples=16,
    save_path=None,
):
    """
    Save a grid of misclassified examples.

    Args:
        images_tensor: (N, C, H, W) tensor of test images, [0, 1].
        all_labels / all_preds: arrays from ``compute_predictions``.
        num_samples: how many wrong samples to show.
        save_path:   path string.
    """
    if class_names is None:
        class_names = CIFAR10_CLASSES

    wrong = np.where(all_labels != all_preds)[0]
    if len(wrong) == 0:
        print("[errors] no misclassified samples found.")
        return

    n = min(num_samples, len(wrong))
    chosen = np.random.choice(wrong, n, replace=False)

    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.5 * rows))
    axes = np.atleast_2d(axes)

    for idx in range(n):
        r, c = divmod(idx, cols)
        i = chosen[idx]
        img = images_tensor[i].permute(1, 2, 0).cpu().numpy()
        img = np.clip(img, 0, 1)
        axes[r, c].imshow(img)
        axes[r, c].axis("off")
        axes[r, c].set_title(
            f"T: {class_names[all_labels[i]]}\nP: {class_names[all_preds[i]]}",
            fontsize=9, color="red",
        )

    for idx in range(n, rows * cols):
        r, c = divmod(idx, cols)
        axes[r, c].axis("off")

    plt.suptitle("Misclassified samples", fontsize=14)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[errors] sample grid → {save_path}")

    plt.close(fig)


# ------------------------------------------------------------------ #
#  JSON error report                                                   #
# ------------------------------------------------------------------ #

def generate_error_report(all_labels, all_preds, class_names=None, save_path=None):
    """
    Generate a JSON report: overall accuracy, per-class accuracy, top errors.

    Returns:
        report dict.
    """
    if class_names is None:
        class_names = CIFAR10_CLASSES

    C = len(class_names)
    overall = float((all_labels == all_preds).mean() * 100)

    per_class = {}
    for c in range(C):
        mask = all_labels == c
        acc = float((all_preds[mask] == c).mean() * 100) if mask.sum() else 0.0
        per_class[class_names[c]] = round(acc, 2)

    report = {
        "overall_accuracy": round(overall, 2),
        "per_class_accuracy": per_class,
        "top_errors": analyze_top_errors(all_labels, all_preds, class_names),
        "total_samples": int(len(all_labels)),
        "total_errors": int((all_labels != all_preds).sum()),
    }

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[errors] report → {save_path}")

    return report
