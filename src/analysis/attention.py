"""
Attention map extraction and visualisation for Vision Transformer.

Owner: Người 1

Public API
----------
extract_attention   – run a ViT in eval mode and return per-layer attention.
attention_rollout   – multiply attention across layers (Abnar & Zuidema 2020).
visualize_attention – overlay rollout heatmaps on input images and save.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ------------------------------------------------------------------ #
#  Extraction                                                          #
# ------------------------------------------------------------------ #

def extract_attention(model, images, device="cpu"):
    """
    Forward *images* through *model* with ``return_attn=True``.

    Args:
        model:  A ``VisionTransformer`` instance.
        images: Tensor (B, C, H, W).
        device: ``"cpu"`` or ``"cuda"``.

    Returns:
        attn_weights: list of (B, heads, N, N) tensors — one per layer.
    """
    model.eval()
    model.to(device)
    images = images.to(device)
    with torch.no_grad():
        _, attn_weights = model(images, return_attn=True)
    return attn_weights


# ------------------------------------------------------------------ #
#  Attention rollout                                                   #
# ------------------------------------------------------------------ #

def attention_rollout(attn_weights, discard_ratio=0.0, head_fusion="mean"):
    """
    Compute attention rollout — multiply fused attention maps layer by layer.

    Args:
        attn_weights:  list of (B, heads, N, N) tensors.
        discard_ratio: fraction of lowest attention zeroed per layer.
        head_fusion:   ``"mean"`` | ``"max"`` | ``"min"``.

    Returns:
        cls_attn: (B, num_patches) — CLS-token attention to every patch.
    """
    result = None
    for attn in attn_weights:
        # Fuse heads → (B, N, N)
        if head_fusion == "mean":
            fused = attn.mean(dim=1)
        elif head_fusion == "max":
            fused = attn.max(dim=1).values
        elif head_fusion == "min":
            fused = attn.min(dim=1).values
        else:
            raise ValueError(f"Unknown head_fusion: {head_fusion}")

        # Optional: discard low-attention entries and re-normalise
        if discard_ratio > 0:
            flat = fused.view(fused.size(0), -1)
            thr = flat.quantile(discard_ratio, dim=-1, keepdim=True).unsqueeze(-1)
            fused = fused * (fused > thr).float()
            fused = fused / (fused.sum(dim=-1, keepdim=True) + 1e-9)

        # Add residual (identity) and re-normalise
        eye = torch.eye(fused.size(-1), device=fused.device)
        fused = 0.5 * fused + 0.5 * eye
        fused = fused / (fused.sum(dim=-1, keepdim=True) + 1e-9)

        result = fused if result is None else result @ fused

    # CLS token (row 0) attention to patches (skip col 0 = CLS-to-CLS)
    return result[:, 0, 1:]


# ------------------------------------------------------------------ #
#  Visualisation                                                       #
# ------------------------------------------------------------------ #

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def visualize_attention(
    images,
    attn_weights,
    patch_size=4,
    num_samples=4,
    save_path=None,
    class_names=None,
    labels=None,
):
    """
    Plot attention-rollout heatmaps overlaid on input images.

    Args:
        images:       (B, C, H, W) in [0, 1].
        attn_weights: list of (B, heads, N, N) tensors.
        patch_size:   patch size used by the ViT.
        num_samples:  how many images to show (capped at B).
        save_path:    file path to save the figure (``None`` = show only).
        class_names:  list of class name strings.
        labels:       (B,) tensor of true class indices.

    Returns:
        matplotlib Figure.
    """
    if class_names is None:
        class_names = CIFAR10_CLASSES

    rollout = attention_rollout(attn_weights)              # (B, num_patches)
    B = min(num_samples, images.shape[0])
    H = W = images.shape[2]
    grid = H // patch_size

    fig, axes = plt.subplots(2, B, figsize=(3 * B, 6))
    if B == 1:
        axes = axes.reshape(2, 1)

    for i in range(B):
        # --- original image ---
        img = images[i].permute(1, 2, 0).cpu().numpy()
        img = np.clip(img, 0, 1)

        axes[0, i].imshow(img)
        axes[0, i].axis("off")
        title = f"Sample {i}"
        if labels is not None and class_names is not None:
            title = class_names[labels[i].item()]
        axes[0, i].set_title(title, fontsize=10)

        # --- attention heatmap ---
        attn_map = rollout[i].reshape(grid, grid).cpu().float()
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-9)
        attn_resized = (
            F.interpolate(
                attn_map.unsqueeze(0).unsqueeze(0),
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            )
            .squeeze()
            .numpy()
        )

        axes[1, i].imshow(img)
        axes[1, i].imshow(attn_resized, alpha=0.6, cmap="jet")
        axes[1, i].axis("off")
        axes[1, i].set_title("Attention rollout", fontsize=10)

    plt.suptitle("Attention Rollout Visualisation", fontsize=14)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[attention] saved → {save_path}")

    plt.close(fig)
    return fig
