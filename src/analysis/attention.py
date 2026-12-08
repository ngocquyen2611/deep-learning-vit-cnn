"""
Attention map extraction and visualisation for Vision Transformer.

Public API
----------
extract_attention   – run a ViT in eval mode and return per-layer attention.
attention_rollout   – multiply attention across layers (Abnar & Zuidema 2020).
visualize_attention – overlay rollout heatmaps on input images and save.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data import MEAN, STD, get_dataloaders
from src.models.vit import build_vit


def unnormalize_images(images, mean=MEAN, std=STD):
    """Undo CIFAR-10 channel normalization for plotting in [0, 1]."""
    mean_t = torch.tensor(mean, device=images.device).view(1, -1, 1, 1)
    std_t = torch.tensor(std, device=images.device).view(1, -1, 1, 1)
    return (images * std_t + mean_t).clamp(0.0, 1.0)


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


def load_vit_from_checkpoint(checkpoint_path, device="cpu"):
    """Load a trained VisionTransformer and its config from a train.py checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", cfg)
    model = build_vit(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, model_cfg


def main():
    parser = argparse.ArgumentParser(description="Generate ViT attention rollout figure.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoints/{run}.pt")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--head-fusion", choices=("mean", "max", "min"), default="mean")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default=None, help="Override output PNG path")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    run_id = ckpt_path.stem
    save_path = args.output or f"results/figures/attn_{run_id}.png"

    model, model_cfg = load_vit_from_checkpoint(ckpt_path, device=args.device)
    _, _, test_loader = get_dataloaders(frac=100, seed=0, aug="basic", batch_size=args.num_samples)
    images, labels = next(iter(test_loader))
    images = images[: args.num_samples]
    labels = labels[: args.num_samples]

    attn_weights = extract_attention(model, images, device=args.device)
    # Visualize unnormalized images while using model's patch_size
    vis_images = unnormalize_images(images)
    patch_size = model_cfg.get("patch_size", 4)
    visualize_attention(
        vis_images,
        attn_weights,
        patch_size=patch_size,
        num_samples=args.num_samples,
        save_path=save_path,
        labels=labels,
    )


if __name__ == "__main__":
    main()

