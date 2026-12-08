"""Visualize ResNet predictions with Grad-CAM on CIFAR-10 test images."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

from ..data import build_transform
from ..models.resnet import build_resnet


@torch.enable_grad()
def compute_gradcam(model, image, target_class=None):
    """Return a heatmap in [0, 1], the predicted class, and the explained class."""
    model.eval()
    last_conv = next(
        layer for layer in reversed(list(model.modules()))
        if isinstance(layer, nn.Conv2d)
    )
    captured = []
    hook = last_conv.register_forward_hook(
        lambda _layer, _inputs, activation: captured.append(activation)
    )
    try:
        logits = model(image)
    finally:
        hook.remove()

    activation = captured[0]
    prediction = int(logits[0].argmax().item())
    explained_class = prediction if target_class is None else target_class
    gradient, = torch.autograd.grad(logits[0, explained_class], activation)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heatmap = (weights * activation).sum(dim=1, keepdim=True).relu()
    heatmap = F.interpolate(
        heatmap, size=image.shape[-2:], mode="bilinear", align_corners=False
    )[0, 0]
    heatmap = (heatmap - heatmap.min()).detach()
    heatmap = heatmap / heatmap.max().clamp_min(1e-8)
    return heatmap.cpu().numpy(), prediction, explained_class


def save_comparison(original, heatmap, labels, output):
    """Write the original image and its Grad-CAM overlay side by side."""
    size = 224
    original = original.convert("RGB").resize((size, size), Image.Resampling.NEAREST)
    mask = Image.fromarray(np.uint8(255 * heatmap)).resize(
        (size, size), Image.Resampling.BILINEAR
    )
    strength = np.asarray(mask, dtype=np.float32) / 255
    anchors = (0.0, 0.4, 0.7, 1.0)
    colors = ((61, 32, 125), (202, 43, 93), (249, 121, 27), (255, 242, 127))
    heat_rgb = np.stack(
        [np.interp(strength, anchors, channel) for channel in zip(*colors)],
        axis=-1,
    )
    alpha = (0.65 * strength)[..., None]
    overlay = Image.fromarray(
        np.uint8((1 - alpha) * np.asarray(original) + alpha * heat_rgb)
    )

    margin, gap, top = 12, 12, 30
    right = margin + size + gap
    caption = " | ".join(labels)
    canvas = Image.new("RGB", (2 * size + 2 * margin + gap, top + size + 34), "white")
    canvas.paste(original, (margin, top))
    canvas.paste(overlay, (right, top))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 9), "Original", fill="black")
    draw.text((right, 9), "Grad-CAM", fill="black")
    draw.text((margin, top + size + 10), caption, fill="black")

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--index", type=int, default=0, help="CIFAR-10 test index")
    parser.add_argument("--target-class", type=int, choices=range(10))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, help="Override the default PNG path")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the active PyTorch environment.")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["model_name"] != "resnet":
        parser.error("This script requires a ResNet checkpoint from src.train.")
    model = build_resnet(config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    dataset = CIFAR10(str(args.data_root), train=False, download=False)
    if not 0 <= args.index < len(dataset):
        parser.error(f"--index must be in 0..{len(dataset) - 1}.")
    original, label = dataset[args.index]
    tensor = build_transform()(original).unsqueeze(0).to(device)
    heatmap, predicted, explained = compute_gradcam(model, tensor, args.target_class)

    classes = dataset.classes
    labels = (
        f"Test #{args.index}",
        f"True: {classes[label]}",
        f"Pred: {classes[predicted]}",
        f"Explained: {classes[explained]}",
    )
    output = args.output
    if output is None:
        output = Path("results/figures") / f"gradcam_{args.checkpoint.stem}.png"
    save_comparison(original, heatmap, labels, output)
    print(" | ".join(labels))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
