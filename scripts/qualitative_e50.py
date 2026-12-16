"""
Hình định tính cho đợt 50 epoch (owner: Person 3): ví dụ đúng/sai trên CIFAR-10,
attention rollout của ViT so với Grad-CAM của ResNet, rollout trên CIFAR-100.

    python scripts/qualitative_e50.py --out report/overleaf/figures

Dùng checkpoint mô hình 100% trong checkpoints/e50/. Trước khi vẽ, accuracy test
của mỗi checkpoint được tính lại và so với results/e50/*.json.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.attention import attention_rollout  # noqa: E402
from src.analysis.gradcam import compute_gradcam  # noqa: E402
from src.data import build_transform, dataset_info, load_raw  # noqa: E402
from src.models.resnet import build_resnet  # noqa: E402
from src.models.vit import build_vit  # noqa: E402


def load_model(run, device):
    ck = torch.load(f"checkpoints/e50/{run}.pt", map_location="cpu", weights_only=True)
    cfg = ck["config"]
    build = build_vit if cfg["model_name"] == "vit" else build_resnet
    model = build(cfg["model"])
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, dataset, device):
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False)
    preds, conf = [], []
    for images, _ in loader:
        probs = model(images.to(device)).float().softmax(1)
        c, p = probs.max(1)
        preds.append(p.cpu())
        conf.append(c.cpu())
    return torch.cat(preds).numpy(), torch.cat(conf).numpy()


def check(run, preds, targets):
    acc = 100 * float((preds == targets).mean())
    saved = json.loads(Path(f"results/e50/{run}.json").read_text(encoding="utf-8"))["test_acc"]
    print(f"{run}: tính lại {acc:.2f} | trong JSON {saved:.2f}")
    # Different GPU and no autocast here: allow a few images of difference.
    if abs(acc - saved) > 0.1:
        raise SystemExit(f"Checkpoint {run} không khớp file kết quả.")


def rollout(model, tensor, device):
    with torch.inference_mode():
        _, attn = model(tensor.unsqueeze(0).to(device), return_attn=True)
    heat = attention_rollout(attn)[0]
    side = int(round(heat.numel() ** 0.5))
    heat = heat.reshape(1, 1, side, side)
    heat = torch.nn.functional.interpolate(heat, size=tensor.shape[-2:], mode="bilinear",
                                           align_corners=False)[0, 0]
    heat = heat - heat.min()
    return (heat / heat.max().clamp_min(1e-8)).cpu().numpy()


def show(ax, image, heat=None, title=None):
    ax.imshow(image, interpolation="nearest")
    if heat is not None:
        ax.imshow(heat, cmap="jet", alpha=0.45, interpolation="bilinear")
    if title:
        ax.set_title(title, fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])


def save(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="report/overleaf/figures")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------ CIFAR-10
    info = dataset_info("cifar10")
    raw = load_raw("cifar10", "data/raw", False, None, download=False)
    norm = load_raw("cifar10", "data/raw", False,
                    build_transform(mean=info["mean"], std=info["std"]), download=False)
    targets = np.asarray(raw.targets)
    names = raw.classes
    models = {m: load_model(f"cifar10_{m}_f100_s0_e50", device) for m in ("vit", "resnet")}
    preds = {}
    for m, model in models.items():
        preds[m], _ = predict(model, norm, device)
        check(f"cifar10_{m}_f100_s0_e50", preds[m], targets)

    ok_r, ok_v = preds["resnet"] == targets, preds["vit"] == targets
    groups = [("Cả hai đúng", ok_r & ok_v), ("ResNet đúng, ViT sai", ok_r & ~ok_v),
              ("ViT đúng, ResNet sai", ~ok_r & ok_v), ("Cả hai sai", ~ok_r & ~ok_v)]
    for label, mask in groups:
        print(f"{label}: {int(mask.sum())} ảnh")
    (out.parent / "nhom_dung_sai.txt").write_text(
        "".join(f"{label}\t{int(mask.sum())}\n" for label, mask in groups), encoding="utf-8")

    fig, axes = plt.subplots(4, 6, figsize=(7.2, 6.0))
    for row, (label, mask) in zip(axes, groups):
        for ax, i in zip(row, np.flatnonzero(mask)[:6]):
            show(ax, raw[i][0], title=f"thật: {names[targets[i]]}\n"
                 f"R: {names[preds['resnet'][i]]} | V: {names[preds['vit'][i]]}")
        row[0].set_ylabel(label.replace(", ", ",\n"), fontsize=8)
    fig.tight_layout()
    save(fig, out / "qual_examples10.png")

    picks, seen = [], set()
    for i in np.flatnonzero(ok_r & ok_v):
        if targets[i] not in seen:
            picks.append(int(i))
            seen.add(targets[i])
        if len(picks) == 4:
            break
    picks += [int(i) for i in np.flatnonzero(ok_r & ~ok_v)[:2]]
    fig, axes = plt.subplots(3, len(picks), figsize=(7.2, 3.9))
    for col, i in enumerate(picks):
        image = raw[i][0]
        cam, _, _ = compute_gradcam(models["resnet"], norm[i][0].unsqueeze(0).to(device))
        mark = lambda m: "đúng" if preds[m][i] == targets[i] else names[preds[m][i]]  # noqa: E731
        show(axes[0, col], image, title=names[targets[i]])
        show(axes[1, col], image, rollout(models["vit"], norm[i][0], device),
             title=f"ViT: {mark('vit')}")
        show(axes[2, col], image, cam, title=f"ResNet: {mark('resnet')}")
    for row, label in enumerate(("Ảnh gốc", "ViT rollout", "ResNet Grad-CAM")):
        axes[row, 0].set_ylabel(label, fontsize=8)
    fig.tight_layout()
    save(fig, out / "qual_attn_gradcam.png")

    # ------------------------------------------------------------ CIFAR-100
    info = dataset_info("cifar100")
    raw = load_raw("cifar100", "data/raw", False, None, download=True)
    norm = load_raw("cifar100", "data/raw", False,
                    build_transform(mean=info["mean"], std=info["std"]), download=False)
    targets = np.asarray(raw.targets)
    names = raw.classes
    vit = load_model("cifar100_vit_f100_s0_e50", device)
    pred, conf = predict(vit, norm, device)
    check("cifar100_vit_f100_s0_e50", pred, targets)
    right = np.flatnonzero(pred == targets)[:4]
    # The most confident mistakes show what the model gets confidently wrong.
    wrong = np.flatnonzero(pred != targets)
    wrong = wrong[np.argsort(-conf[wrong])][:4]
    picks = list(right) + list(wrong)
    fig, axes = plt.subplots(2, len(picks), figsize=(8.6, 2.7))
    for col, i in enumerate(picks):
        image = raw[i][0]
        show(axes[0, col], image, title=f"{names[targets[i]]}\n→ {names[pred[i]]}")
        show(axes[1, col], image, rollout(vit, norm[i][0], device))
    axes[0, 0].set_ylabel("Ảnh", fontsize=8)
    axes[1, 0].set_ylabel("ViT rollout", fontsize=8)
    fig.tight_layout()
    save(fig, out / "qual_cifar100.png")


if __name__ == "__main__":
    main()
