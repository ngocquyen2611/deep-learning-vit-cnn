"""
Bảng và hình cho đợt thí nghiệm 50 epoch trên CIFAR-10, CIFAR-100, Tiny-ImageNet
(owner: Person 3).

    python scripts/analyze_e50.py --out report/overleaf

Đọc results/e50/*.json, ghi vào <out>/tables và <out>/figures, cùng
<out>/so_lieu_50ep.txt chứa các con số dùng trong báo cáo.
Lượt chưa có kết quả được ghi là "--", không nội suy.
"""

import argparse
import json
import pickle
import tarfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DATASETS = ("cifar10", "cifar100", "tiny_imagenet")
TITLE = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "tiny_imagenet": "Tiny-ImageNet"}
MODELS = ("resnet", "vit")
NAME = {"resnet": "ResNet", "vit": "ViT"}
COLOR = {"resnet": "#1f77b4", "vit": "#d62728"}
FRACS = (10, 50, 100)
IMAGES = {  # train images per fraction
    "cifar10": (4500, 22500, 45000),
    "cifar100": (4500, 22500, 45000),
    "tiny_imagenet": (9000, 45000, 90000),
}
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
VEHICLES = (0, 1, 8, 9)


def load_e50(folder):
    runs = {}
    for path in sorted(Path(folder).glob("*_e50.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        runs.setdefault((r["dataset"], r["model"], r["frac"]), []).append(r)
    return runs


def stats(records):
    values = [r["test_acc"] for r in records]
    std = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return float(np.mean(values)), std


def mean_acc(runs, key):
    return stats(runs[key])[0] if key in runs else None


def cell(runs, key):
    if key not in runs:
        return "--"
    mean, std = stats(runs[key])
    return f"{mean:.2f}" + (f" $\\pm$ {std:.2f}" if std is not None else "")


def num(value, digits=2):
    return "--" if value is None else f"{value:.{digits}f}"


def table(path, columns, header, rows):
    out = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header + r" \\", r"\midrule"]
    for row in rows:
        out.append(row if row == r"\midrule" else " & ".join(row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def metrics(runs, dataset, frac):
    r = mean_acc(runs, (dataset, "resnet", frac))
    v = mean_acc(runs, (dataset, "vit", frac))
    if r is None or v is None:
        return {"gap": None, "err": None, "rel": None}
    return {"gap": r - v, "err": (100 - v) / (100 - r), "rel": 100 * v / r}


# ------------------------------------------------------------------ tables

def make_tables(runs, out):
    rows = []
    for d in DATASETS:
        for i, f in enumerate(FRACS):
            m = metrics(runs, d, f)
            rows.append([TITLE[d] if i == 0 else "", f"{f}\\%",
                         cell(runs, (d, "resnet", f)), cell(runs, (d, "vit", f)),
                         num(m["gap"])])
        if d != DATASETS[-1]:
            rows.append(r"\midrule")
    table(out / "main50.tex", "llccc", r"Bộ dữ liệu & Dữ liệu & ResNet & ViT & Chênh", rows)

    rows = []
    for d in DATASETS:
        for key, label, digits in (("gap", "Chênh (điểm)", 2),
                                   ("err", "Lỗi ViT / lỗi ResNet", 2),
                                   ("rel", "Acc. ViT / ResNet (\\%)", 1)):
            rows.append([TITLE[d] if key == "gap" else "", label]
                        + [num(metrics(runs, d, f)[key], digits) for f in FRACS])
        if d != DATASETS[-1]:
            rows.append(r"\midrule")
    table(out / "metrics50.tex", "llccc", r"Bộ dữ liệu & Chỉ số & 10\% & 50\% & 100\%", rows)

    rows = []
    for c, name in enumerate(CLASSES):
        row = [name]
        for f in (10, 100):
            acc = {m: np.mean([r["per_class_accuracy"][c] for r in runs[("cifar10", m, f)]])
                   for m in MODELS}
            row += [f"{acc['resnet']:.1f}", f"{acc['vit']:.1f}",
                    f"{acc['resnet'] - acc['vit']:.1f}"]
        rows.append(row)
    table(out / "class10.tex", "lcccccc",
          r"& \multicolumn{3}{c}{10\%} & \multicolumn{3}{c}{100\%} \\" "\n"
          r"Lớp & ResNet & ViT & Chênh & ResNet & ViT & Chênh", rows)

    rows = []
    for d in DATASETS:
        for m in MODELS:
            row = [TITLE[d] if m == "resnet" else "", NAME[m]]
            for f in FRACS:
                recs = runs.get((d, m, f))
                if recs is None:
                    row.append("--")
                    continue
                gain = np.mean([r["history"]["val_acc"][49] - r["history"]["val_acc"][39]
                                for r in recs])
                row.append(f"{gain:+.2f}")
            rows.append(row)
    table(out / "converge.tex", "llccc", r"Bộ dữ liệu & Mô hình & 10\% & 50\% & 100\%", rows)

    rows = []
    for d in DATASETS:
        for m in MODELS:
            row = [TITLE[d] if m == "resnet" else "", NAME[m]]
            for f in FRACS:
                for seed_rec in [sorted(runs.get((d, m, f), []), key=lambda r: r["seed"])]:
                    row.append(" / ".join(f"{r['test_acc']:.2f}" for r in seed_rec) or "--")
            rows.append(row)
    table(out / "seeds.tex", "llccc",
          r"Bộ dữ liệu & Mô hình & 10\% (seed 0 / 1 / 2) & 50\% & 100\%", rows)


# ------------------------------------------------------------------ figures

def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_accuracy(runs, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, d in zip(axes, DATASETS):
        for m in MODELS:
            fs = [f for f in FRACS if (d, m, f) in runs]
            means = [stats(runs[(d, m, f)])[0] for f in fs]
            errs = [stats(runs[(d, m, f)])[1] or 0 for f in fs]
            ax.errorbar(fs, means, yerr=errs, marker="o", capsize=3, color=COLOR[m], label=NAME[m])
            for f, v in zip(fs, means):
                ax.annotate(f"{v:.1f}", (f, v), textcoords="offset points",
                            xytext=(0, 7 if m == "resnet" else -13), ha="center", fontsize=8)
        ax.set_title(TITLE[d])
        ax.set_xticks(FRACS, [f"{f}%" for f in FRACS])
        ax.set_xlim(0, 110)
        low = min(stats(runs[k])[0] for k in runs if k[0] == d)
        high = max(stats(runs[k])[0] for k in runs if k[0] == d)
        ax.set_ylim(low - 10, high + 8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].legend(loc="lower right")
    fig.supxlabel("Phần tập train được dùng", fontsize=10)
    save(fig, path)


def fig_gap(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, key, label in ((axes[0], "gap", "ResNet - ViT (điểm)"),
                           (axes[1], "err", "Lỗi ViT / lỗi ResNet")):
        for d, marker in zip(DATASETS, ("o", "s", "^")):
            pts = [(f, metrics(runs, d, f)[key]) for f in FRACS]
            pts = [(f, v) for f, v in pts if v is not None]
            ax.plot(*zip(*pts), marker=marker, label=TITLE[d])
        ax.set_xticks(FRACS, [f"{f}%" for f in FRACS])
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, path)


def curve(runs, key, field):
    return np.mean([r["history"][field] for r in runs[key]], axis=0)


def fig_curves(runs, path, fracs_by_dataset):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, d in zip(axes, DATASETS):
        f = fracs_by_dataset[d]
        for m in MODELS:
            ax.plot(range(1, 51), curve(runs, (d, m, f), "val_acc"), color=COLOR[m], label=NAME[m])
        ax.set_title(f"{TITLE[d]}, {f}% dữ liệu")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].legend()
    fig.tight_layout()
    save(fig, path)


def fig_loss(runs, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, d in zip(axes, DATASETS):
        for m in MODELS:
            ax.plot(range(1, 51), curve(runs, (d, m, 50), "train_loss"), color=COLOR[m],
                    label=f"{NAME[m]} train")
            ax.plot(range(1, 51), curve(runs, (d, m, 50), "val_loss"), color=COLOR[m],
                    linestyle="--", label=f"{NAME[m]} val")
        ax.set_title(f"{TITLE[d]}, 50% dữ liệu")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, path)


def class_diff(runs, d, f):
    acc = {m: np.mean([r["per_class_accuracy"] for r in runs[(d, m, f)]], axis=0) for m in MODELS}
    return acc["resnet"] - acc["vit"]


def fig_class_diff(runs, path, fracs_by_dataset):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    for ax, d in zip(axes, DATASETS):
        f = fracs_by_dataset[d]
        diff = np.sort(class_diff(runs, d, f))[::-1]
        ax.bar(range(len(diff)), diff, width=1.0,
               color=np.where(diff > 0, COLOR["resnet"], COLOR["vit"]))
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{TITLE[d]} ({len(diff)} lớp), {f}%")
        ax.set_xlabel("Lớp, xếp theo chênh lệch")
        ax.set_xticks([])
    axes[0].set_ylabel("ResNet - ViT (điểm)")
    fig.tight_layout()
    save(fig, path)


def fig_confusion(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, m in zip(axes, MODELS):
        cm = np.asarray(runs[("cifar10", m, 100)][0]["confusion_matrix"], dtype=float)
        pct = 100 * cm / cm.sum(1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(10):
            for j in range(10):
                if pct[i, j] >= 3:
                    ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if pct[i, j] > 55 else "black")
        ax.set_xticks(range(10), CLASSES, rotation=60, fontsize=7)
        ax.set_yticks(range(10), CLASSES, fontsize=7)
        ax.set_title(f"{NAME[m]}, CIFAR-10 100%")
    axes[0].set_ylabel("Nhãn thật")
    fig.tight_layout()
    save(fig, path)


def spearman(a, b):
    rank = lambda x: np.argsort(np.argsort(x))  # noqa: E731
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def cifar100_superclasses(archive):
    """Fine-to-coarse mapping read from the official CIFAR-100 archive, or None."""
    if not Path(archive).is_file():
        return None
    try:
        with tarfile.open(archive) as tar:
            test = pickle.load(tar.extractfile("cifar-100-python/test"), encoding="latin1")
            meta = pickle.load(tar.extractfile("cifar-100-python/meta"), encoding="latin1")
    except (EOFError, KeyError, tarfile.TarError):  # incomplete download
        return None
    mapping = dict(zip(test["fine_labels"], test["coarse_labels"]))
    return [mapping[i] for i in range(100)], meta["coarse_label_names"], meta["fine_label_names"]


def facts(runs, fracs_by_dataset, archive):
    lines = []
    for d in DATASETS:
        for f in FRACS:
            m = metrics(runs, d, f)
            lines.append(f"{d} {f}%: ResNet {cell(runs, (d, 'resnet', f))} | ViT "
                         f"{cell(runs, (d, 'vit', f))} | gap {num(m['gap'])} | err "
                         f"{num(m['err'])} | rel {num(m['rel'], 1)}")
    for d in DATASETS:
        f = fracs_by_dataset[d]
        diff = class_diff(runs, d, f)
        acc = {m: np.mean([r["per_class_accuracy"] for r in runs[(d, m, f)]], axis=0)
               for m in MODELS}
        lines.append(f"{d} {f}%: lớp ResNet hơn {int((diff > 0).sum())}, bằng "
                     f"{int((diff == 0).sum())}, ViT hơn {int((diff < 0).sum())} / {len(diff)}; "
                     f"spearman {spearman(acc['resnet'], acc['vit']):.2f}; chênh lớn nhất "
                     f"{diff.max():.1f}, nhỏ nhất {diff.min():.1f}")
    for f in FRACS:
        diff = class_diff(runs, "cifar10", f)
        veh = np.mean([diff[i] for i in VEHICLES])
        ani = np.mean([diff[i] for i in range(10) if i not in VEHICLES])
        lines.append(f"cifar10 {f}%: chênh phương tiện {veh:.1f}, động vật {ani:.1f}")
    for m in MODELS:
        cm = np.asarray(runs[("cifar10", m, 100)][0]["confusion_matrix"])
        pairs = sorted(((int(cm[i, j]), CLASSES[i], CLASSES[j]) for i in range(10)
                        for j in range(10) if i != j), reverse=True)[:5]
        lines.append(f"cifar10 100% {m} nhầm nhiều nhất: {pairs}")
    mapping = cifar100_superclasses(archive)
    if mapping:
        coarse, coarse_names, fine_names = mapping
        for f in (10, 100):
            diff = class_diff(runs, "cifar100", f)
            per = sorted((float(np.mean([diff[i] for i in range(100) if coarse[i] == c])), n)
                         for c, n in enumerate(coarse_names))
            lines.append(f"cifar100 {f}% siêu lớp chênh nhỏ nhất: {per[:4]}")
            lines.append(f"cifar100 {f}% siêu lớp chênh lớn nhất: {per[-4:]}")
            for m in MODELS:
                sup = []
                for r in runs[("cifar100", m, f)]:
                    cm = np.asarray(r["confusion_matrix"])
                    wrong = cm.sum() - np.trace(cm)
                    same = sum(cm[i, j] for i in range(100) for j in range(100)
                               if i != j and coarse[i] == coarse[j])
                    sup.append(100 * same / wrong)
                lines.append(f"cifar100 {f}% {m}: {np.mean(sup):.1f}% lỗi rơi vào cùng siêu lớp")
    for d in DATASETS:
        for m in MODELS:
            for f in FRACS:
                recs = runs.get((d, m, f))
                if recs:
                    best = [r["best_epoch"] for r in recs]
                    secs = [round(r["train_time_sec"] / 60) for r in recs]
                    val = np.mean([r["val_acc"] for r in recs])
                    lines.append(f"{d} {m} {f}%: best epoch {best}, phút {secs}, val {val:.2f}, "
                                 f"params {recs[0]['num_params']}")
    return lines


def ablation_table(runs, path, out):
    """Strong vs basic augmentation, CIFAR-10 10%, mean over the seeds."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))["runs"]
    rows, lines = [], []
    for m in MODELS:
        basic = stats([r for r in records if r["model"] == m])
        strong = stats(runs[("cifar10", m, 10)])
        rows.append([NAME[m], f"{strong[0]:.2f} $\\pm$ {strong[1]:.2f}",
                     f"{basic[0]:.2f} $\\pm$ {basic[1]:.2f}", f"{basic[0] - strong[0]:+.2f}"])
        lines.append(f"ablation {m}: strong {strong[0]:.2f} ± {strong[1]:.2f} | basic "
                     f"{basic[0]:.2f} ± {basic[1]:.2f} | đổi {basic[0] - strong[0]:+.2f}")
    table(out, "lccc", r"Mô hình & Augmentation mạnh & Chỉ cắt + lật & Thay đổi", rows)
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e50", default="results/e50")
    parser.add_argument("--cifar100", default="data/raw/cifar-100-python.tar.gz")
    parser.add_argument("--out", default="report/overleaf")
    args = parser.parse_args(argv)

    runs = load_e50(args.e50)
    out = Path(args.out)
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    # Largest fraction that both models have, per dataset.
    top = {d: max(f for f in FRACS if (d, "vit", f) in runs and (d, "resnet", f) in runs)
           for d in DATASETS}

    make_tables(runs, tables)
    fig_accuracy(runs, figures / "e50_accuracy.png")
    fig_gap(runs, figures / "e50_gap.png")
    fig_curves(runs, figures / "e50_curves50.png", {d: 50 for d in DATASETS})
    fig_curves(runs, figures / "e50_curves10.png", {d: 10 for d in DATASETS})
    fig_curves(runs, figures / "e50_curves_top.png", top)
    fig_loss(runs, figures / "e50_loss.png")
    fig_class_diff(runs, figures / "e50_class_diff.png", top)
    fig_confusion(runs, figures / "e50_confusion10.png")
    lines = facts(runs, top, args.cifar100)
    ablation = Path(args.e50) / "ablation_augbasic.json"
    if ablation.is_file():
        lines += ablation_table(runs, ablation, tables / "ablation50.tex")
    (out / "so_lieu_50ep.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    missing = [f"{d} {m} {f}%" for d in DATASETS for m in MODELS for f in FRACS
               if (d, m, f) not in runs]
    print("Thiếu:", missing or "không")


if __name__ == "__main__":
    main()
