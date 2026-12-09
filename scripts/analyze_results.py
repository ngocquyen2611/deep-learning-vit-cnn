"""
Phân tích chi tiết ViT so với ResNet từ results/*.json (owner: Person 3).

Chạy ở thư mục gốc repo:  python scripts/analyze_results.py
Chỉ dùng các lượt không có tag cho phép so sánh chính; các lượt có tag dùng cho ablation.
Tạo trong --output-dir (mặc định report/tables) và --figure-dir (report/figures):
  kiem_tra_cheo.txt     kiểm tra tính nhất quán của các lượt chạy
  main_detail_table.tex accuracy test, khoảng tin cậy, validation, chênh val-test
  scaling_table.tex     phân tích theo lượng dữ liệu
  per_class_table.tex   accuracy theo lớp, mức 10% và 100%
  group_table.tex       nhóm phương tiện và nhóm động vật
  ablation_detail.tex   các lượt ablation so với lượt chính
  cost_table.tex        số tham số và thời gian train
  so_lieu_phan_tich.txt mọi con số dùng trong phần phân tích
  figures: scaling.png, per_class_gap.png, confusion_matrices.png
Bảng LaTeX cần \\usepackage{booktabs}.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
VEHICLES = [0, 1, 8, 9]
ANIMALS = [2, 3, 4, 5, 6, 7]
NAMES = {"vit": "ViT", "resnet": "ResNet"}
COLORS = {"vit": "tab:orange", "resnet": "tab:blue"}
FRACS = (10, 50, 100)
TEST_SIZE = 10000


def load_runs(results_dir):
    core, tagged = defaultdict(list), []
    for path in sorted(Path(results_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not (isinstance(data, dict) and "run" in data):
            continue
        if data["tag"]:
            tagged.append(data)
        else:
            core[(data["model"], data["frac"])].append(data)
    return core, tagged


def wilson(acc_percent, n=TEST_SIZE, z=1.96):
    """Khoảng tin cậy 95% Wilson cho accuracy (%) trên n ảnh test."""
    p = acc_percent / 100
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def mean_std(values):
    return float(np.mean(values)), (float(np.std(values, ddof=1)) if len(values) > 1 else None)


def fmt(mean, std):
    return f"{mean:.2f}" + (f" $\\pm$ {std:.2f}" if std is not None else "")


def tex_table(columns, header, rows):
    out = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header, r"\midrule"]
    out += [" & ".join(str(c) for c in row) + r" \\" for row in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def class_acc(core, model, frac):
    return np.mean([r["per_class_acc"] for r in core[(model, frac)]], axis=0)


def confusion(core, model, frac):
    return np.sum([r["confusion_matrix"] for r in core[(model, frac)]], axis=0)


def ranks(values):
    order = np.argsort(values)
    result = np.empty(len(values))
    result[order] = np.arange(len(values))
    return result


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


# ---------------------------------------------------------------- kiểm tra chéo
def checks(core, tagged):
    lines, ok = [], True

    def check(condition, text):
        nonlocal ok
        ok &= bool(condition)
        lines.append(("[ĐẠT] " if condition else "[LỖI] ") + text)

    runs = [r for rs in core.values() for r in rs]
    for m in NAMES:
        for f in FRACS:
            check(core[(m, f)], f"có kết quả {NAMES[m]} {f}% ({len(core[(m, f)])} seed)")
    params = {m: {r["num_params"] for f in FRACS for r in core[(m, f)]} for m in NAMES}
    check(all(len(p) == 1 for p in params.values()), "mỗi mô hình dùng một số tham số duy nhất")
    pr, pv = next(iter(params["resnet"])), next(iter(params["vit"]))
    gap = abs(pv - pr) / pr * 100
    check(gap < 5, f"số tham số lệch {gap:.2f}% (ResNet {pr:,}, ViT {pv:,}; ngưỡng 5%)")
    check({r["epochs"] for r in runs} == {200}, "mọi lượt chính đều 200 epoch")
    keys = ("lr", "weight_decay", "warmup_epochs", "batch_size", "label_smoothing",
            "mixup_alpha", "cutmix_alpha", "aug", "min_lr_ratio")
    differing = [k for k in keys if len({r["config"]["train"][k] for r in runs}) > 1]
    check(not differing, "mọi lượt chính dùng chung siêu tham số train"
          + (f" (khác nhau ở: {differing})" if differing else ""))
    check(all(sum(map(sum, r["confusion_matrix"])) == TEST_SIZE for r in runs),
          f"ma trận nhầm lẫn của mọi lượt có đúng {TEST_SIZE} ảnh test")
    mismatch = []
    for r in runs:
        cm = np.array(r["confusion_matrix"])
        if abs(100 * np.trace(cm) / TEST_SIZE - r["test_acc"]) > 0.01:
            mismatch.append(r["run"])
    check(not mismatch, "accuracy ghi trong file khớp với đường chéo ma trận nhầm lẫn"
          + (f" (lệch: {mismatch})" if mismatch else ""))
    check(all(abs(np.mean(r["per_class_acc"]) - r["test_acc"]) < 0.01 for r in runs),
          "trung bình accuracy theo lớp bằng accuracy tổng (tập test cân bằng)")
    seeds_ok = all(len({r["seed"] for r in rs}) == len(rs) for rs in core.values())
    check(seeds_ok, "không có seed bị lặp trong cùng một cấu hình")
    check(not any("smoke" in (r["tag"] or "") for r in tagged), "không còn lượt smoke trong kết quả")
    devices = {r["config"]["device"] for r in runs}
    check(devices == {"cuda"}, f"mọi lượt chạy bằng {sorted(devices)}")
    by_seed = sorted({(m, f): sorted(r["seed"] for r in core[(m, f)])
                      for m in NAMES for f in FRACS}.items())
    lines.append("Seed theo cấu hình: " + "; ".join(f"{NAMES[m]} {f}%: {s}" for (m, f), s in by_seed))
    lines.append("KẾT LUẬN: " + ("mọi kiểm tra đều đạt" if ok else "CÓ LỖI, xem các dòng [LỖI]"))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------- các bảng
def main_detail(core):
    rows = []
    for m in NAMES:
        for f in FRACS:
            rs = core[(m, f)]
            test, std = mean_std([r["test_acc"] for r in rs])
            lo, hi = wilson(test)
            val, _ = mean_std([r["val_acc"] for r in rs])
            rows.append([NAMES[m], f"{f}\\%", len(rs), fmt(test, std), f"[{lo:.1f}; {hi:.1f}]",
                         f"{val:.2f}", f"{val - test:+.2f}"])
    return tex_table("llccccc", r"Mô hình & Mức & $n$ & Test (\%) & KTC 95\% & Val (\%) & Val $-$ Test \\", rows)


def scaling(core):
    acc = {(m, f): mean_std([r["test_acc"] for r in core[(m, f)]])[0] for m in NAMES for f in FRACS}
    d1, d2 = math.log2(50 / 10), math.log2(100 / 50)
    rows, notes = [], []
    for m in NAMES:
        a10, a50, a100 = (acc[(m, f)] for f in FRACS)
        err = [100 - a for a in (a10, a50, a100)]
        rows.append([NAMES[m], f"{(a50 - a10) / d1:.2f}", f"{(a100 - a50) / d2:.2f}",
                     f"{a100 - a10:.2f}", f"{a10 / a100 * 100:.1f}", f"{err[0] / err[2]:.2f}"])
        notes.append(f"{NAMES[m]}: tăng {(a50 - a10) / d1:.2f} điểm mỗi lần gấp đôi dữ liệu "
                     f"(10%->50%) rồi {(a100 - a50) / d2:.2f} (50%->100%)")
    table = tex_table("lccccc", r"Mô hình & Điểm/lần gấp đôi, 10$\to$50 & 50$\to$100 & Tăng 10$\to$100 & "
                      r"Giữ lại (\%) & Lỗi giảm (lần) \\", rows)
    return table, notes, acc


def per_class(core):
    acc = {(m, f): class_acc(core, m, f) for m in NAMES for f in (10, 100)}
    rows = []
    for i, name in enumerate(CLASSES):
        cells = []
        for f in (10, 100):
            r, v = acc[("resnet", f)][i], acc[("vit", f)][i]
            cells += [f"{r:.1f}", f"{v:.1f}", f"{r - v:.1f}"]
        rows.append([name] + cells)
    header = (r"Lớp & \multicolumn{3}{c}{10\%} & \multicolumn{3}{c}{100\%} \\" "\n"
              r"& ResNet & ViT & Chênh & ResNet & ViT & Chênh \\")
    return tex_table("lcccccc", header, rows), acc


def groups(acc):
    rows, notes = [], []
    for label, idx in (("Phương tiện", VEHICLES), ("Động vật", ANIMALS)):
        cells = []
        for f in (10, 100):
            r, v = acc[("resnet", f)][idx].mean(), acc[("vit", f)][idx].mean()
            cells += [f"{r:.1f}", f"{v:.1f}", f"{r - v:.1f}"]
            notes.append(f"{label} {f}%: ResNet {r:.1f}, ViT {v:.1f}, chênh {r - v:.1f}")
        rows.append([label] + cells)
    header = (r"Nhóm & \multicolumn{3}{c}{10\%} & \multicolumn{3}{c}{100\%} \\" "\n"
              r"& ResNet & ViT & Chênh & ResNet & ViT & Chênh \\")
    return tex_table("lcccccc", header, rows), notes


def ablation(core, tagged):
    base = {(r["model"], r["frac"], r["seed"]): r for rs in core.values() for r in rs}
    rows, notes = [], []
    for r in sorted(tagged, key=lambda r: (r["model"], r["frac"], r["tag"], r["seed"])):
        b = base.get((r["model"], r["frac"], r["seed"]))
        if b is None:
            rows.append([NAMES[r["model"]], f"{r['frac']}\\%", r["seed"], r["tag"],
                         f"{r['test_acc']:.2f}", "--", "--"])
            continue
        diff = r["test_acc"] - b["test_acc"]
        rows.append([NAMES[r["model"]], f"{r['frac']}\\%", r["seed"], r["tag"],
                     f"{r['test_acc']:.2f}", f"{b['test_acc']:.2f}", f"{diff:+.2f}"])
        notes.append(f"{r['run']}: {r['test_acc']:.2f} so với lượt chính {b['test_acc']:.2f} ({diff:+.2f})")
    return tex_table("llcccccc"[:7], r"Mô hình & Mức & Seed & Ablation & Test & Lượt chính & Chênh \\", rows), notes


def cost(core):
    rows = []
    for m in NAMES:
        for f in FRACS:
            rs = core[(m, f)]
            minutes = np.mean([r["train_time_sec"] for r in rs]) / 60
            rows.append([NAMES[m], f"{f}\\%", f"{rs[0]['num_params']:,}".replace(",", "."),
                         f"{minutes:.0f}", len(rs)])
    return tex_table("llrrr", r"Mô hình & Mức & Tham số & Thời gian TB (phút) & Số lượt \\", rows)


def top_confusions(core, model, frac, k=5):
    cm = confusion(core, model, frac).astype(float) / len(core[(model, frac)])
    np.fill_diagonal(cm, 0)
    flat = np.argsort(-cm, axis=None)[:k]
    return [(CLASSES[t], CLASSES[p], int(round(cm[t, p]))) for t, p in zip(*np.unravel_index(flat, cm.shape))]


# --------------------------------------------------------------------- hình
def plot_scaling(core, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    xs = np.array(FRACS)
    for m in NAMES:
        accs = np.array([np.mean([r["test_acc"] for r in core[(m, f)]]) for f in FRACS])
        err = [mean_std([r["test_acc"] for r in core[(m, f)]])[1] or 0 for f in FRACS]
        axes[0].errorbar(xs, accs, yerr=err, marker="o", capsize=3, label=NAMES[m], color=COLORS[m])
        axes[1].plot(xs, 100 - accs, marker="o", label=NAMES[m], color=COLORS[m])
    axes[0].set(title="Accuracy test", xlabel="Dữ liệu train (%)", ylabel="%", xscale="log", xticks=xs)
    axes[1].set(title="Tỉ lệ lỗi (thang log)", xlabel="Dữ liệu train (%)", ylabel="%",
                xscale="log", yscale="log", xticks=xs)
    gaps = [np.mean([r["test_acc"] for r in core[("resnet", f)]])
            - np.mean([r["test_acc"] for r in core[("vit", f)]]) for f in FRACS]
    bars = axes[2].bar([str(f) for f in FRACS], gaps, color="tab:gray")
    axes[2].bar_label(bars, fmt="%.1f")
    axes[2].set(title="Chênh lệch ResNet $-$ ViT", xlabel="Dữ liệu train (%)", ylabel="điểm %")
    for ax in axes[:2]:
        ax.set_xticklabels([str(f) for f in FRACS])
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_class_gap(acc, path):
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for shift, f, color in ((-0.2, 10, "tab:red"), (0.2, 100, "tab:green")):
        ax.bar(x + shift, acc[("resnet", f)] - acc[("vit", f)], 0.4, label=f"{f}% dữ liệu", color=color)
    ax.set_xticks(x, CLASSES, rotation=30)
    ax.set(ylabel="ResNet $-$ ViT (điểm %)", title="Chênh lệch accuracy theo lớp")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusions(core, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for row, frac in enumerate((10, 100)):
        for col, model in enumerate(("resnet", "vit")):
            cm = confusion(core, model, frac).astype(float)
            cm /= cm.sum(axis=1, keepdims=True)
            ax = axes[row, col]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"{NAMES[model]}, {frac}% dữ liệu")
            ax.set_xticks(range(10), CLASSES, rotation=60, fontsize=7)
            ax.set_yticks(range(10), CLASSES, fontsize=7)
            for i in range(10):
                for j in range(10):
                    if cm[i, j] >= 0.03:
                        ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", fontsize=6,
                                color="white" if cm[i, j] > 0.5 else "black")
    fig.supxlabel("Nhãn dự đoán")
    fig.supylabel("Nhãn thật")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def seed_accs(core, model, frac):
    return [r["test_acc"] for r in core[(model, frac)]]


def plot_accuracy_bars(core, path):
    """Cột accuracy theo mức dữ liệu, chấm là từng seed."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    width = 0.36
    for k, model in enumerate(("resnet", "vit")):
        for i, frac in enumerate(FRACS):
            vals = seed_accs(core, model, frac)
            x = i + (k - 0.5) * width
            ax.bar(x, np.mean(vals), width, color=COLORS[model], alpha=0.85,
                   label=NAMES[model] if i == 0 else None)
            ax.scatter([x + d for d in np.linspace(-0.06, 0.06, len(vals))] if len(vals) > 1 else [x],
                       vals, color="black", s=10, zorder=3,
                       label="từng seed" if (k, i) == (0, 0) else None)
            ax.text(x, np.mean(vals) + 3.0, f"{np.mean(vals):.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(3), [f"{f}% dữ liệu\n({450 * f:,} ảnh)".replace(",", ".") for f in FRACS])
    ax.set(ylabel="Accuracy test (%)", ylim=(0, 105), title="Accuracy theo lượng dữ liệu")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save(fig, path)


def plot_error_ratio(core, path):
    """Tỉ lệ lỗi và số lần ViT sai nhiều hơn ResNet."""
    mean = {(m, f): np.mean(seed_accs(core, m, f)) for m in NAMES for f in FRACS}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    width = 0.36
    for k, model in enumerate(("resnet", "vit")):
        errs = [100 - mean[(model, f)] for f in FRACS]
        bars = axes[0].bar(np.arange(3) + (k - 0.5) * width, errs, width, color=COLORS[model], label=NAMES[model])
        axes[0].bar_label(bars, fmt="%.1f", fontsize=8)
    axes[0].set_xticks(range(3), [f"{f}%" for f in FRACS])
    axes[0].set(title="Tỉ lệ lỗi trên tập test (%)", xlabel="Dữ liệu train")
    axes[0].legend()
    ratio = [(100 - mean[("vit", f)]) / (100 - mean[("resnet", f)]) for f in FRACS]
    axes[1].plot(range(3), ratio, marker="o", color="tab:red")
    for i, r in enumerate(ratio):
        axes[1].annotate(f"{r:.2f}", (i, r), textcoords="offset points", xytext=(0, 8), ha="center")
    axes[1].axhline(1, color="gray", ls="--", lw=1)
    axes[1].set_xticks(range(3), [f"{f}%" for f in FRACS])
    axes[1].set(title="Lỗi của ViT chia lỗi của ResNet", xlabel="Dữ liệu train", ylim=(0.8, max(ratio) + 0.4))
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    save(fig, path)


def plot_class_curves(core, path):
    """Accuracy từng lớp theo mức dữ liệu, và trung bình theo nhóm."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    palette = plt.get_cmap("tab10")
    acc = {(m, f): class_acc(core, m, f) for m in NAMES for f in FRACS}
    for ax, model in zip(axes[:2], ("resnet", "vit")):
        for i, name in enumerate(CLASSES):
            style = "-" if i in VEHICLES else "--"
            ax.plot(range(3), [acc[(model, f)][i] for f in FRACS], style, marker="o", ms=3,
                    color=palette(i), label=name)
        ax.set_title(f"{NAMES[model]}: từng lớp")
    for model in ("resnet", "vit"):
        for label, idx, style in (("phương tiện", VEHICLES, "-"), ("động vật", ANIMALS, "--")):
            axes[2].plot(range(3), [acc[(model, f)][idx].mean() for f in FRACS], style, marker="o",
                         color=COLORS[model], label=f"{NAMES[model]}, {label}")
    axes[2].set_title("Trung bình theo nhóm")
    for ax in axes:
        ax.set_xticks(range(3), [f"{f}%" for f in FRACS])
        ax.set_xlabel("Dữ liệu train")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy test (%)")
    axes[0].legend(fontsize=7, ncol=2)
    axes[2].legend(fontsize=8)
    save(fig, path)


def plot_class_heatmap(core, path):
    """Accuracy theo lớp cho mọi mô hình và mức dữ liệu."""
    cols = [(m, f) for f in FRACS for m in ("resnet", "vit")]
    data = np.array([class_acc(core, m, f) for m, f in cols]).T
    fig, ax = plt.subplots(figsize=(7.5, 5))
    image = ax.imshow(data, cmap="RdYlGn", vmin=40, vmax=100, aspect="auto")
    ax.set_xticks(range(len(cols)), [f"{NAMES[m]}\n{f}%" for m, f in cols], fontsize=8)
    ax.set_yticks(range(10), CLASSES)
    for i in range(10):
        for j in range(len(cols)):
            ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Accuracy (%)")
    ax.set_title("Accuracy theo lớp")
    save(fig, path)


def plot_confusion_diff(core, path):
    """Chỗ ViT nhầm nhiều hơn (đỏ) hoặc ít hơn (xanh) ResNet, tính theo điểm %."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, frac in zip(axes, (10, 100)):
        norm = {}
        for model in NAMES:
            cm = confusion(core, model, frac).astype(float)
            norm[model] = 100 * cm / cm.sum(axis=1, keepdims=True)
        diff = norm["vit"] - norm["resnet"]
        np.fill_diagonal(diff, 0)
        limit = max(5, np.abs(diff).max())
        image = ax.imshow(diff, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_xticks(range(10), CLASSES, rotation=60, fontsize=7)
        ax.set_yticks(range(10), CLASSES, fontsize=7)
        ax.set_title(f"ViT $-$ ResNet, {frac}% dữ liệu")
        for i in range(10):
            for j in range(10):
                if abs(diff[i, j]) >= 1.5:
                    ax.text(j, i, f"{diff[i, j]:+.0f}", ha="center", va="center", fontsize=6.5)
        ax.set_xlabel("Nhãn dự đoán")
        if frac == 10:
            ax.set_ylabel("Nhãn thật")
        fig.colorbar(image, ax=ax, fraction=0.046, label="điểm % nhầm thêm")
    save(fig, path)


def plot_top_confusions(core, path, k=6):
    """Các cặp nhầm nhiều nhất, số ảnh trung bình mỗi lượt."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, frac in zip(axes, (10, 100)):
        mats = {m: confusion(core, m, frac).astype(float) / len(core[(m, frac)]) for m in NAMES}
        for m in mats:
            np.fill_diagonal(mats[m], 0)
        score = mats["vit"] + mats["resnet"]
        order = np.argsort(-score, axis=None)[:k]
        pairs = list(zip(*np.unravel_index(order, score.shape)))[::-1]
        y = np.arange(len(pairs))
        for shift, model in ((-0.2, "resnet"), (0.2, "vit")):
            ax.barh(y + shift, [mats[model][t, p] for t, p in pairs], 0.4, color=COLORS[model], label=NAMES[model])
        ax.set_yticks(y, [f"{CLASSES[t]} → {CLASSES[p]}" for t, p in pairs])
        ax.set(title=f"Cặp nhầm nhiều nhất, {frac}% dữ liệu", xlabel="Số ảnh (trên 10.000 ảnh test)")
        ax.grid(axis="x", alpha=0.3)
        ax.legend()
    save(fig, path)


ABLATION_LABELS = {"augbasic": "augmentation cơ bản (bỏ RandAugment, mixup, CutMix)",
                   "w34wd0005": "nhỏ hơn (rộng 34, 3,16M), weight decay 0,0005"}


def plot_ablation(core, tagged, path):
    base = {(r["model"], r["frac"], r["seed"]): r for rs in core.values() for r in rs}
    items = []
    for r in sorted(tagged, key=lambda r: (r["tag"], r["model"], r["frac"], r["seed"])):
        b = base.get((r["model"], r["frac"], r["seed"]))
        if b is not None:
            label = f"{NAMES[r['model']]} {r['frac']}% (seed {r['seed']}): {ABLATION_LABELS.get(r['tag'], r['tag'])}"
            items.append((label, r["test_acc"] - b["test_acc"], r["model"]))
    if not items:
        return
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(items) + 1.4))
    y = np.arange(len(items))[::-1]
    bars = ax.barh(y, [d for _, d, _ in items], color=[COLORS[m] for _, _, m in items])
    ax.bar_label(bars, fmt="%+.2f", fontsize=8)
    ax.set_yticks(y, [label for label, _, _ in items], fontsize=7.5)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Thay đổi accuracy test so với lượt chính (điểm %)", title="Ablation")
    ax.grid(axis="x", alpha=0.3)
    ax.margins(x=0.15)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="report/tables")
    parser.add_argument("--figure-dir", default="report/figures")
    args = parser.parse_args()
    core, tagged = load_runs(args.results_dir)
    out, figs = Path(args.output_dir), Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    report = checks(core, tagged)
    (out / "kiem_tra_cheo.txt").write_text(report, encoding="utf-8")
    print(report)
    if "[LỖI]" in report:
        raise SystemExit("Dừng: kết quả chưa nhất quán.")

    write = lambda name, text: (out / name).write_text(text, encoding="utf-8")
    write("main_detail_table.tex", main_detail(core))
    scaling_tex, scaling_notes, acc_mean = scaling(core)
    write("scaling_table.tex", scaling_tex)
    class_tex, class_acc_map = per_class(core)
    write("per_class_table.tex", class_tex)
    group_tex, group_notes = groups(class_acc_map)
    write("group_table.tex", group_tex)
    ablation_tex, ablation_notes = ablation(core, tagged)
    write("ablation_detail.tex", ablation_tex)
    write("cost_table.tex", cost(core))

    lines = ["== Chênh lệch theo mức dữ liệu =="]
    for f in FRACS:
        r, v = acc_mean[("resnet", f)], acc_mean[("vit", f)]
        lines.append(f"{f}%: ResNet {r:.2f}, ViT {v:.2f}, chênh {r - v:.2f}")
    lines += ["", "== Tốc độ cải thiện theo dữ liệu =="] + scaling_notes
    lines.append(f"ViT 50% = {acc_mean[('vit', 50)]:.2f} so với ResNet 10% = {acc_mean[('resnet', 10)]:.2f}")
    lines += ["", "== Khoảng tin cậy 95% (Wilson, 10.000 ảnh test, một lượt) =="]
    for m in NAMES:
        for f in FRACS:
            a = acc_mean[(m, f)]
            lo, hi = wilson(a)
            lines.append(f"{NAMES[m]} {f}%: {a:.2f} [{lo:.2f}; {hi:.2f}]")
    lines += ["", "== Dao động giữa các seed (mức 10%) =="]
    for m in NAMES:
        vals = [r["test_acc"] for r in core[(m, 10)]]
        lines.append(f"{NAMES[m]}: {vals}, khoảng {max(vals) - min(vals):.2f} điểm")
    lines += ["", "== Nhóm lớp =="] + group_notes
    lines += ["", "== Tương quan hạng độ khó của lớp (Spearman) =="]
    for f in (10, 100):
        lines.append(f"{f}%: {spearman(class_acc_map[('resnet', f)], class_acc_map[('vit', f)]):.2f}")
    lines += ["", "== Lớp chênh nhiều nhất và ít nhất =="]
    for f in (10, 100):
        gap = class_acc_map[("resnet", f)] - class_acc_map[("vit", f)]
        order = np.argsort(-gap)
        lines.append(f"{f}%: " + ", ".join(f"{CLASSES[i]} {gap[i]:.1f}" for i in order[:3])
                     + " | nhỏ nhất " + ", ".join(f"{CLASSES[i]} {gap[i]:.1f}" for i in order[-2:]))
    lines += ["", "== Lớp khó nhất (accuracy thấp nhất) =="]
    for f in (10, 100):
        for m in NAMES:
            a = class_acc_map[(m, f)]
            lines.append(f"{NAMES[m]} {f}%: " + ", ".join(f"{CLASSES[i]} {a[i]:.1f}" for i in np.argsort(a)[:3]))
    lines += ["", "== Cặp nhầm nhiều nhất (số ảnh, trung bình mỗi seed) =="]
    for f in (10, 100):
        for m in NAMES:
            lines.append(f"{NAMES[m]} {f}%: " + ", ".join(f"{t}->{p} {n}" for t, p, n in top_confusions(core, m, f)))
    lines += ["", "== Ablation =="] + ablation_notes
    text = "\n".join(lines) + "\n"
    write("so_lieu_phan_tich.txt", text)
    print(text)

    plot_scaling(core, figs / "scaling.png")
    plot_per_class_gap(class_acc_map, figs / "per_class_gap.png")
    plot_confusions(core, figs / "confusion_matrices.png")
    plot_accuracy_bars(core, figs / "accuracy_bars.png")
    plot_error_ratio(core, figs / "error_ratio.png")
    plot_class_curves(core, figs / "class_curves.png")
    plot_class_heatmap(core, figs / "class_heatmap.png")
    plot_confusion_diff(core, figs / "confusion_diff.png")
    plot_top_confusions(core, figs / "top_confusions.png")
    plot_ablation(core, tagged, figs / "ablation.png")


if __name__ == "__main__":
    main()
