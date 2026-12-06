"""
Build tables and the learning curve from results/*.json (owner: Person 3).

Run from the repo root:  python scripts/make_tables.py

Outputs in --output-dir (default: the results folder):
  summary.csv                 one row per run
  main_table.tex              core runs (no tag): test accuracy per fraction
  ablation_table.tex          tagged runs next to their untagged baseline
  figures/learning_curve.png  core runs only
The .tex tables need \\usepackage{booktabs}.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt
import numpy as np

FIELDS = ["run", "model", "frac", "seed", "tag", "val_acc", "test_acc",
          "num_params", "epochs", "train_time_sec"]
DISPLAY = {"vit": "ViT", "resnet": "ResNet"}


def load_results(results_dir):
    """Read run files. JSON files without a "run" key are skipped."""
    records = []
    for path in sorted(Path(results_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "run" not in data:
            print(f"skip {path.name}: not a run result")
            continue
        missing = [key for key in FIELDS if key not in data]
        if missing:
            raise ValueError(f"{path.name} is missing {missing}")
        expected = f"{data['model']}_f{data['frac']}_s{data['seed']}"
        if data["tag"]:
            expected += f"_{data['tag']}"
        # Catches copied or hand-renamed files that would be counted twice.
        if not path.stem == data["run"] == expected:
            raise ValueError(
                f"{path.name}: file name, run '{data['run']}' and fields "
                f"('{expected}') do not match"
            )
        records.append(data)
    return records


def aggregate(records):
    """Core runs only: {(model, frac): (mean, sample std or None, n)}."""
    groups = defaultdict(list)
    for r in records:
        if not r["tag"]:
            groups[(r["model"], r["frac"])].append(r["test_acc"])
    return {
        key: (float(np.mean(v)),
              float(np.std(v, ddof=1)) if len(v) > 1 else None,
              len(v))
        for key, v in groups.items()
    }


def find_warnings(records):
    """Things that would make the comparison unfair or confusing."""
    core = [r for r in records if not r["tag"]]
    warnings = []
    params = {}
    for model in sorted({r["model"] for r in core}):
        values = {r["num_params"] for r in core if r["model"] == model}
        if len(values) > 1:
            warnings.append(f"{model}: core runs have different num_params "
                            f"{sorted(values)}")
        params[model] = max(values)
    if len(params) > 1:
        gap = (max(params.values()) - min(params.values())) / max(params.values())
        if gap > 0.05:
            warnings.append(f"parameter counts differ by {gap:.1%} (> 5%): {params}")
    for frac in sorted({r["frac"] for r in core}):
        epochs = {r["epochs"] for r in core if r["frac"] == frac}
        if len(epochs) > 1:
            warnings.append(f"frac {frac}: core runs use different epochs "
                            f"{sorted(epochs)}")
    return warnings


def write_csv(records, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda r: (
            r["model"], r["frac"], r["tag"] or "", r["seed"])))


def latex_table(header, rows):
    lines = [r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}",
             r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main_table(stats):
    models = sorted({m for m, _ in stats})
    fracs = sorted({f for _, f in stats})
    rows = []
    for model in models:
        row = [DISPLAY.get(model, model)]
        for frac in fracs:
            if (model, frac) not in stats:
                row.append("--")
                continue
            mean, std, n = stats[(model, frac)]
            cell = f"{mean:.2f}"
            if std is not None:
                cell += rf" $\pm$ {std:.2f}"
            row.append(f"{cell} ($n{{=}}{n}$)")
        rows.append(row)
    return latex_table(["Model"] + [rf"{f}\%" for f in fracs], rows)


def ablation_table(records):
    """Each tagged run is compared with the untagged run of the same seed."""
    base = {(r["model"], r["frac"], r["seed"]): r["test_acc"]
            for r in records if not r["tag"]}
    rows = []
    for r in sorted((r for r in records if r["tag"]),
                    key=lambda r: (r["model"], r["frac"], r["tag"], r["seed"])):
        ref = base.get((r["model"], r["frac"], r["seed"]))
        rows.append([
            DISPLAY.get(r["model"], r["model"]), rf"{r['frac']}\%",
            str(r["seed"]), r["tag"], f"{r['test_acc']:.2f}",
            "--" if ref is None else f"{ref:.2f}",
            "--" if ref is None else f"{r['test_acc'] - ref:+.2f}",
        ])
    header = ["Model", "Data", "Seed", "Ablation", "Test", "Baseline", "Diff."]
    return latex_table(header, rows)


def plot_learning_curve(stats, path):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for model, marker in zip(sorted({m for m, _ in stats}), "os^D"):
        fracs = sorted(f for m, f in stats if m == model)
        means = [stats[(model, f)][0] for f in fracs]
        # No error bar where there is only one seed.
        errors = [stats[(model, f)][1] or np.nan for f in fracs]
        ax.errorbar(fracs, means, yerr=errors, marker=marker, capsize=3,
                    label=DISPLAY.get(model, model))
    ax.set_xlabel("Training data (%)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xticks(sorted({f for _, f in stats}))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", help="default: same as --results-dir")
    args = parser.parse_args(argv)

    records = load_results(args.results_dir)
    if not records:
        raise SystemExit(f"No run results in {args.results_dir}")
    out = Path(args.output_dir or args.results_dir)
    out.mkdir(parents=True, exist_ok=True)

    for message in find_warnings(records):
        print("WARNING:", message)

    write_csv(records, out / "summary.csv")
    stats = aggregate(records)
    if stats:
        (out / "main_table.tex").write_text(main_table(stats), encoding="utf-8")
        plot_learning_curve(stats, out / "figures" / "learning_curve.png")
    if any(r["tag"] for r in records):
        (out / "ablation_table.tex").write_text(ablation_table(records),
                                                encoding="utf-8")
    print(f"{len(records)} runs -> {out}")


if __name__ == "__main__":
    main()
