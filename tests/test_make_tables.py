"""
Tests for scripts/make_tables.py (owner: Person 3).

All results here are fake and written to a temporary folder.
"""

import csv
import importlib.util
from pathlib import Path

import pytest

from src.eval import compute_metrics, save_results

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_tables.py"
spec = importlib.util.spec_from_file_location("make_tables", SCRIPT)
make_tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_tables)


def fake_run(folder, model, frac, seed, acc, tag=None, params=1000, epochs=5):
    metrics = compute_metrics([0, 1], [0, 1])
    metrics["accuracy"] = acc
    return save_results(
        model=model, frac=frac, seed=seed, tag=tag, val_acc=acc,
        test_metrics=metrics, num_params=params, epochs=epochs,
        train_time_sec=1.0, config={}, results_dir=folder,
    )


def test_aggregate_ignores_ablations_and_uses_sample_std(tmp_path):
    for seed, acc in enumerate([60.0, 62.0, 64.0]):
        fake_run(tmp_path, "vit", 10, seed, acc)
    fake_run(tmp_path, "vit", 10, 0, 10.0, tag="augbasic")
    fake_run(tmp_path, "vit", 50, 0, 70.0)
    stats = make_tables.aggregate(make_tables.load_results(tmp_path))
    assert stats[("vit", 10)] == pytest.approx((62.0, 2.0, 3))
    assert stats[("vit", 50)] == (70.0, None, 1)


def test_main_creates_all_outputs(tmp_path):
    results, out = tmp_path / "results", tmp_path / "out"
    for model in ("vit", "resnet"):
        for frac in (10, 50, 100):
            fake_run(results, model, frac, 0, 50.0 + frac / 10)
    fake_run(results, "vit", 10, 0, 49.0, tag="patch8")
    make_tables.main(["--results-dir", str(results), "--output-dir", str(out)])

    with open(out / "summary.csv", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 7
    main_tex = (out / "main_table.tex").read_text(encoding="utf-8")
    assert "ViT" in main_tex and "ResNet" in main_tex and r"100\%" in main_tex
    assert "49.00" not in main_tex  # ablation stays out of the main table
    ablation = (out / "ablation_table.tex").read_text(encoding="utf-8")
    assert r"patch8 & 49.00 & 51.00 & -2.00 \\" in ablation
    assert (out / "figures" / "learning_curve.png").stat().st_size > 0


def test_missing_cell_shows_dash(tmp_path):
    fake_run(tmp_path, "vit", 10, 0, 60.0)
    fake_run(tmp_path, "resnet", 50, 0, 70.0)
    stats = make_tables.aggregate(make_tables.load_results(tmp_path))
    assert "--" in make_tables.main_table(stats)


def test_other_json_is_skipped_but_renamed_run_is_rejected(tmp_path):
    path = fake_run(tmp_path, "vit", 10, 0, 60.0)
    (tmp_path / "error_report.json").write_text("{}", encoding="utf-8")
    assert len(make_tables.load_results(tmp_path)) == 1
    (tmp_path / "vit_f10_s1.json").write_text(
        path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError):
        make_tables.load_results(tmp_path)


def test_warnings_for_unfair_comparison(tmp_path):
    fake_run(tmp_path, "vit", 10, 0, 60.0, params=3_200_000, epochs=5)
    fake_run(tmp_path, "resnet", 10, 0, 70.0, params=6_300_000, epochs=9)
    text = " ".join(make_tables.find_warnings(
        make_tables.load_results(tmp_path)))
    assert "> 5%" in text and "different epochs" in text


def test_empty_folder_stops_with_message(tmp_path):
    with pytest.raises(SystemExit):
        make_tables.main(["--results-dir", str(tmp_path)])
