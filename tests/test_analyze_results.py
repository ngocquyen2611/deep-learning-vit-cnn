import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "analyze_results", Path(__file__).parents[1] / "scripts" / "analyze_results.py")
ar = importlib.util.module_from_spec(SPEC)
sys.modules["analyze_results"] = ar
SPEC.loader.exec_module(ar)


def fake_run(model, frac, seed, per_class, params):
    # 1000 ảnh mỗi lớp, accuracy theo lớp lấy từ per_class
    cm = np.zeros((10, 10), dtype=int)
    for i, acc in enumerate(per_class):
        cm[i, i] = round(acc * 10)
        cm[i, (i + 1) % 10] = 1000 - cm[i, i]
    return {
        "run": f"{model}_f{frac}_s{seed}", "model": model, "frac": frac, "seed": seed,
        "tag": None, "val_acc": 80.0, "test_acc": 100 * np.trace(cm) / 10000,
        "per_class_acc": [cm[i, i] / 10 for i in range(10)],
        "confusion_matrix": cm.tolist(), "num_params": params, "epochs": 200,
        "train_time_sec": 60.0,
        "config": {"device": "cuda", "train": {k: 1 for k in (
            "lr", "weight_decay", "warmup_epochs", "batch_size", "label_smoothing",
            "mixup_alpha", "cutmix_alpha", "aug", "min_lr_ratio")}},
    }


@pytest.fixture
def core():
    result = {}
    for model, params, base in (("resnet", 1000, 90), ("vit", 1020, 80)):
        for frac in ar.FRACS:
            result[(model, frac)] = [fake_run(model, frac, 0, [base] * 10, params)]
    return result


def test_wilson_interval_contains_estimate_and_shrinks_with_n():
    low, high = ar.wilson(90.0)
    assert low < 90.0 < high
    low_small, high_small = ar.wilson(90.0, n=100)
    assert high_small - low_small > high - low


def test_spearman_perfect_and_reversed():
    values = np.arange(10.0)
    assert ar.spearman(values, values * 2) == pytest.approx(1.0)
    assert ar.spearman(values, -values) == pytest.approx(-1.0)


def test_checks_pass_on_consistent_runs(core):
    assert "[LỖI]" not in ar.checks(core, [])


def test_checks_flag_parameter_gap_and_wrong_accuracy(core):
    bad = copy.deepcopy(core)
    bad[("vit", 10)][0]["num_params"] = 2000
    assert "[LỖI] số tham số lệch" in ar.checks(bad, [])
    bad = copy.deepcopy(core)
    bad[("vit", 50)][0]["test_acc"] = 99.0
    assert "[LỖI] accuracy ghi trong file" in ar.checks(bad, [])


def test_checks_flag_missing_result(core):
    del core[("vit", 100)]
    core[("vit", 100)] = []
    assert "[LỖI] có kết quả ViT 100%" in ar.checks(core, [])


def test_all_figures_are_written(core, tmp_path):
    tagged = [dict(fake_run("vit", 10, 0, [70] * 10, 1020), tag="augbasic", run="vit_f10_s0_augbasic")]
    base = core[("vit", 10)][0]
    assert base["seed"] == 0
    ar.plot_scaling(core, tmp_path / "a.png")
    ar.plot_per_class_gap(
        {(m, f): ar.class_acc(core, m, f) for m in ar.NAMES for f in (10, 100)}, tmp_path / "b.png")
    ar.plot_confusions(core, tmp_path / "c.png")
    ar.plot_accuracy_bars(core, tmp_path / "d.png")
    ar.plot_error_ratio(core, tmp_path / "e.png")
    ar.plot_class_curves(core, tmp_path / "f.png")
    ar.plot_class_heatmap(core, tmp_path / "g.png")
    ar.plot_confusion_diff(core, tmp_path / "h.png")
    ar.plot_top_confusions(core, tmp_path / "i.png")
    ar.plot_ablation(core, tagged, tmp_path / "j.png")
    assert len(list(tmp_path.glob("*.png"))) == 10
