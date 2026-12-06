"""
Tests for src/eval.py (owner: Person 3).

Run from the repo root:  python -m pytest tests/test_eval.py -q
"""

import json

import pytest
import torch
from torch import nn

from src.eval import compute_metrics, evaluate, run_name, save_results


def example_kwargs(tmp_path, **changes):
    kwargs = dict(
        model="vit", frac=10, seed=0, val_acc=55.5,
        test_metrics=compute_metrics([0, 1, 1], [0, 1, 0]),
        num_params=1000, epochs=2, train_time_sec=3.5,
        config={"lr": 0.001}, results_dir=tmp_path,
    )
    kwargs.update(changes)
    return kwargs


def test_run_name():
    assert run_name("vit", 10, 0) == "vit_f10_s0"
    assert run_name("vit", 100, 1, "patch8") == "vit_f100_s1_patch8"


def test_compute_metrics_matches_hand_count():
    m = compute_metrics([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], num_classes=3)
    assert m["accuracy"] == pytest.approx(60.0)
    # Rows are true classes, columns are predictions.
    assert m["confusion_matrix"] == [[1, 1, 0], [1, 2, 0], [0, 0, 0]]
    assert m["per_class_acc"][:2] == pytest.approx([50.0, 200 / 3])
    assert m["per_class_acc"][2] is None


@pytest.mark.parametrize("labels, preds", [
    ([], []), ([0, 1], [0]), ([0, 10], [0, 1]), ([0, 1], [-1, 1]),
])
def test_compute_metrics_rejects_bad_input(labels, preds):
    with pytest.raises(ValueError):
        compute_metrics(labels, preds)


class AlwaysClass(nn.Module):
    """Predicts one class; records whether it was in eval mode."""

    def __init__(self, cls):
        super().__init__()
        self.cls = cls
        self.modes = []

    def forward(self, x):
        self.modes.append(self.training)
        logits = torch.zeros(len(x), 10)
        logits[:, self.cls] = 1
        return logits


def test_evaluate_uses_eval_mode_all_batches_and_restores_mode():
    loader = [(torch.zeros(4, 3), torch.tensor([2, 2, 2, 0])),
              (torch.zeros(2, 3), torch.tensor([2, 1]))]
    model = AlwaysClass(2).train()
    metrics = evaluate(model, loader)
    assert metrics["accuracy"] == pytest.approx(100 * 4 / 6)
    assert model.modes == [False, False]
    assert model.training


def test_save_results_writes_expected_file(tmp_path):
    path = save_results(**example_kwargs(tmp_path))
    record = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "vit_f10_s0.json"
    assert record["run"] == "vit_f10_s0"
    assert record["tag"] is None
    assert record["test_acc"] == pytest.approx(200 / 3)
    assert record["config"] == {"lr": 0.001}


def test_save_results_never_overwrites_by_default(tmp_path):
    path = save_results(**example_kwargs(tmp_path))
    with pytest.raises(FileExistsError):
        save_results(**example_kwargs(tmp_path, val_acc=1.0))
    assert json.loads(path.read_text(encoding="utf-8"))["val_acc"] == 55.5
    save_results(**example_kwargs(tmp_path, val_acc=1.0, overwrite=True))
    assert json.loads(path.read_text(encoding="utf-8"))["val_acc"] == 1.0


def test_tag_keeps_ablation_in_separate_file(tmp_path):
    core = save_results(**example_kwargs(tmp_path))
    ablation = save_results(**example_kwargs(tmp_path, tag="patch8"))
    assert core != ablation and core.exists() and ablation.exists()


@pytest.mark.parametrize("changes, error", [
    ({"val_acc": 101}, ValueError),
    ({"tag": "patch_8"}, ValueError),
    ({"config": {"bad": object()}}, TypeError),
])
def test_save_results_bad_input_leaves_no_file(tmp_path, changes, error):
    with pytest.raises(error):
        save_results(**example_kwargs(tmp_path, **changes))
    assert not list(tmp_path.iterdir())
