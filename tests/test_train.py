"""
Tests for the --dataset option of src/train.py (owner: Person 3).

Run from the repo root:  python -m pytest tests/test_train.py -q
The end-to-end tests use small fake datasets, so no download is needed.
"""

import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import src.data as data
from src import train

ROOT = Path(__file__).resolve().parents[1]


def args(model="vit", dataset="cifar10", patch_size=None):
    return Namespace(model=model, dataset=dataset, patch_size=patch_size,
                     base_width=None, epochs=None, batch_size=None, aug=None,
                     warmup_epochs=None, num_workers=None, lr=None,
                     weight_decay=None, early_stopping=None)


@pytest.fixture
def in_repo(monkeypatch):
    monkeypatch.chdir(ROOT)


def count_params(model_name, model_config):
    model = train.build_model(model_name, model_config)
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------- configure

def test_cifar10_config_and_params_are_unchanged(in_repo):
    _, vit = train.configure(args("vit"))
    _, resnet = train.configure(args("resnet"))
    assert vit["num_classes"] == 10 and vit["image_size"] == 32 and vit["patch_size"] == 4
    assert resnet == {"base_width": 48, "num_classes": 10}
    assert count_params("vit", vit) == 6_350_602
    assert count_params("resnet", resnet) == 6_288_442


@pytest.mark.parametrize("dataset, classes, size", [
    ("cifar100", 100, 32), ("tiny_imagenet", 200, 64),
])
def test_classes_and_image_size_follow_the_dataset(in_repo, dataset, classes, size):
    _, vit = train.configure(args("vit", dataset))
    _, resnet = train.configure(args("resnet", dataset))
    assert vit["num_classes"] == resnet["num_classes"] == classes
    assert vit["image_size"] == size
    assert "image_size" not in resnet


def test_patch_size_option(in_repo):
    _, vit = train.configure(args("vit", "tiny_imagenet"))
    assert vit["patch_size"] == 8
    _, vit = train.configure(args("vit", "cifar100", patch_size=8))
    assert vit["patch_size"] == 8
    with pytest.raises(ValueError):
        train.configure(args("vit", "cifar100", patch_size=5))


def test_run_names_keep_datasets_apart():
    training = {"epochs": 50}
    names = {
        train.make_run_name(Namespace(dataset=d, model="vit", frac=10, seed=0, tag=None),
                            training)
        for d in ("cifar10", "cifar100", "tiny_imagenet")
    }
    assert names == {f"{d}_vit_f10_s0_e50" for d in ("cifar10", "cifar100", "tiny_imagenet")}


# ------------------------------------------------------------- end to end

class FakeCIFAR100:
    """Stands in for torchvision's CIFAR100: 55 train, 2 test images per class."""

    def __init__(self, root, train=True, download=False, transform=None):
        per_class = 55 if train else 2
        self.targets = [c for c in range(100) for _ in range(per_class)]
        rng = np.random.default_rng(0)
        self.images = rng.integers(0, 256, (len(self.targets), 32, 32, 3), dtype=np.uint8)
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        image = Image.fromarray(self.images[i])
        return self.transform(image), self.targets[i]


def fake_tiny_imagenet(root, classes=2, per_class=55):
    base = root / "tiny-imagenet-200"
    wnids = [f"n{c:08d}" for c in range(classes)]
    (base / "val" / "images").mkdir(parents=True)
    (base / "wnids.txt").write_text("\n".join(wnids))
    lines = []
    for c, wnid in enumerate(wnids):
        folder = base / "train" / wnid / "images"
        folder.mkdir(parents=True)
        for i in range(per_class):
            Image.new("RGB", (64, 64), (c * 100, i, 0)).save(folder / f"{wnid}_{i}.JPEG")
        for i in range(2):
            name = f"val_{c}_{i}.JPEG"
            Image.new("L", (64, 64), 50).save(base / "val" / "images" / name)  # grayscale
            lines.append(f"{name}\t{wnid}\t0\t0\t63\t63")
    (base / "val" / "val_annotations.txt").write_text("\n".join(lines))


def run_main(tmp_path, monkeypatch, *argv):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", *argv, "--epochs", "1",
                                      "--batch-size", "16", "--device", "cpu"])
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    train.main()


@pytest.mark.parametrize("model", ["vit", "resnet"])
def test_cifar100_run_writes_named_results(tmp_path, monkeypatch, model):
    monkeypatch.setattr(data, "CIFAR100", FakeCIFAR100)
    run_main(tmp_path, monkeypatch, "--model", model, "--frac", "100",
             "--seed", "0", "--dataset", "cifar100")

    record = json.loads((tmp_path / "results" / f"cifar100_{model}_f100_s0_e1.json").read_text())
    assert record["config"]["dataset"] == "cifar100"
    assert record["config"]["model"]["num_classes"] == 100
    assert len(record["confusion_matrix"]) == 100
    assert len(record["per_class_accuracy"]) == 100
    assert sum(map(sum, record["confusion_matrix"])) == 200
    assert (tmp_path / "checkpoints" / f"cifar100_{model}_f100_s0_e1.pt").exists()
    assert len(json.loads((tmp_path / "data/splits/cifar100/val.json").read_text())) == 5000


def test_tiny_imagenet_vit_run(tmp_path, monkeypatch):
    fake_tiny_imagenet(tmp_path / "data" / "raw")
    run_main(tmp_path, monkeypatch, "--model", "vit", "--frac", "100", "--seed", "0",
             "--dataset", "tiny_imagenet", "--patch-size", "8", "--tag", "patch8")

    record = json.loads(
        (tmp_path / "results/tiny_imagenet_vit_f100_s0_e1_patch8.json").read_text())
    assert record["config"]["model"]["image_size"] == 64
    assert record["config"]["model"]["patch_size"] == 8
    assert len(record["confusion_matrix"]) == 200
    assert sum(map(sum, record["confusion_matrix"])) == 4
