"""
Tests for src/data.py (owner: Person 3).

Run from the repo root:  python -m pytest tests/test_data.py -q
Tests marked needs_data are skipped until CIFAR-10 is in data/raw.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler
from torchvision.datasets import CIFAR10

from src.data import get_dataloaders, load_splits, make_splits

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "splits"
PER_CLASS = {"val": 500, "train_10": 450, "train_50": 2250, "train_100": 4500}

needs_data = pytest.mark.skipif(
    not (RAW_DIR / "cifar-10-batches-py").exists(),
    reason="CIFAR-10 not downloaded",
)


def fake_labels():
    """Shuffled labels with 5000 images per class, like CIFAR-10 train."""
    return np.random.default_rng(0).permutation(np.repeat(np.arange(10), 5000))


def check_splits(splits, labels):
    for name, per_class in PER_CLASS.items():
        counts = np.bincount(labels[splits[name]], minlength=10)
        assert (counts == per_class).all(), name
        assert len(set(splits[name])) == len(splits[name]), name
    assert set(splits["train_10"]) < set(splits["train_50"])
    assert set(splits["train_50"]) < set(splits["train_100"])
    assert not set(splits["val"]) & set(splits["train_100"])


def loaders(frac=10, seed=0, aug="strong"):
    return get_dataloaders(frac, seed, aug, num_workers=0,
                           root=str(RAW_DIR), split_dir=SPLIT_DIR)


# ---------------------------------------------------------------- splits

def test_make_splits_is_correct_and_deterministic():
    labels = fake_labels()
    splits = make_splits(labels)
    check_splits(splits, labels)
    assert splits == make_splits(labels)


def test_load_splits_creates_then_reads_saved_files(tmp_path):
    labels = fake_labels()
    first = load_splits(labels, tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 4
    # Different labels prove the second call reads files, not regenerates.
    assert load_splits(labels[::-1], tmp_path) == first


def test_load_splits_rejects_incomplete_folder(tmp_path):
    labels = fake_labels()
    load_splits(labels, tmp_path)
    (tmp_path / "val.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_splits(labels, tmp_path)
    assert not (tmp_path / "val.json").exists()


@needs_data
def test_committed_splits_match_real_labels():
    # Fail instead of silently creating new files if the JSONs are gone.
    assert all((SPLIT_DIR / f"{name}.json").exists() for name in PER_CLASS)
    labels = np.array(CIFAR10(str(RAW_DIR), train=True).targets)
    check_splits(load_splits(labels, SPLIT_DIR), labels)


# ---------------------------------------------------------------- loaders

@pytest.mark.parametrize("frac, aug", [(5, "basic"), (10, "stong")])
def test_bad_arguments_raise(frac, aug):
    with pytest.raises(ValueError):
        get_dataloaders(frac, 0, aug)


@needs_data
@pytest.mark.parametrize("frac, size", [(10, 4500), (50, 22500), (100, 45000)])
def test_loader_sizes_and_batch_shape(frac, size):
    train, val, test = loaders(frac=frac)
    assert [len(d.dataset) for d in (train, val, test)] == [size, 5000, 10000]
    for loader in (train, val, test):
        x, y = next(iter(loader))
        assert x.shape == (128, 3, 32, 32)
        assert y.shape == (128,)


@needs_data
def test_only_train_is_shuffled():
    train, val, test = loaders()
    assert isinstance(train.sampler, RandomSampler)
    assert isinstance(val.sampler, SequentialSampler)
    assert isinstance(test.sampler, SequentialSampler)


@needs_data
def test_val_and_test_have_no_augmentation():
    _, val, test = loaders()
    for loader in (val, test):
        # Random transforms would give different tensors on a second read.
        for i in range(10):
            assert torch.equal(loader.dataset[i][0], loader.dataset[i][0])


@needs_data
def test_seed_controls_shuffle_only():
    def order(seed):
        return list(loaders(seed=seed)[0].sampler)

    assert order(0) == order(0)
    assert order(0) != order(1)
    assert loaders(seed=0)[0].dataset.indices == loaders(seed=1)[0].dataset.indices


# ---------------------------------------------------------------- other datasets

def test_cifar100_style_splits_have_50_val_and_45_train_per_class():
    labels = np.random.default_rng(1).permutation(np.repeat(np.arange(100), 500))
    splits = make_splits(labels, num_classes=100, val_per_class=50)
    expected = {"val": 50, "train_10": 45, "train_50": 225, "train_100": 450}
    for name, per_class in expected.items():
        assert (np.bincount(labels[splits[name]], minlength=100) == per_class).all(), name
    assert set(splits["train_10"]) < set(splits["train_50"]) < set(splits["train_100"])
    assert not set(splits["val"]) & set(splits["train_100"])


def test_default_splits_are_unchanged_for_cifar10():
    labels = fake_labels()
    assert make_splits(labels) == make_splits(labels, num_classes=10, val_per_class=500)


def fake_tiny_imagenet(root, wnids=("n01", "n02"), per_class=3):
    from PIL import Image

    base = root / "tiny-imagenet-200"
    (base / "val" / "images").mkdir(parents=True)
    (base / "wnids.txt").write_text("\n".join(wnids))
    lines = []
    for c, wnid in enumerate(wnids):
        folder = base / "train" / wnid / "images"
        folder.mkdir(parents=True)
        for i in range(per_class):
            Image.new("RGB", (64, 64), (c * 100, i, 0)).save(folder / f"{wnid}_{i}.JPEG")
            name = f"val_{c}_{i}.JPEG"
            Image.new("RGB", (64, 64)).save(base / "val" / "images" / name)
            lines.append(f"{name}\t{wnid}\t0\t0\t63\t63")
    (base / "val" / "val_annotations.txt").write_text("\n".join(lines))


def test_tiny_imagenet_reads_train_and_labelled_val(tmp_path):
    from src.data import TinyImageNet, build_transform, dataset_info

    fake_tiny_imagenet(tmp_path)
    info = dataset_info("tiny_imagenet")
    transform = build_transform("strong", info["mean"], info["std"], info["image_size"])
    train = TinyImageNet(tmp_path, train=True, transform=transform)
    test = TinyImageNet(tmp_path, train=False)
    assert len(train) == 6 and train.targets == [0, 0, 0, 1, 1, 1]
    assert sorted(test.targets) == [0, 0, 0, 1, 1, 1]
    image, label = train[4]
    assert tuple(image.shape) == (3, 64, 64) and label == 1


def test_tiny_imagenet_missing_folder_raises(tmp_path):
    from src.data import TinyImageNet

    with pytest.raises(FileNotFoundError):
        TinyImageNet(tmp_path, train=True)


def test_unknown_dataset_raises():
    with pytest.raises(ValueError):
        get_dataloaders(10, 0, "strong", dataset="mnist")
