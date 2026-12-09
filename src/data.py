import json
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision.datasets.utils import download_and_extract_archive

SPLIT_SEED = 42
VAL_PER_CLASS = 500
FRACS = (10, 50, 100)
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

TINY_URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
TINY_DIR = "tiny-imagenet-200"

# Per-dataset settings. CIFAR-10 keeps its original split folder so the
# committed splits stay valid; other datasets get a subfolder of their own.
DATASETS = {
    "cifar10": {
        "num_classes": 10, "image_size": 32, "val_per_class": VAL_PER_CLASS,
        "mean": MEAN, "std": STD, "split_subdir": "",
    },
    "cifar100": {
        "num_classes": 100, "image_size": 32, "val_per_class": 50,
        "mean": (0.5071, 0.4865, 0.4409), "std": (0.2673, 0.2564, 0.2762),
        "split_subdir": "cifar100",
    },
    "tiny_imagenet": {
        "num_classes": 200, "image_size": 64, "val_per_class": 50,
        "mean": (0.4802, 0.4481, 0.3975), "std": (0.2770, 0.2691, 0.2821),
        "split_subdir": "tiny_imagenet",
    },
}


def dataset_info(name):
    """Settings of a dataset: num_classes, image_size, val_per_class, mean, std."""
    if name not in DATASETS:
        raise ValueError(f"dataset must be one of {tuple(DATASETS)}, got {name!r}")
    return DATASETS[name]


def make_splits(labels, seed=SPLIT_SEED, num_classes=10, val_per_class=VAL_PER_CLASS):
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    splits = {"val": [], **{f"train_{f}": [] for f in FRACS}}
    for c in range(num_classes):
        idx = rng.permutation(np.where(labels == c)[0])
        val, pool = idx[:val_per_class], idx[val_per_class:]
        splits["val"] += val.tolist()
        for f in FRACS:
            splits[f"train_{f}"] += pool[: len(pool) * f // 100].tolist()
    return {k: sorted(v) for k, v in splits.items()}


def load_splits(labels, split_dir="data/splits", num_classes=10,
                val_per_class=VAL_PER_CLASS):
    """Load the saved splits, creating them only if none exist yet."""
    split_dir = Path(split_dir)
    names = ["val"] + [f"train_{f}" for f in FRACS]
    paths = {name: split_dir / f"{name}.json" for name in names}
    missing = [name for name in names if not paths[name].exists()]

    if not missing:
        splits = {}
        for name in names:
            with open(paths[name], encoding="utf-8") as file:
                splits[name] = json.load(file)
        return splits

    if len(missing) < len(names):
        raise FileNotFoundError(
            f"Incomplete splits in {split_dir}, missing: {missing}. "
            "Restore them from git instead of regenerating."
        )

    splits = make_splits(labels, num_classes=num_classes, val_per_class=val_per_class)
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        with open(paths[name], "w", encoding="utf-8") as file:
            json.dump(splits[name], file)
    return splits


class TinyImageNet(Dataset):
    """
    Tiny-ImageNet-200: 64x64 images, 200 classes, 500 train images per class.

    The official test set has no labels, so train=False returns the labelled
    official validation set (50 images per class), used here as the test set.
    """

    def __init__(self, root, train=True, transform=None, download=False):
        self.base = Path(root) / TINY_DIR
        if download and not (self.base / "wnids.txt").exists():
            download_and_extract_archive(TINY_URL, download_root=str(root))
        if not (self.base / "wnids.txt").exists():
            raise FileNotFoundError(
                f"Tiny-ImageNet not found in {self.base}; use download=True "
                f"or unzip {TINY_URL} into {root}."
            )
        self.transform = transform
        wnids = (self.base / "wnids.txt").read_text().split()
        self.classes = wnids
        index = {wnid: i for i, wnid in enumerate(wnids)}

        if train:
            self.samples = [
                (path, index[wnid])
                for wnid in wnids
                for path in sorted((self.base / "train" / wnid / "images").glob("*.JPEG"))
            ]
        else:
            lines = (self.base / "val" / "val_annotations.txt").read_text().splitlines()
            self.samples = [
                (self.base / "val" / "images" / line.split("\t")[0], index[line.split("\t")[1]])
                for line in sorted(lines) if line.strip()
            ]
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_transform(aug=None, mean=MEAN, std=STD, image_size=32):
    steps = []
    if aug is not None:
        steps += [T.RandomCrop(image_size, padding=image_size // 8), T.RandomHorizontalFlip()]
    if aug == "strong":
        steps.append(T.RandAugment())
    steps += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(steps)


def load_raw(dataset, root, train, transform, download=True):
    """One split of the raw dataset (train or test) with the given transform."""
    if dataset == "cifar10":
        return CIFAR10(root, train=train, download=download, transform=transform)
    if dataset == "cifar100":
        return CIFAR100(root, train=train, download=download, transform=transform)
    return TinyImageNet(root, train=train, download=download, transform=transform)


def get_dataloaders(frac, seed, aug, batch_size=128, num_workers=2,
                    root="data/raw", split_dir="data/splits", dataset="cifar10"):
    """
    Return (train, val, test) loaders.

    frac: 10, 50 or 100. aug: "basic" or "strong" (train set only).
    seed: controls the training shuffle only, never the data split.
    dataset: "cifar10" (default), "cifar100" or "tiny_imagenet". Splits of
    other datasets than CIFAR-10 are saved in split_dir/<dataset>/.
    """
    if frac not in FRACS:
        raise ValueError(f"frac must be one of {FRACS}, got {frac!r}")
    if aug not in ("basic", "strong"):
        raise ValueError(f"aug must be 'basic' or 'strong', got {aug!r}")
    info = dataset_info(dataset)
    norm = {"mean": info["mean"], "std": info["std"], "image_size": info["image_size"]}

    # Two views of the same train images: augmented for train, clean for val.
    train_full = load_raw(dataset, root, True, build_transform(aug, **norm))
    val_full = load_raw(dataset, root, True, build_transform(**norm), download=False)
    test_set = load_raw(dataset, root, False, build_transform(**norm))

    splits = load_splits(train_full.targets, Path(split_dir) / info["split_subdir"],
                         info["num_classes"], info["val_per_class"])
    train_set = Subset(train_full, splits[f"train_{frac}"])
    val_set = Subset(val_full, splits["val"])

    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, shuffle=True,
                              generator=generator, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "cifar10"
    info = dataset_info(name)
    data = load_raw(name, "data/raw", True, None)
    splits = load_splits(data.targets, Path("data/splits") / info["split_subdir"],
                         info["num_classes"], info["val_per_class"])
    for split, idx in splits.items():
        print(split, len(idx))

    loaders = get_dataloaders(frac=10, seed=0, aug="strong", dataset=name)
    for split, loader in zip(("train", "val", "test"), loaders):
        x, y = next(iter(loader))
        print(split, len(loader.dataset), tuple(x.shape))
