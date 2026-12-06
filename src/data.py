import json
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

SPLIT_SEED = 42
VAL_PER_CLASS = 500
FRACS = (10, 50, 100)
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def make_splits(labels, seed=SPLIT_SEED):
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    splits = {"val": [], **{f"train_{f}": [] for f in FRACS}}
    for c in range(10):
        idx = rng.permutation(np.where(labels == c)[0])
        val, pool = idx[:VAL_PER_CLASS], idx[VAL_PER_CLASS:]
        splits["val"] += val.tolist()
        for f in FRACS:
            splits[f"train_{f}"] += pool[: len(pool) * f // 100].tolist()
    return {k: sorted(v) for k, v in splits.items()}

def load_splits(labels, split_dir="data/splits"):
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

    splits = make_splits(labels)
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        with open(paths[name], "w", encoding="utf-8") as file:
            json.dump(splits[name], file)
    return splits

def build_transform(aug=None):
    steps = []
    if aug is not None:
        steps += [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()]
    if aug == "strong":
        steps.append(T.RandAugment())
    steps += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(steps)

def get_dataloaders(frac, seed, aug, batch_size=128, num_workers=2,
                    root="data/raw", split_dir="data/splits"):
    """
    Return (train, val, test) loaders.

    frac: 10, 50 or 100. aug: "basic" or "strong" (train set only).
    seed: controls the training shuffle only, never the data split.
    """
    if frac not in FRACS:
        raise ValueError(f"frac must be one of {FRACS}, got {frac!r}")
    if aug not in ("basic", "strong"):
        raise ValueError(f"aug must be 'basic' or 'strong', got {aug!r}")

    # Two views of the same 50k images: augmented for train, clean for val.
    train_full = CIFAR10(root, train=True, download=True,
                         transform=build_transform(aug))
    val_full = CIFAR10(root, train=True, transform=build_transform())
    test_set = CIFAR10(root, train=False, download=True,
                       transform=build_transform())

    splits = load_splits(train_full.targets, split_dir)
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
    dataset = CIFAR10("data/raw", train=True, download=True)
    splits = load_splits(dataset.targets)
    for name, idx in splits.items():
        print(name, len(idx))

    img, label = dataset[0]
    print(build_transform("strong")(img).shape, dataset.classes[label])

    loaders = get_dataloaders(frac=10, seed=0, aug="strong")
    for name, loader in zip(("train", "val", "test"), loaders):
        x, y = next(iter(loader))
        print(name, len(loader.dataset), tuple(x.shape))