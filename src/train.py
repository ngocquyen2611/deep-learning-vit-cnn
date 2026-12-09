"""Train ViT or ResNet on the shared splits (CIFAR-10 by default)."""

import argparse
from contextlib import nullcontext
from importlib import import_module
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from .data import DATASETS, FRACS, dataset_info, get_dataloaders
from .eval import evaluate, run_name, save_results


TRAIN_DEFAULTS = {
    "epochs": 50,
    "batch_size": 128,
    "num_workers": 0,
    "lr": 0.0003,
    "weight_decay": 0.05,
    "warmup_epochs": 5,
    "min_lr_ratio": 0.05,
    "label_smoothing": 0.1,
    "mixup_alpha": 0.2,
    "cutmix_alpha": 1.0,
    "aug": "strong",
}


def read_yaml(path):
    if not path.is_file():
        return {}
    import yaml

    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    return config


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("resnet", "vit"))
    parser.add_argument("--frac", required=True, type=int, choices=FRACS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="cifar10",
                        help="Runs other than cifar10 are saved in results/<dataset>/")
    parser.add_argument("--patch-size", type=positive_int,
                        help="ViT patch size; must divide the image size")
    parser.add_argument("--aug", choices=("basic", "strong"))
    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tag", help="Alphanumeric suffix, e.g. smoke or augbasic")
    parser.add_argument("--wandb-project", default=os.getenv("WANDB_PROJECT"))
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    if args.tag and not (args.tag.isascii() and args.tag.isalnum()):
        parser.error("--tag must contain only ASCII letters and digits.")
    return args


def configure(args):
    base = read_yaml(Path("configs/base.yaml"))
    model_file = read_yaml(Path("configs") / f"{args.model}.yaml")
    training = {
        **TRAIN_DEFAULTS,
        **base.get("training", base.get("train", base)),
        **model_file.get("training", model_file.get("train", {})),
    }
    training.update(
        {key: getattr(args, key) for key in ("epochs", "batch_size", "aug")
         if getattr(args, key) is not None}
    )
    model_config = model_file.get(
        "model",
        {key: value for key, value in model_file.items()
         if key not in {"train", "training", "augmentation"}},
    )
    if args.model == "resnet":
        model_config = {"base_width": 48, **model_config}
    # Classes and image size always follow the dataset, whatever the YAML says.
    info = dataset_info(args.dataset)
    model_config = {**model_config, "num_classes": info["num_classes"]}
    if args.model == "vit":
        model_config["image_size"] = info["image_size"]
        if args.patch_size is not None:
            model_config["patch_size"] = args.patch_size
        if info["image_size"] % model_config.get("patch_size", 4):
            raise ValueError("patch_size must divide the image size "
                             f"{info['image_size']}.")
    elif args.patch_size is not None:
        raise ValueError("--patch-size only applies to --model vit.")
    if training["epochs"] < 1 or training["batch_size"] < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if training["warmup_epochs"] < 0 or not 0 < training["min_lr_ratio"] <= 1:
        raise ValueError("Use warmup_epochs >= 0 and 0 < min_lr_ratio <= 1.")
    if training["aug"] == "strong" and min(
        training["mixup_alpha"], training["cutmix_alpha"]
    ) <= 0:
        raise ValueError("Strong augmentation requires positive mixup and CutMix alpha.")
    return training, model_config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def lr_multiplier(epoch, epochs, warmup, minimum):
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, epochs - warmup - 1)
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2


def augment_batch(images, targets, config):
    if config["aug"] == "basic":
        return images, targets, 1.0

    order = torch.randperm(images.size(0), device=images.device)
    shuffled = images[order]
    if random.random() < 0.5:
        alpha = config["mixup_alpha"]
        weight = float(np.random.beta(alpha, alpha))
        return weight * images + (1 - weight) * shuffled, targets[order], weight

    alpha = config["cutmix_alpha"]
    weight = float(np.random.beta(alpha, alpha))
    height, width = images.shape[-2:]
    cut_ratio = math.sqrt(1 - weight)
    cut_size_x, cut_size_y = int(width * cut_ratio), int(height * cut_ratio)
    cx, cy = random.randrange(width), random.randrange(height)
    x0, x1 = max(0, cx - cut_size_x // 2), min(width, cx + (cut_size_x + 1) // 2)
    y0, y1 = max(0, cy - cut_size_y // 2), min(height, cy + (cut_size_y + 1) // 2)
    images[:, :, y0:y1, x0:x1] = shuffled[:, :, y0:y1, x0:x1]
    weight = 1 - (x1 - x0) * (y1 - y0) / (width * height)
    return images, targets[order], weight


def train_epoch(model, loader, optimizer, criterion, scaler, device, config):
    model.train()
    total_loss = 0.0
    total_examples = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        images, paired_targets, weight = augment_batch(images, targets, config)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)
            if weight < 1.0:
                loss = weight * loss + (1.0 - weight) * criterion(logits, paired_targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach().item() * targets.size(0)
        total_examples += targets.size(0)
    return total_loss / total_examples


def build_model(name, config):
    module = import_module(f".models.{name}", package=__package__)
    factory = getattr(module, f"build_{name}", None)
    if name == "vit" and factory is None:
        options = {key: value for key, value in config.items() if key != "name"}
        return module.VisionTransformer(**options)
    return factory(config)


def output_dirs(dataset):
    """CIFAR-10 keeps results/ and checkpoints/; other datasets get a subfolder,
    so the CIFAR-10 tables (which read results/*.json) never mix them in."""
    sub = "" if dataset == "cifar10" else dataset
    return Path("results") / sub, Path("checkpoints") / sub


def train(args, training, model_config, device, name, checkpoint_path, config, wandb_run):
    num_classes = model_config["num_classes"]
    results_dir, _ = output_dirs(args.dataset)
    model = build_model(args.model, model_config).to(device)
    num_params = sum(parameter.numel() for parameter in model.parameters())
    train_loader, val_loader, test_loader = get_dataloaders(
        frac=args.frac, seed=args.seed, aug=training["aug"],
        batch_size=training["batch_size"], num_workers=training["num_workers"],
        dataset=args.dataset,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"]
    )
    epochs = training["epochs"]
    warmup = min(training["warmup_epochs"], epochs - 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: lr_multiplier(epoch, epochs, warmup, training["min_lr_ratio"])
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=training["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    print(f"{name} | {args.dataset} | {device} | {num_params:,} parameters | {epochs} epochs", flush=True)
    start = time.perf_counter()
    best_val = -1.0
    temporary_path = checkpoint_path.with_suffix(".pt.tmp")
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss = train_epoch(model, train_loader, optimizer, criterion, scaler, device, training)
        val_acc = evaluate(model, val_loader, device, num_classes)["accuracy"]
        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_acc": best_val,
                "config": config,
            }, temporary_path)
            temporary_path.replace(checkpoint_path)

        print(f"Epoch {epoch}/{epochs} | loss {loss:.4f} | val {val_acc:.2f}%", flush=True)
        if wandb_run is not None:
            wandb_run.log({"train_loss": loss, "val_acc": val_acc, "lr": lr}, step=epoch)
        if epoch < epochs:
            scheduler.step()

    train_time = time.perf_counter() - start
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device, num_classes)
    path = save_results(
        model=args.model, frac=args.frac, seed=args.seed, tag=args.tag,
        val_acc=best_val, test_metrics=test_metrics, num_params=num_params,
        epochs=epochs, train_time_sec=train_time, config=config,
        results_dir=results_dir,
    )
    if wandb_run is not None:
        wandb_run.summary.update({"best_val_acc": best_val, "test_acc": test_metrics["accuracy"]})
    print(f"Best epoch {checkpoint['epoch']} | test {test_metrics['accuracy']:.2f}%")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Results: {path}")


def main():
    args = parse_args()
    training, model_config = configure(args)
    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        raise SystemExit("CUDA is unavailable in the active PyTorch environment.")
    use_cuda = args.device == "cuda" or (args.device == "auto" and cuda_available)
    device = torch.device("cuda" if use_cuda else "cpu")
    tag = args.tag or ("augbasic" if training["aug"] == "basic" else None)
    args.tag = tag
    config = {
        "train": training,
        "model": model_config,
        "model_name": args.model,
        "dataset": args.dataset,
        "frac": args.frac,
        "seed": args.seed,
        "device": str(device),
        "amp": use_cuda,
    }
    name = run_name(args.model, args.frac, args.seed, tag)
    results_dir, checkpoint_dir = output_dirs(args.dataset)
    checkpoint_path = checkpoint_dir / f"{name}.pt"
    result_path = results_dir / f"{name}.json"
    if checkpoint_path.exists() or result_path.exists():
        raise SystemExit(f"Output already exists for {name}. Use a different --tag.")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    lock = checkpoint_path.with_suffix(".lock")
    try:
        lock.mkdir()
    except FileExistsError:
        raise SystemExit(f"Run {name} is locked. Use a different --tag.") from None
    try:
        if checkpoint_path.exists() or result_path.exists():
            raise SystemExit(f"Output already exists for {name}. Use a different --tag.")
        run_context = nullcontext()
        if args.wandb_project:
            import wandb

            wandb_name = name if args.dataset == "cifar10" else f"{args.dataset}_{name}"
            run_context = wandb.init(project=args.wandb_project, name=wandb_name, config=config)
        with run_context as wandb_run:
            train(args, training, model_config, device, name, checkpoint_path, config, wandb_run)
    finally:
        checkpoint_path.with_suffix(".pt.tmp").unlink(missing_ok=True)
        lock.rmdir()


if __name__ == "__main__":
    main()
