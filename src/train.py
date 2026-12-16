"""Train ViT or ResNet on CIFAR-10, CIFAR-100 and Tiny ImageNet."""

import argparse
import csv
import json
import math
import os
import random
import time

from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import DATASETS, FRACS, dataset_info, get_dataloaders


# ============================================================
# Default configuration
# Priority: CLI > model YAML > base.yaml > TRAIN_DEFAULTS
# ============================================================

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
    "early_stopping": {
        "enabled": False,
        "min_epochs": 20,
        "patience": 10,
        "min_delta": 0.1,
    },
}


HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "lr",
    "epoch_time_sec",
    "training_time_sec",
    "global_step",
    "best_val_acc",
    "best_epoch",
]


# ============================================================
# Configuration
# ============================================================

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
        raise argparse.ArgumentTypeError(
            "must be a positive integer"
        )

    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--model",
        required=True,
        choices=("resnet", "vit"),
    )

    parser.add_argument(
        "--dataset",
        choices=tuple(DATASETS),
        default="cifar10",
    )

    parser.add_argument(
        "--frac",
        required=True,
        type=int,
        choices=FRACS,
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--aug",
        choices=("basic", "strong"),
    )

    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)

    parser.add_argument(
        "--patch-size",
        type=positive_int,
    )

    parser.add_argument(
        "--base-width",
        type=positive_int,
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )

    parser.add_argument(
        "--tag",
        help="Alphanumeric suffix, e.g. smoke or augbasic",
    )

    parser.add_argument(
        "--wandb-project",
        default=os.getenv("WANDB_PROJECT"),
    )

    parser.add_argument(
        "--early-stopping",
        action=argparse.BooleanOptionalAction,
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the last checkpoint of the same run.",
    )

    args = parser.parse_args()

    if not 0 <= args.seed < 2**32:
        parser.error(
            "--seed must be between 0 and 4294967295."
        )

    if args.tag and not (
        args.tag.isascii() and args.tag.isalnum()
    ):
        parser.error(
            "--tag must contain only ASCII letters and digits."
        )

    if args.patch_size is not None and args.model != "vit":
        parser.error("--patch-size is only valid for ViT.")

    if args.base_width is not None and args.model != "resnet":
        parser.error("--base-width is only valid for ResNet.")

    return args


def configure(args):
    base = read_yaml(Path("configs/base.yaml"))

    model_file = read_yaml(
        Path("configs") / f"{args.model}.yaml"
    )

    base_training = base.get(
        "training",
        base.get("train", base),
    )

    model_training = model_file.get(
        "training",
        model_file.get("train", {}),
    )

    # Defaults < base.yaml < model.yaml
    training = {
        **TRAIN_DEFAULTS,
        **base_training,
        **model_training,
    }

    # Merge nested Early Stopping settings separately.
    training["early_stopping"] = {
        **TRAIN_DEFAULTS["early_stopping"],
        **base.get("early_stopping", {}),
        **base_training.get("early_stopping", {}),
        **model_file.get("early_stopping", {}),
        **model_training.get("early_stopping", {}),
    }

    # CLI overrides YAML only when explicitly supplied.
    cli_keys = (
        "epochs",
        "batch_size",
        "warmup_epochs",
        "num_workers",
        "lr",
        "weight_decay",
        "aug",
    )

    training.update({
        key: getattr(args, key)
        for key in cli_keys
        if getattr(args, key) is not None
    })

    if args.early_stopping is not None:
        training["early_stopping"]["enabled"] = (
            args.early_stopping
        )

    model_config = dict(
        model_file.get(
            "model",
            {
                key: value
                for key, value in model_file.items()
                if key not in {
                    "train",
                    "training",
                    "augmentation",
                    "early_stopping",
                    "dataset_overrides",
                }
            },
        )
    )

    info = dataset_info(args.dataset)

    # Dataset-specific model overrides from YAML.
    overrides = model_file.get(
        "dataset_overrides", {}
    ).get(args.dataset, {})

    if args.model == "resnet":
        model_config = {
            "base_width": 48,
            **model_config,
            **overrides,
        }

        if args.base_width is not None:
            model_config["base_width"] = args.base_width

    elif args.model == "vit":
        model_config = {
            "patch_size": 4,
            **model_config,
            **overrides,
        }

        # Use 8x8 patches on 64x64 images unless YAML
        # provides a Tiny ImageNet-specific patch size.
        if (
            args.dataset == "tiny_imagenet"
            and "patch_size" not in overrides
        ):
            model_config["patch_size"] = 8

        if args.patch_size is not None:
            model_config["patch_size"] = args.patch_size

        model_config["image_size"] = info["image_size"]

        if (
            model_config["image_size"]
            % model_config["patch_size"] != 0
        ):
            raise ValueError(
                "Image size must be divisible by patch size."
            )

    # Number of classes always follows the dataset.
    model_config["num_classes"] = info["num_classes"]

    # Validate training configuration.
    if training["epochs"] < 1:
        raise ValueError("epochs must be positive.")

    if training["batch_size"] < 1:
        raise ValueError("batch_size must be positive.")

    if training["num_workers"] < 0:
        raise ValueError("num_workers must be non-negative.")

    if training["warmup_epochs"] < 0:
        raise ValueError("warmup_epochs must be non-negative.")

    if training["lr"] <= 0:
        raise ValueError("lr must be positive.")

    if training["weight_decay"] < 0:
        raise ValueError(
            "weight_decay must be non-negative."
        )

    if not 0 < training["min_lr_ratio"] <= 1:
        raise ValueError(
            "min_lr_ratio must be between 0 and 1."
        )

    if training["aug"] not in ("basic", "strong"):
        raise ValueError("Invalid augmentation mode.")

    if training["aug"] == "strong" and min(
        training["mixup_alpha"],
        training["cutmix_alpha"],
    ) <= 0:
        raise ValueError(
            "Strong augmentation requires positive "
            "Mixup and CutMix alpha."
        )

    early = training["early_stopping"]

    if early["patience"] < 1:
        raise ValueError("patience must be positive.")

    if early["min_epochs"] < 1:
        raise ValueError("min_epochs must be positive.")

    if early["min_delta"] < 0:
        raise ValueError("min_delta must be non-negative.")

    return training, model_config


# ============================================================
# Reproducibility
# ============================================================

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def get_rng_state(train_loader):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
        "loader": (
            train_loader.generator.get_state()
            if train_loader.generator is not None
            else None
        ),
    }


def restore_rng_state(state, train_loader):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])

    torch.set_rng_state(state["torch"].cpu())

    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state_all(
            [item.cpu() for item in state["cuda"]]
        )

    if (
        train_loader.generator is not None
        and state["loader"] is not None
    ):
        train_loader.generator.set_state(
            state["loader"].cpu()
        )


# ============================================================
# Learning rate scheduler
# ============================================================

def lr_multiplier(epoch, epochs, warmup, minimum):
    if epoch < warmup:
        return (epoch + 1) / warmup

    progress = (
        (epoch - warmup)
        / max(1, epochs - warmup - 1)
    )

    return (
        minimum
        + (1 - minimum)
        * (1 + math.cos(math.pi * progress))
        / 2
    )


# ============================================================
# Mixup and CutMix
# ============================================================

def augment_batch(images, targets, config):
    if config["aug"] == "basic":
        return images, targets, 1.0

    order = torch.randperm(
        images.size(0),
        device=images.device,
    )

    shuffled = images[order]

    # Mixup
    if random.random() < 0.5:
        alpha = config["mixup_alpha"]
        weight = float(np.random.beta(alpha, alpha))

        return (
            weight * images + (1 - weight) * shuffled,
            targets[order],
            weight,
        )

    # CutMix
    alpha = config["cutmix_alpha"]
    weight = float(np.random.beta(alpha, alpha))

    height, width = images.shape[-2:]

    cut_ratio = math.sqrt(1 - weight)

    cut_size_x = int(width * cut_ratio)
    cut_size_y = int(height * cut_ratio)

    cx = random.randrange(width)
    cy = random.randrange(height)

    x0 = max(0, cx - cut_size_x // 2)
    x1 = min(width, cx + (cut_size_x + 1) // 2)

    y0 = max(0, cy - cut_size_y // 2)
    y1 = min(height, cy + (cut_size_y + 1) // 2)

    images[:, :, y0:y1, x0:x1] = (
        shuffled[:, :, y0:y1, x0:x1]
    )

    weight = (
        1
        - (x1 - x0) * (y1 - y0)
        / (width * height)
    )

    return images, targets[order], weight


# ============================================================
# Training
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    device,
    config,
):
    model.train()

    total_loss = 0.0
    total_correct = 0.0
    total_examples = 0
    optimizer_steps = 0

    for images, targets in loader:

        images = images.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        images, paired_targets, weight = augment_batch(
            images,
            targets,
            config,
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            logits = model(images)

            loss = criterion(logits, targets)

            if weight < 1.0:
                loss = (
                    weight * loss
                    + (1.0 - weight)
                    * criterion(logits, paired_targets)
                )

        scaler.scale(loss).backward()

        previous_scale = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()

        # AMP may skip an optimizer update on overflow.
        if scaler.get_scale() >= previous_scale:
            optimizer_steps += 1

        batch_size = targets.size(0)

        total_loss += (
            loss.detach().item() * batch_size
        )

        # Weighted accuracy for Mixup/CutMix.
        predictions = logits.detach().argmax(dim=1)

        correct_a = (
            predictions == targets
        ).sum().item()

        correct_b = (
            predictions == paired_targets
        ).sum().item()

        total_correct += (
            weight * correct_a
            + (1 - weight) * correct_b
        )

        total_examples += batch_size

    if total_examples == 0:
        raise RuntimeError("Training loader is empty.")

    return {
        "loss": total_loss / total_examples,
        "accuracy": 100.0 * total_correct / total_examples,
        "optimizer_steps": optimizer_steps,
    }


# ============================================================
# Evaluation
# Supports 10, 100 and 200 classes.
# ============================================================

@torch.inference_mode()
def evaluate_epoch(
    model,
    loader,
    device,
    num_classes,
    detailed=False,
):
    model.eval()

    # Clean cross-entropy without label smoothing.
    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    confusion = (
        torch.zeros(
            (num_classes, num_classes),
            dtype=torch.long,
        )
        if detailed
        else None
    )

    for images, targets in loader:

        images = images.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        logits = model(images)

        loss = criterion(logits.float(), targets)

        predictions = logits.argmax(dim=1)

        total_loss += loss.item()

        total_correct += (
            predictions == targets
        ).sum().item()

        total_examples += targets.size(0)

        if detailed:
            indices = (
                targets.to(torch.long) * num_classes
                + predictions.to(torch.long)
            )

            batch_confusion = torch.bincount(
                indices,
                minlength=num_classes * num_classes,
            ).reshape(num_classes, num_classes)

            confusion += batch_confusion.cpu()

    if total_examples == 0:
        raise RuntimeError("Evaluation loader is empty.")

    metrics = {
        "loss": total_loss / total_examples,
        "accuracy": (
            100.0 * total_correct / total_examples
        ),
        "num_examples": total_examples,
    }

    if detailed:
        support = confusion.sum(dim=1)
        correct = confusion.diag()

        per_class = (
            100.0
            * correct.float()
            / support.clamp_min(1).float()
        )

        metrics["per_class_accuracy"] = (
            per_class.tolist()
        )

        metrics["confusion_matrix"] = (
            confusion.tolist()
        )

    return metrics


# ============================================================
# Model builder
# ============================================================

def build_model(name, config):
    module = import_module(
        f".models.{name}",
        package=__package__,
    )

    factory = getattr(
        module,
        f"build_{name}",
        None,
    )

    if name == "vit" and factory is None:

        options = {
            key: value
            for key, value in config.items()
            if key != "name"
        }

        return module.VisionTransformer(**options)

    if factory is None:
        raise ValueError(
            f"Model factory not found for {name}."
        )

    return factory(config)


# ============================================================
# Output utilities
# ============================================================

def make_run_name(args, training):
    name = (
        f"{args.dataset}_{args.model}"
        f"_f{args.frac}_s{args.seed}"
        f"_e{training['epochs']}"
    )

    if args.tag:
        name += f"_{args.tag}"

    return name


def make_output_paths(name):
    paths = {
        "best": Path("checkpoints") / f"{name}.pt",
        "last": Path("checkpoints") / f"{name}_last.pt",
        "result": Path("results") / f"{name}.json",
        "history": (
            Path("results/history") / f"{name}.csv"
        ),
        "log": (
            Path("results/logs") / f"{name}.log"
        ),
        "config": (
            Path("results/configs") / f"{name}.json"
        ),
    }

    for path in paths.values():
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    return paths


def log_message(message, path):
    print(message, flush=True)

    with path.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(message + "\n")
        file.flush()
        os.fsync(file.fileno())


def save_json(data, path):
    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

        file.flush()
        os.fsync(file.fileno())

    temporary.replace(path)


def save_checkpoint(data, path):
    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(data, temporary)
    temporary.replace(path)


def save_history_row(path, row):
    exists = path.exists() and path.stat().st_size > 0

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=HISTORY_FIELDS,
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)

        # Persist metrics after each completed epoch.
        file.flush()
        os.fsync(file.fileno())


def read_history(path):
    if not path.exists():
        return []

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def reconcile_history(path, completed_epoch):
    rows = read_history(path)

    # A crash may leave CSV rows beyond the last
    # fully saved checkpoint. Remove those rows.
    valid_rows = [
        row for row in rows
        if int(row["epoch"]) <= completed_epoch
    ]

    expected = list(
        range(1, completed_epoch + 1)
    )

    actual = [
        int(row["epoch"])
        for row in valid_rows
    ]

    if actual != expected:
        raise RuntimeError(
            "Training history does not match "
            "the last checkpoint."
        )

    temporary = path.with_suffix(".csv.tmp")

    with temporary.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=HISTORY_FIELDS,
        )

        writer.writeheader()
        writer.writerows(valid_rows)

        file.flush()
        os.fsync(file.fileno())

    temporary.replace(path)


# ============================================================
# Main training loop
# ============================================================

def train(
    args,
    training,
    model_config,
    device,
    name,
    paths,
    config,
    wandb_run,
):
    model = build_model(
        args.model,
        model_config,
    ).to(device)

    num_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    train_loader, val_loader, test_loader = (
        get_dataloaders(
            frac=args.frac,
            seed=args.seed,
            aug=training["aug"],
            batch_size=training["batch_size"],
            num_workers=training["num_workers"],
            dataset=args.dataset,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["lr"],
        weight_decay=training["weight_decay"],
    )

    epochs = training["epochs"]

    warmup = min(
        training["warmup_epochs"],
        epochs - 1,
    )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda epoch: lr_multiplier(
            epoch,
            epochs,
            warmup,
            training["min_lr_ratio"],
        ),
    )

    criterion = nn.CrossEntropyLoss(
        label_smoothing=training["label_smoothing"]
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    num_classes = model_config["num_classes"]

    early_config = training["early_stopping"]

    early_enabled = early_config["enabled"]

    best_val = -1.0
    best_epoch = 0
    early_reference = -1.0
    bad_epochs = 0

    start_epoch = 1
    global_step = 0
    previous_time = 0.0
    stopped_early = False

    # --------------------------------------------------------
    # Resume training
    # --------------------------------------------------------

    if args.resume:

        # Only load trusted checkpoints produced locally.
        checkpoint = torch.load(
            paths["last"],
            map_location="cpu",
            weights_only=False,
        )

        saved_config = checkpoint["config"]

        for key in (
            "dataset",
            "model_name",
            "frac",
            "seed",
            "train",
            "model",
            "device",
            "amp",
        ):
            if saved_config[key] != config[key]:
                raise ValueError(
                    f"Resume configuration mismatch: {key}"
                )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        best_val = checkpoint["best_val_acc"]
        best_epoch = checkpoint["best_epoch"]

        early_reference = checkpoint["early_reference"]
        bad_epochs = checkpoint["bad_epochs"]

        global_step = checkpoint["global_step"]
        previous_time = checkpoint["training_time_sec"]

        start_epoch = checkpoint["epoch"] + 1

        stopped_early = checkpoint["stopped_early"]

        reconcile_history(
            paths["history"],
            checkpoint["epoch"],
        )

        # Recover the best checkpoint if a crash occurred
        # while committing the previous epoch.
        save_checkpoint(
            checkpoint["best_checkpoint"],
            paths["best"],
        )

        restore_rng_state(
            checkpoint["rng_state"],
            train_loader,
        )

        log_message(
            f"Resuming {name} from epoch {start_epoch}",
            paths["log"],
        )

    # --------------------------------------------------------
    # Run information
    # --------------------------------------------------------

    log_message(
        "=" * 70,
        paths["log"],
    )

    log_message(
        f"Run: {name}",
        paths["log"],
    )

    log_message(
        f"Dataset: {args.dataset}",
        paths["log"],
    )

    log_message(
        f"Device: {device}",
        paths["log"],
    )

    log_message(
        f"Parameters: {num_params:,}",
        paths["log"],
    )

    log_message(
        f"Train: {len(train_loader.dataset):,} | "
        f"Val: {len(val_loader.dataset):,} | "
        f"Test: {len(test_loader.dataset):,}",
        paths["log"],
    )

    log_message(
        f"Epochs: {epochs} | "
        f"Batch size: {training['batch_size']} | "
        f"LR: {training['lr']} | "
        f"WD: {training['weight_decay']}",
        paths["log"],
    )

    log_message(
        f"Early Stopping: {early_enabled}",
        paths["log"],
    )

    log_message(
        "=" * 70,
        paths["log"],
    )

    start = time.perf_counter()

    completed_epochs = start_epoch - 1

    best_checkpoint = None

    if args.resume:
        best_checkpoint = checkpoint["best_checkpoint"]

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    epoch_range = (
        range(start_epoch, epochs + 1)
        if not stopped_early
        else range(0)
    )

    for epoch in epoch_range:

        epoch_start = time.perf_counter()

        # Record the LR actually used during this epoch.
        lr = optimizer.param_groups[0]["lr"]

        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            device,
            training,
        )

        val_metrics = evaluate_epoch(
            model,
            val_loader,
            device,
            num_classes,
        )

        train_loss = train_metrics["loss"]
        train_acc = train_metrics["accuracy"]

        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]

        if not all(
            math.isfinite(value)
            for value in (
                train_loss,
                train_acc,
                val_loss,
                val_acc,
            )
        ):
            raise RuntimeError(
                f"Non-finite metrics at epoch {epoch}."
            )

        global_step += train_metrics["optimizer_steps"]

        # ----------------------------------------------------
        # Best checkpoint
        # ----------------------------------------------------

        improved = val_acc > best_val

        if improved:
            best_val = val_acc
            best_epoch = epoch

            best_checkpoint = {
                "model_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
                "epoch": epoch,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "config": config,
            }

        # ----------------------------------------------------
        # Optional Early Stopping
        # ----------------------------------------------------

        if early_enabled:

            if epoch < early_config["min_epochs"]:

                early_reference = max(
                    early_reference,
                    val_acc,
                )

                bad_epochs = 0

            elif (
                val_acc
                > early_reference
                + early_config["min_delta"]
            ):
                early_reference = val_acc
                bad_epochs = 0

            else:
                bad_epochs += 1

            if (
                epoch >= early_config["min_epochs"]
                and bad_epochs >= early_config["patience"]
                and epoch < epochs
            ):
                stopped_early = True

        # ----------------------------------------------------
        # Epoch history
        # ----------------------------------------------------

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        elapsed = (
            previous_time
            + time.perf_counter()
            - start
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": lr,
            "epoch_time_sec": epoch_time,
            "training_time_sec": elapsed,
            "global_step": global_step,
            "best_val_acc": best_val,
            "best_epoch": best_epoch,
        }

        save_history_row(
            paths["history"],
            row,
        )

        # Update scheduler before saving last checkpoint
        # so the next epoch resumes at the correct LR.
        if epoch < epochs:
            scheduler.step()

        completed_epochs = epoch

        # ----------------------------------------------------
        # Last checkpoint: model + optimizer + RNG states
        # ----------------------------------------------------

        save_checkpoint(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),

                "epoch": epoch,
                "global_step": global_step,

                "best_epoch": best_epoch,
                "best_val_acc": best_val,
                "best_checkpoint": best_checkpoint,

                "early_reference": early_reference,
                "bad_epochs": bad_epochs,
                "stopped_early": stopped_early,

                "training_time_sec": elapsed,

                "rng_state": get_rng_state(train_loader),
                "config": config,
            },
            paths["last"],
        )

        if improved:
            save_checkpoint(
                best_checkpoint,
                paths["best"],
            )

        # ----------------------------------------------------
        # Persistent text log
        # ----------------------------------------------------

        message = (
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"train_loss {train_loss:.4f} | "
            f"train_acc {train_acc:.2f}% | "
            f"val_loss {val_loss:.4f} | "
            f"val_acc {val_acc:.2f}% | "
            f"lr {lr:.8f} | "
            f"time {epoch_time:.2f}s"
        )

        if improved:
            message += " | BEST"

        log_message(
            message,
            paths["log"],
        )

        # ----------------------------------------------------
        # Optional W&B
        # ----------------------------------------------------

        if wandb_run is not None:
            wandb_run.log(
                row,
                step=epoch,
            )

        if stopped_early:
            log_message(
                f"Early Stopping at epoch {epoch}. "
                f"Best epoch: {best_epoch}.",
                paths["log"],
            )
            break

    # --------------------------------------------------------
    # Final evaluation using the best model
    # --------------------------------------------------------

    train_time = (
        previous_time
        + time.perf_counter()
        - start
    )

    if not paths["best"].exists():
        raise RuntimeError(
            "Best checkpoint was not created."
        )

    checkpoint = torch.load(
        paths["best"],
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    best_val_metrics = evaluate_epoch(
        model,
        val_loader,
        device,
        num_classes,
    )

    test_metrics = evaluate_epoch(
        model,
        test_loader,
        device,
        num_classes,
        detailed=True,
    )

    history = read_history(
        paths["history"]
    )

    # --------------------------------------------------------
    # Final JSON result
    # --------------------------------------------------------

    result = {
        "run": name,
        "dataset": args.dataset,
        "model": args.model,
        "model_name": args.model,
        "frac": args.frac,
        "seed": args.seed,
        "tag": args.tag,

        "num_params": num_params,
        "num_classes": num_classes,

        "epochs": completed_epochs,
        "max_epochs": epochs,
        "completed_epochs": completed_epochs,
        "best_epoch": best_epoch,
        "stopping_epoch": completed_epochs,
        "stopped_early": stopped_early,

        "val_acc": best_val_metrics["accuracy"],
        "best_val_acc": best_val_metrics["accuracy"],
        "best_val_loss": best_val_metrics["loss"],

        "test_acc": test_metrics["accuracy"],
        "test_loss": test_metrics["loss"],

        "train_time_sec": train_time,
        "global_step": global_step,

        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "test_size": len(test_loader.dataset),

        "per_class_accuracy": (
            test_metrics["per_class_accuracy"]
        ),

        "confusion_matrix": (
            test_metrics["confusion_matrix"]
        ),

        "test_metrics": test_metrics,

        "history": {
            key: [
                int(row[key])
                if key in (
                    "epoch",
                    "global_step",
                    "best_epoch",
                )
                else float(row[key])
                for row in history
            ]
            for key in HISTORY_FIELDS
        },

        "history_path": str(paths["history"]),
        "log_path": str(paths["log"]),

        "checkpoint_path": str(paths["best"]),
        "last_checkpoint_path": str(paths["last"]),

        "config": config,
    }

    save_json(
        result,
        paths["result"],
    )

    if wandb_run is not None:
        wandb_run.summary.update({
            "best_epoch": best_epoch,
            "best_val_acc": best_val,
            "test_acc": test_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "completed_epochs": completed_epochs,
            "num_params": num_params,
            "train_time_sec": train_time,
        })

    log_message(
        "=" * 70,
        paths["log"],
    )

    log_message(
        f"Best epoch: {best_epoch}",
        paths["log"],
    )

    log_message(
        f"Best validation accuracy: {best_val:.2f}%",
        paths["log"],
    )

    log_message(
        f"Test accuracy: {test_metrics['accuracy']:.2f}%",
        paths["log"],
    )

    log_message(
        f"Test loss: {test_metrics['loss']:.4f}",
        paths["log"],
    )

    log_message(
        f"Training time: {train_time:.2f}s",
        paths["log"],
    )

    log_message(
        f"Best checkpoint: {paths['best']}",
        paths["log"],
    )

    log_message(
        f"Last checkpoint: {paths['last']}",
        paths["log"],
    )

    log_message(
        f"History: {paths['history']}",
        paths["log"],
    )

    log_message(
        f"Results: {paths['result']}",
        paths["log"],
    )

    log_message(
        "=" * 70,
        paths["log"],
    )


# ============================================================
# Entry point
# ============================================================

def main():
    args = parse_args()

    training, model_config = configure(args)

    cuda_available = torch.cuda.is_available()

    if args.device == "cuda" and not cuda_available:
        raise SystemExit(
            "CUDA is unavailable in the active "
            "PyTorch environment."
        )

    use_cuda = (
        args.device == "cuda"
        or (
            args.device == "auto"
            and cuda_available
        )
    )

    device = torch.device(
        "cuda" if use_cuda else "cpu"
    )

    if args.tag is None and training["aug"] == "basic":
        args.tag = "augbasic"

    config = {
        "dataset": args.dataset,
        "train": training,
        "model": model_config,
        "model_name": args.model,
        "frac": args.frac,
        "seed": args.seed,
        "device": str(device),
        "amp": use_cuda,
        "split_seed": 42,
        "train_accuracy_type": (
            "mixup_cutmix_weighted_accuracy"
            if training["aug"] == "strong"
            else "standard_accuracy"
        ),
        "validation_loss_type": (
            "cross_entropy_without_label_smoothing"
        ),
    }

    name = make_run_name(
        args,
        training,
    )

    paths = make_output_paths(name)

    lock = paths["best"].with_suffix(".lock")

    try:
        lock.mkdir()

    except FileExistsError:
        raise SystemExit(
            f"Run {name} is locked. "
            "Check whether another training process "
            "is still running."
        ) from None

    try:

        if args.resume:

            if paths["result"].exists():
                raise SystemExit(
                    "This run has already completed."
                )

            if not paths["last"].exists():
                raise SystemExit(
                    "Last checkpoint not found. "
                    "Cannot resume."
                )

        else:

            existing = [
                str(path)
                for path in paths.values()
                if path.exists()
            ]

            if existing:
                raise SystemExit(
                    f"Output already exists for {name}. "
                    "Use --resume or a different --tag.\n"
                    + "\n".join(existing)
                )

        seed_everything(args.seed)

        if not args.resume:
            save_json(
                config,
                paths["config"],
            )

        run_context = nullcontext()

        if args.wandb_project:
            import wandb

            run_context = wandb.init(
                project=args.wandb_project,
                name=name,
                id=name,
                resume=(
                    "allow" if args.resume else "never"
                ),
                config=config,
            )

        with run_context as wandb_run:

            train(
                args,
                training,
                model_config,
                device,
                name,
                paths,
                config,
                wandb_run,
            )

    finally:

        for path in paths.values():
            temporary = path.with_suffix(
                path.suffix + ".tmp"
            )

            temporary.unlink(missing_ok=True)

        lock.rmdir()


if __name__ == "__main__":
    main()