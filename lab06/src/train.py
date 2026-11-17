
import csv
import random
import sys
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
import yaml

# Project folders
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab06"
RESULTS = LAB / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lab03" / "src"))

from data import get_loaders
from models import CNN


def load_config():
    with open(LAB / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, criterion, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss_sum += loss.item() * labels.size(0)
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            total += labels.size(0)

    return loss_sum / total, correct / total


def save_history(history, path):
    if not history:
        return

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)


def main():
    config = load_config()

    train_cfg = config["training"]
    data_cfg = config["dataset"]
    checkpoint_cfg = config["checkpoint"]

    seed = int(train_cfg["seed"])
    epochs = int(train_cfg["epochs"])
    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])
    lr = float(train_cfg["learning_rate"])
    accumulation = int(
        train_cfg["gradient_accumulation_steps"]
    )

    if accumulation < 1:
        raise ValueError(
            "gradient_accumulation_steps must be >= 1"
        )

    set_seed(seed)
    torch.set_num_threads(
        min(4, torch.get_num_threads())
    )

    device = torch.device(train_cfg["device"])

    train_loader, val_loader, test_loader = get_loaders(
        batch_size=batch_size
    )

    # Windows-compatible DataLoader settings.
    # We set workers using the YAML configuration.
    train_loader = torch.utils.data.DataLoader(
        train_loader.dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = torch.utils.data.DataLoader(
        val_loader.dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = torch.utils.data.DataLoader(
        test_loader.dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer_name = train_cfg["optimizer"].lower()

    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr
        )
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(train_cfg["momentum"])
        )
    else:
        raise ValueError(
            f"Unknown optimizer: {optimizer_name}"
        )

    scheduler_name = train_cfg["scheduler"].lower()

    if scheduler_name == "steplr":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=3, gamma=0.5
        )
    elif scheduler_name == "cosineannealinglr":
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs
            )
        )
    elif scheduler_name == "reducelronplateau":
        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", patience=2
            )
        )
    elif scheduler_name == "none":
        scheduler = None
    else:
        raise ValueError(
            f"Unknown scheduler: {scheduler_name}"
        )

    checkpoint_path = ROOT / checkpoint_cfg["path"]
    checkpoint_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    history = []
    start_epoch = 1

    if checkpoint_cfg["resume"]:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state"]
        )
        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        if scheduler is not None:
            if checkpoint["scheduler_state"] is None:
                raise ValueError(
                    "Checkpoint has no scheduler state"
                )
            scheduler.load_state_dict(
                checkpoint["scheduler_state"]
            )

        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1

        # Restore randomness for reproducibility.
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(
                checkpoint["torch_rng_state"]
            )
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(
                checkpoint["numpy_rng_state"]
            )
        if "python_rng_state" in checkpoint:
            random.setstate(
                checkpoint["python_rng_state"]
            )

        print(
            f"Resumed from epoch {start_epoch - 1}",
            flush=True
        )

    tracking_dir = ROOT / "mlruns"
    tracking_dir.mkdir(exist_ok=True)

    mlflow.set_tracking_uri(
        tracking_dir.resolve().as_uri()
    )
    mlflow.set_experiment(
        config["project"]["experiment_name"]
    )

    with mlflow.start_run():
        mlflow.log_params({
            "model": "CNN",
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "optimizer": optimizer_name,
            "learning_rate": lr,
            "scheduler": scheduler_name,
            "gradient_accumulation_steps": accumulation,
            "device": str(device),
        })

        mlflow.log_artifact(
            str(LAB / "config.yaml")
        )

        print("\n=== LAB 6 TRAINING ===")
        print("Device:", device)
        print("Model: CNN")
        print("Batch size:", batch_size)
        print("Epochs:", epochs)
        print("MLflow tracking:", tracking_dir)

        for epoch in range(start_epoch, epochs + 1):
            model.train()

            loss_sum = 0.0
            correct = 0
            total = 0

            optimizer.zero_grad()

            for step, (images, labels) in enumerate(
                train_loader
            ):
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                # Scale for gradient accumulation.
                current_group = min(
                    accumulation,
                    len(train_loader)
                    - (step // accumulation) * accumulation
                )

                (loss / current_group).backward()

                if (
                    (step + 1) % accumulation == 0
                    or step + 1 == len(train_loader)
                ):
                    optimizer.step()
                    optimizer.zero_grad()

                loss_sum += (
                    loss.item() * labels.size(0)
                )
                correct += (
                    outputs.argmax(dim=1) == labels
                ).sum().item()
                total += labels.size(0)

            train_loss = loss_sum / total
            train_acc = correct / total

            val_loss, val_acc = evaluate(
                model, val_loader, criterion, device
            )

            if scheduler is not None:
                if scheduler_name == "reducelronplateau":
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "learning_rate": current_lr,
            }

            history.append(row)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "learning_rate": current_lr,
            }, step=epoch)

            save_history(
                history,
                RESULTS / "training_history.csv"
            )

            if checkpoint_cfg["save_every_epoch"]:
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": (
                        scheduler.state_dict()
                        if scheduler is not None
                        else None
                    ),
                    "history": history,
                    "torch_rng_state": torch.get_rng_state(),
                    "numpy_rng_state": np.random.get_state(),
                    "python_rng_state": random.getstate(),
                }, checkpoint_path)

            print(
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"LR: {current_lr:.6f}",
                flush=True
            )

        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )

        mlflow.log_metrics({
            "test_loss": test_loss,
            "test_accuracy": test_acc,
        })

        history_path = RESULTS / "training_history.csv"

        if history_path.exists():
            mlflow.log_artifact(str(history_path))

        print("\n=== FINAL RESULTS ===")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")
        print("Checkpoint:", checkpoint_path)
        print("MLflow run saved!")
        print("\nTraining complete!")


if __name__ == "__main__":
    main()
