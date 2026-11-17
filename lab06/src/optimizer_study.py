
import random
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab06"
RESULTS = LAB / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lab03" / "src"))

from data import get_loaders
from models import CNN

with open(LAB / "config.yaml", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

SEED = int(CONFIG["training"]["seed"])
EPOCHS = 10
BATCH_SIZE = 128

OPTIMIZERS = ["Adam", "SGD"]
SCHEDULERS = [
    "StepLR",
    "CosineAnnealingLR",
    "ReduceLROnPlateau",
]

SUMMARY_PATH = RESULTS / "optimizer_study.csv"
HISTORY_PATH = RESULTS / "optimizer_history.csv"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            output = model(images)
            loss = criterion(output, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (
                output.argmax(dim=1) == labels
            ).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def get_optimizer(model, name):
    if name == "Adam":
        learning_rate = 0.001
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate
        )
    else:
        learning_rate = 0.01
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9
        )

    return optimizer, learning_rate


def get_scheduler(optimizer, name):
    if name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=3, gamma=0.5
        )

    if name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS
        )

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )


def main():
    torch.set_num_threads(
        min(4, torch.get_num_threads())
    )

    base_train, base_val, base_test = get_loaders(
        batch_size=BATCH_SIZE
    )

    val_loader = DataLoader(
        base_val.dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        base_test.dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    mlflow.set_tracking_uri(
        (ROOT / "mlruns").resolve().as_uri()
    )
    mlflow.set_experiment(
        "Lab6_Optimizer_Scheduler_Study"
    )

    # Preserve previous results when a completed
    # experiment is skipped on a subsequent run.
    if SUMMARY_PATH.exists():
        summary = pd.read_csv(SUMMARY_PATH).to_dict("records")
    else:
        summary = []

    if HISTORY_PATH.exists():
        history = pd.read_csv(HISTORY_PATH).to_dict("records")
    else:
        history = []

    completed = {
        (row["optimizer"], row["scheduler"])
        for row in summary
    }

    for optimizer_name in OPTIMIZERS:
        for scheduler_name in SCHEDULERS:

            if (optimizer_name, scheduler_name) in completed:
                print(
                    f"Skipping completed: "
                    f"{optimizer_name} + {scheduler_name}",
                    flush=True
                )
                continue

            set_seed(SEED)

            train_loader = DataLoader(
                base_train.dataset,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=0,
                generator=torch.Generator().manual_seed(SEED)
            )

            model = CNN().cpu()
            criterion = nn.CrossEntropyLoss()

            optimizer, initial_lr = get_optimizer(
                model, optimizer_name
            )

            scheduler = get_scheduler(
                optimizer, scheduler_name
            )

            run_name = (
                f"{optimizer_name}_{scheduler_name}"
            )

            print(
                f"\n=== {run_name} ===",
                flush=True
            )

            start = time.perf_counter()

            with mlflow.start_run(run_name=run_name):
                mlflow.log_params({
                    "model": "CNN",
                    "optimizer": optimizer_name,
                    "scheduler": scheduler_name,
                    "epochs": EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "initial_lr": initial_lr,
                    "seed": SEED,
                })

                for epoch in range(1, EPOCHS + 1):
                    model.train()
                    loss_sum = 0.0
                    seen = 0

                    for images, labels in train_loader:
                        optimizer.zero_grad(set_to_none=True)

                        output = model(images)
                        loss = criterion(output, labels)

                        loss.backward()
                        optimizer.step()

                        loss_sum += loss.item() * labels.size(0)
                        seen += labels.size(0)

                    train_loss = loss_sum / seen
                    val_loss, val_acc = evaluate(
                        model, val_loader, criterion
                    )

                    if scheduler_name == "ReduceLROnPlateau":
                        scheduler.step(val_loss)
                    else:
                        scheduler.step()

                    current_lr = optimizer.param_groups[0]["lr"]

                    history.append({
                        "optimizer": optimizer_name,
                        "scheduler": scheduler_name,
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_accuracy": val_acc,
                        "learning_rate": current_lr,
                    })

                    pd.DataFrame(history).to_csv(
                        HISTORY_PATH, index=False
                    )

                    mlflow.log_metrics({
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_accuracy": val_acc,
                        "learning_rate": current_lr,
                    }, step=epoch)

                    print(
                        f"Epoch {epoch}/{EPOCHS} | "
                        f"Val Acc: {val_acc:.4f} | "
                        f"LR: {current_lr:.6f}",
                        flush=True
                    )

                test_loss, test_acc = evaluate(
                    model, test_loader, criterion
                )

                duration = time.perf_counter() - start

                row = {
                    "optimizer": optimizer_name,
                    "scheduler": scheduler_name,
                    "epochs": EPOCHS,
                    "initial_lr": initial_lr,
                    "test_accuracy": test_acc,
                    "test_loss": test_loss,
                    "training_seconds": duration,
                }

                summary.append(row)
                pd.DataFrame(summary).to_csv(
                    SUMMARY_PATH, index=False
                )

                mlflow.log_metrics({
                    "test_accuracy": test_acc,
                    "test_loss": test_loss,
                    "training_seconds": duration,
                })

                mlflow.log_artifact(
                    str(LAB / "config.yaml")
                )

                print(
                    f"\n{run_name} TEST ACCURACY: "
                    f"{test_acc:.4f}",
                    flush=True
                )
                print("Result saved!", flush=True)

    print("\n=== FINAL OPTIMIZER STUDY ===")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\nOptimizer study complete!")


if __name__ == "__main__":
    main()
