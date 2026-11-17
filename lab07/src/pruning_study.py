
import os
import sys
import csv
import time
import random
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab07"
RESULTS = LAB / "results"
CHECKPOINTS = LAB / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lab03" / "src"))
sys.path.insert(0, str(LAB / "src"))

from data import get_loaders
from models import TeacherCNN

SEED = 42
EPOCHS = 3
BATCH_SIZE = 128
TRAIN_SAMPLES = 4096
LR = 0.0001

SPARSITIES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
METHODS = ["global", "layerwise"]

TEACHER_PATH = CHECKPOINTS / "teacher_best.pt"
RESULT_FILE = RESULTS / "pruning_results.csv"
HISTORY_FILE = RESULTS / "pruning_history.csv"


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def prunable_layers(model):
    return [
        module
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]


def apply_pruning(model, method, sparsity):
    layers = prunable_layers(model)

    if sparsity == 0:
        return

    if method == "global":
        parameters = [
            (layer, "weight")
            for layer in layers
        ]

        prune.global_unstructured(
            parameters,
            pruning_method=prune.L1Unstructured,
            amount=sparsity
        )

    elif method == "layerwise":
        for layer in layers:
            prune.l1_unstructured(
                layer,
                name="weight",
                amount=sparsity
            )

    else:
        raise ValueError(f"Unknown method: {method}")


def actual_sparsity(model):
    total = 0
    zeros = 0

    for layer in prunable_layers(model):
        weights = layer.weight.detach()
        total += weights.numel()
        zeros += (weights == 0).sum().item()

    return zeros / total


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss_sum += loss.item() * len(labels)
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            total += len(labels)

    return loss_sum / total, correct / total


def append_csv(path, row, fieldnames):
    exists = path.exists()

    with open(
        path, "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def completed_experiments():
    completed = set()

    if RESULT_FILE.exists():
        with open(
            RESULT_FILE, newline="", encoding="utf-8"
        ) as file:
            for row in csv.DictReader(file):
                completed.add((
                    row["method"],
                    round(float(row["target_sparsity"]), 4)
                ))

    return completed


def plot_results():
    if not RESULT_FILE.exists():
        return

    rows = []

    with open(
        RESULT_FILE, newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    plt.figure(figsize=(9, 5))

    for method in METHODS:
        data = sorted(
            (
                (float(row["actual_sparsity"]),
                 float(row["final_val_accuracy"]))
                for row in rows
                if row["method"] == method
            ),
            key=lambda x: x[0]
        )

        if data:
            x, y = zip(*data)

            plt.plot(
                [v * 100 for v in x],
                [v * 100 for v in y],
                marker="o",
                label=method
            )

    plt.xlabel("Weight sparsity (%)")
    plt.ylabel("Validation accuracy (%)")
    plt.title(
        "Global vs Layer-wise Magnitude Pruning"
    )
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "pruning_accuracy_curve.png",
        dpi=160
    )
    plt.close()


def train_one(method, sparsity, train_dataset, val_loader):
    set_seed()

    model = TeacherCNN().cpu()
    model.load_state_dict(
        torch.load(
            TEACHER_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    apply_pruning(model, method, sparsity)

    before_sparsity = actual_sparsity(model)
    before_loss, before_acc = evaluate(
        model, val_loader
    )

    print(
        f"Initial sparsity: {before_sparsity:.4f} "
        f"| Initial val accuracy: {before_acc:.4f}",
        flush=True
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )
    criterion = nn.CrossEntropyLoss()

    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(
                SEED + epoch
            )
        )

        loss_sum = 0.0
        count = 0

        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * len(labels)
            count += len(labels)

        train_loss = loss_sum / count
        val_loss, val_acc = evaluate(
            model, val_loader
        )

        print(
            f"Epoch {epoch}/{EPOCHS} "
            f"| Train loss: {train_loss:.4f} "
            f"| Val accuracy: {val_acc:.4f}",
            flush=True
        )

        append_csv(
            HISTORY_FILE,
            {
                "method": method,
                "target_sparsity": sparsity,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc
            },
            [
                "method", "target_sparsity",
                "epoch", "train_loss",
                "val_loss", "val_accuracy"
            ]
        )

    elapsed = time.perf_counter() - start
    final_sparsity = actual_sparsity(model)

    # Remove pruning reparameterization before
    # saving a normal dense checkpoint.
    for layer in prunable_layers(model):
        if hasattr(layer, "weight_orig"):
            prune.remove(layer, "weight")

    # Keep representative pruned models for
    # subsequent dense/sparse storage and latency tests.
    if sparsity in (0.5, 0.9):
        save_path = CHECKPOINTS / (
            f"teacher_{method}_{int(sparsity * 100)}.pt"
        )
        torch.save(model.state_dict(), save_path)

    result = {
        "method": method,
        "target_sparsity": sparsity,
        "actual_sparsity": final_sparsity,
        "initial_val_accuracy": before_acc,
        "final_val_accuracy": val_acc,
        "final_val_loss": val_loss,
        "fine_tune_epochs": EPOCHS,
        "fine_tune_train_samples": TRAIN_SAMPLES,
        "seconds": elapsed
    }

    append_csv(
        RESULT_FILE, result, list(result.keys())
    )

    plot_results()

    print(
        f"RESULT SAVED! "
        f"Final val accuracy: {val_acc:.4f} "
        f"| Time: {elapsed:.1f}s\n",
        flush=True
    )


def main():
    torch.set_num_threads(2)
    set_seed()

    if not TEACHER_PATH.exists():
        raise FileNotFoundError(
            f"Teacher checkpoint missing: {TEACHER_PATH}"
        )

    print("Loading Fashion-MNIST...", flush=True)

    base_train, val_loader, _ = get_loaders(
        batch_size=BATCH_SIZE
    )

    train_dataset = Subset(
        base_train.dataset,
        range(TRAIN_SAMPLES)
    )

    print(
        f"Fine-tuning subset: {len(train_dataset)} samples"
    )
    print(
        f"Validation set: {len(val_loader.dataset)} samples"
    )

    completed = completed_experiments()

    for method in METHODS:
        for sparsity in SPARSITIES:
            key = (method, round(sparsity, 4))

            if key in completed:
                print(
                    f"SKIPPING completed: {method} "
                    f"{int(sparsity * 100)}%",
                    flush=True
                )
                continue

            print(
                "\n================================"
                f"\n{method.upper()} PRUNING"
                f"\nTarget sparsity: {sparsity * 100:.0f}%"
                "\n================================",
                flush=True
            )

            train_one(
                method,
                sparsity,
                train_dataset,
                val_loader
            )

    plot_results()

    print("\n=== PRUNING STUDY COMPLETE ===")
    print("Results:", RESULT_FILE)
    print(
        "Graph:",
        RESULTS / "pruning_accuracy_curve.png"
    )


if __name__ == "__main__":
    main()
