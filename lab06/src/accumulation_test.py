
import csv
import os
import random
import sys
import time
from pathlib import Path

# Set CPU library limits before importing PyTorch.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "lab06" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lab03" / "src"))
from data import get_loaders
from models import CNN

SEED = 42
EPOCHS = 2
LR = 0.001
SAMPLES = 1024


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def experiment(use_accumulation, dataset):
    set_seed()

    model = CNN().cpu()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0
    )

    history = []
    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0

        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)

            if use_accumulation:
                chunks = zip(
                    images.split(64),
                    labels.split(64)
                )
            else:
                chunks = [(images, labels)]

            for x, y in chunks:
                outputs = model(x)
                loss = criterion(outputs, y)

                # Weighted mean across the logical batch.
                (loss * (len(y) / len(labels))).backward()

                total_loss += loss.item() * len(y)
                total_correct += (
                    outputs.argmax(dim=1) == y
                ).sum().item()

            optimizer.step()

        avg_loss = total_loss / len(dataset)
        accuracy = total_correct / len(dataset)

        history.append({
            "experiment": (
                "batch64_accum4"
                if use_accumulation else "batch256"
            ),
            "epoch": epoch,
            "train_loss": avg_loss,
            "train_accuracy": accuracy,
        })

        print(
            f"{'Accumulation' if use_accumulation else 'Batch 256'} "
            f"| Epoch {epoch}/{EPOCHS} "
            f"| Loss: {avg_loss:.4f} "
            f"| Accuracy: {accuracy:.4f}",
            flush=True
        )

    elapsed = time.perf_counter() - start

    parameters = torch.cat([
        p.detach().flatten()
        for p in model.parameters()
    ])

    return history, parameters, elapsed


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    set_seed()

    print("Loading dataset...", flush=True)
    base_train, _, _ = get_loaders(128)

    dataset = Subset(
        base_train.dataset,
        range(SAMPLES)
    )

    print("Dataset ready:", len(dataset), flush=True)

    print("\n=== DIRECT BATCH 256 ===", flush=True)
    direct_history, direct_params, direct_time = experiment(
        False, dataset
    )

    print("\n=== BATCH 64 x ACCUMULATION 4 ===", flush=True)
    accum_history, accum_params, accum_time = experiment(
        True, dataset
    )

    rows = direct_history + accum_history

    with open(
        RESULTS / "accumulation_history.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    difference = (
        (direct_params - accum_params)
        .abs()
        .max()
        .item()
    )

    print("\n=== FINAL COMPARISON ===")
    print(
        "Direct final loss:",
        f"{direct_history[-1]['train_loss']:.6f}"
    )
    print(
        "Accumulation final loss:",
        f"{accum_history[-1]['train_loss']:.6f}"
    )
    print(
        "Maximum parameter difference:",
        f"{difference:.8f}"
    )
    print(
        f"Direct training time: {direct_time:.3f}s"
    )
    print(
        f"Accumulation time: {accum_time:.3f}s"
    )
    print("\nAccumulation test complete!")


if __name__ == "__main__":
    main()
