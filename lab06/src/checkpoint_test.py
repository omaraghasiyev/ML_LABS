
import csv
import os
import random
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab06"
RESULTS = LAB / "results"
CHECKPOINTS = LAB / "checkpoints"

RESULTS.mkdir(exist_ok=True)
CHECKPOINTS.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT / "lab03" / "src"))
from data import get_loaders
from models import CNN

SEED = 42
EPOCHS = 5
INTERRUPT_EPOCH = 3
BATCH_SIZE = 64
LR = 0.001

CHECKPOINT = CHECKPOINTS / "recovery_test.pt"


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def create_model():
    model = CNN().cpu()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )
    return model, optimizer


def train_epochs(
    model, optimizer, dataset,
    start_epoch, end_epoch, history
):
    criterion = nn.CrossEntropyLoss()

    for epoch in range(start_epoch, end_epoch + 1):

        # Reproducible data order for every epoch
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(
                SEED + epoch
            )
        )

        model.train()
        total_loss = 0.0
        total = 0

        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)

            output = model(images)
            loss = criterion(output, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            total += len(labels)

        avg_loss = total_loss / total

        history.append({
            "epoch": epoch,
            "train_loss": avg_loss,
        })

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Loss: {avg_loss:.6f}",
            flush=True
        )

    return history


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    set_seed()

    base_train, _, _ = get_loaders(BATCH_SIZE)

    # Small fixed subset for a fast recovery test
    dataset = Subset(
        base_train.dataset,
        range(512)
    )

    print("=== UNINTERRUPTED TRAINING ===", flush=True)

    set_seed()
    full_model, full_optimizer = create_model()
    full_history = []

    train_epochs(
        full_model, full_optimizer, dataset,
        1, EPOCHS, full_history
    )

    print("\n=== INTERRUPTED TRAINING ===", flush=True)

    set_seed()
    partial_model, partial_optimizer = create_model()
    partial_history = []

    train_epochs(
        partial_model, partial_optimizer, dataset,
        1, INTERRUPT_EPOCH, partial_history
    )

    torch.save({
        "epoch": INTERRUPT_EPOCH,
        "model_state": partial_model.state_dict(),
        "optimizer_state": partial_optimizer.state_dict(),
        "history": partial_history,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }, CHECKPOINT)

    print("\nCheckpoint saved at epoch 3!", flush=True)

    print("\n=== RESUMING FROM CHECKPOINT ===", flush=True)

    resumed_model, resumed_optimizer = create_model()

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    resumed_model.load_state_dict(
        checkpoint["model_state"]
    )
    resumed_optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )

    torch.set_rng_state(checkpoint["torch_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])

    resumed_history = checkpoint["history"]

    train_epochs(
        resumed_model,
        resumed_optimizer,
        dataset,
        checkpoint["epoch"] + 1,
        EPOCHS,
        resumed_history
    )

    differences = [
        (a - b).abs().max().item()
        for a, b in zip(
            full_model.parameters(),
            resumed_model.parameters()
        )
    ]

    max_difference = max(differences)

    rows = []
    for full, resumed in zip(
        full_history, resumed_history
    ):
        rows.append({
            "epoch": full["epoch"],
            "uninterrupted_loss": full["train_loss"],
            "resumed_loss": resumed["train_loss"],
        })

    with open(
        RESULTS / "checkpoint_recovery.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    max_loss_difference = max(
        abs(row["uninterrupted_loss"] - row["resumed_loss"])
        for row in rows
    )

    print("\n=== CHECKPOINT RECOVERY RESULTS ===")
    print(f"Maximum parameter difference: {max_difference:.10f}")
    print(f"Maximum loss difference: {max_loss_difference:.10f}")

    assert max_difference < 1e-6
    assert max_loss_difference < 1e-6

    print("Checkpoint recovery: PASS!")
    print("Saved checkpoint_recovery.csv")


if __name__ == "__main__":
    main()
