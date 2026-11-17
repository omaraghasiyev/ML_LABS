
import os
import sys
import csv
import random
import time
from pathlib import Path

# Reduce Windows CPU library overhead
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
LAB07 = ROOT / "lab07"

sys.path.insert(0, str(ROOT / "lab03" / "src"))
sys.path.insert(0, str(LAB07 / "src"))

from data import get_loaders
from models import TeacherCNN, count_parameters

CHECKPOINT_DIR = LAB07 / "checkpoints"
RESULTS_DIR = LAB07 / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LAST_CHECKPOINT = CHECKPOINT_DIR / "teacher_last.pt"
BEST_CHECKPOINT = CHECKPOINT_DIR / "teacher_best.pt"
HISTORY_FILE = RESULTS_DIR / "teacher_history.csv"

SEED = 42
EPOCHS = 3
BATCH_SIZE = 128
LR = 0.001


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * len(labels)
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            total += len(labels)

    return total_loss / total, correct / total


def save_history(history):
    if not history:
        return

    with open(
        HISTORY_FILE, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)


def main():
    torch.set_num_threads(2)
    set_seed()

    print("=== LAB 7: TEACHER TRAINING ===", flush=True)

    train_loader, val_loader, test_loader = get_loaders(
        batch_size=BATCH_SIZE
    )

    model = TeacherCNN().cpu()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )
    criterion = nn.CrossEntropyLoss()

    history = []
    start_epoch = 1
    best_val = 0.0

    if LAST_CHECKPOINT.exists():
        print("Existing checkpoint found.", flush=True)

        checkpoint = torch.load(
            LAST_CHECKPOINT,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state"]
        )
        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        start_epoch = checkpoint["epoch"] + 1
        best_val = checkpoint["best_val"]
        history = checkpoint["history"]

        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(
                checkpoint["torch_rng_state"]
            )

        print(
            f"Resuming from epoch {start_epoch}",
            flush=True
        )

    print(
        "Parameters:", count_parameters(model),
        flush=True
    )
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    for epoch in range(start_epoch, EPOCHS + 1):

        model.train()

        epoch_start = time.perf_counter()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_index, (images, labels) in enumerate(
            train_loader, start=1
        ):
            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            total += len(labels)

            if batch_index % 100 == 0:
                print(
                    f"Epoch {epoch}/{EPOCHS} "
                    f"| Batch {batch_index}/{len(train_loader)}",
                    flush=True
                )

        train_loss = total_loss / total
        train_acc = correct / total

        val_loss, val_acc = evaluate(
            model, val_loader, criterion
        )

        seconds = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "epoch_seconds": seconds
        })

        print(
            f"\nEpoch {epoch}/{EPOCHS} COMPLETE"
            f"\nTrain Accuracy: {train_acc:.4f}"
            f"\nValidation Accuracy: {val_acc:.4f}"
            f"\nTraining Loss: {train_loss:.4f}"
            f"\nEpoch Time: {seconds:.2f}s\n",
            flush=True
        )

        if val_acc > best_val:
            best_val = val_acc

            torch.save(
                model.state_dict(),
                BEST_CHECKPOINT
            )
            print(
                "Best teacher checkpoint saved!",
                flush=True
            )

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val": best_val,
            "history": history,
            "torch_rng_state": torch.get_rng_state()
        }, LAST_CHECKPOINT)

        save_history(history)
        print("Epoch checkpoint saved.\n", flush=True)

    # Evaluate the best validation checkpoint.
    if BEST_CHECKPOINT.exists():
        model.load_state_dict(
            torch.load(
                BEST_CHECKPOINT,
                map_location="cpu",
                weights_only=True
            )
        )

    print("Evaluating best teacher model...", flush=True)

    test_loss, test_acc = evaluate(
        model, test_loader, criterion
    )

    parameter_count = count_parameters(model)
    checkpoint_mb = BEST_CHECKPOINT.stat().st_size / (
        1024 * 1024
    )

    print("\n=== FINAL TEACHER RESULTS ===")
    print(f"Parameters: {parameter_count}")
    print(f"Best validation accuracy: {best_val:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Model file size: {checkpoint_mb:.3f} MB")

    with open(
        RESULTS_DIR / "teacher_summary.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["parameters", parameter_count])
        writer.writerow(["best_val_accuracy", best_val])
        writer.writerow(["test_accuracy", test_acc])
        writer.writerow(["test_loss", test_loss])
        writer.writerow(["model_size_mb", checkpoint_mb])

    print("\nTeacher training complete!")


if __name__ == "__main__":
    main()
