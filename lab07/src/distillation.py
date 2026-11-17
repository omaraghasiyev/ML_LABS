
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import csv
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from models import (
    TeacherCNN,
    StudentCNN,
    count_parameters
)

SEED = 42
EPOCHS = 5
TRAIN_SAMPLES = 12000
BATCH_SIZE = 128
LR = 0.001

TEMPERATURE = 4.0
ALPHA = 0.5

TEACHER_PATH = CHECKPOINTS / "teacher_best.pt"
HISTORY_PATH = RESULTS / "distillation_history.csv"
SUMMARY_PATH = RESULTS / "distillation_comparison.csv"


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def evaluate(model, loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for x, y in loader:
            output = model(x)
            loss = criterion(output, y)

            loss_sum += loss.item() * len(y)
            correct += (
                output.argmax(1) == y
            ).sum().item()
            total += len(y)

    return loss_sum / total, correct / total


def distillation_loss(student_logits, teacher_logits, labels):
    """
    Implements the KL direction written in the
    laboratory manual: KL(student || teacher).

    Both distributions are temperature-scaled.
    """
    ce = F.cross_entropy(student_logits, labels)

    student_log = F.log_softmax(
        student_logits / TEMPERATURE, dim=1
    )

    teacher_log = F.log_softmax(
        teacher_logits / TEMPERATURE, dim=1
    )

    student_prob = student_log.exp()

    kl_student_teacher = (
        student_prob * (student_log - teacher_log)
    ).sum(dim=1).mean()

    return (
        ALPHA * ce
        + (1.0 - ALPHA)
        * (TEMPERATURE ** 2)
        * kl_student_teacher
    )


def save_history(history):
    if not history:
        return

    with open(
        HISTORY_PATH, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(history[0].keys())
        )
        writer.writeheader()
        writer.writerows(history)


def save_summary(rows):
    if not rows:
        return

    with open(
        SUMMARY_PATH, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def load_existing_summary():
    if not SUMMARY_PATH.exists():
        return []

    with open(
        SUMMARY_PATH, newline="", encoding="utf-8"
    ) as f:
        return list(csv.DictReader(f))


def load_existing_history():
    if not HISTORY_PATH.exists():
        return []

    with open(
        HISTORY_PATH, newline="", encoding="utf-8"
    ) as f:
        return list(csv.DictReader(f))


def benchmark_latency(model):
    model.eval()
    x = torch.randn(1, 1, 28, 28)

    measurements = []

    with torch.inference_mode():
        for _ in range(25):
            model(x)

        for _ in range(100):
            start = time.perf_counter()
            model(x)
            measurements.append(
                (time.perf_counter() - start) * 1000
            )

    return statistics.median(measurements)


def train_student(
    name,
    use_teacher,
    train_dataset,
    val_loader,
    test_loader,
    teacher,
    all_history
):
    print(
        f"\n=== TRAINING {name.upper()} ===",
        flush=True
    )

    # Identical initial model weights for both runs.
    set_seed()
    student = StudentCNN().cpu()
    optimizer = torch.optim.Adam(
        student.parameters(), lr=LR
    )

    best_path = CHECKPOINTS / f"{name}_best.pt"
    last_path = CHECKPOINTS / f"{name}_last.pt"

    best_val = -1.0
    start_epoch = 1
    elapsed_total = 0.0

    if last_path.exists():
        checkpoint = torch.load(
            last_path,
            map_location="cpu",
            weights_only=False
        )

        student.load_state_dict(
            checkpoint["model_state"]
        )
        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        best_val = checkpoint["best_val"]
        start_epoch = checkpoint["epoch"] + 1
        elapsed_total = checkpoint.get(
            "elapsed_seconds", 0.0
        )

        print(
            f"Checkpoint found. Resume epoch {start_epoch}.",
            flush=True
        )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(start_epoch, EPOCHS + 1):
        student.train()

        generator = torch.Generator().manual_seed(
            SEED + epoch
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=generator
        )

        epoch_start = time.perf_counter()
        loss_sum = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)

            student_logits = student(x)

            if use_teacher:
                with torch.inference_mode():
                    teacher_logits = teacher(x)

                loss = distillation_loss(
                    student_logits,
                    teacher_logits,
                    y
                )
            else:
                loss = criterion(student_logits, y)

            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * len(y)
            correct += (
                student_logits.argmax(1) == y
            ).sum().item()
            total += len(y)

        val_loss, val_acc = evaluate(
            student, val_loader
        )

        elapsed = time.perf_counter() - epoch_start
        elapsed_total += elapsed

        # Overwrite this epoch if it already exists.
        all_history[:] = [
            row for row in all_history
            if not (
                row["model"] == name
                and int(row["epoch"]) == epoch
            )
        ]

        all_history.append({
            "model": name,
            "epoch": epoch,
            "train_loss": loss_sum / total,
            "train_accuracy": correct / total,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "epoch_seconds": elapsed
        })

        print(
            f"Epoch {epoch}/{EPOCHS} "
            f"| Train acc: {correct / total:.4f} "
            f"| Val acc: {val_acc:.4f} "
            f"| Time: {elapsed:.1f}s",
            flush=True
        )

        if val_acc > best_val:
            best_val = val_acc
            torch.save(
                student.state_dict(),
                best_path
            )
            print(
                "Best checkpoint saved.",
                flush=True
            )

        torch.save({
            "epoch": epoch,
            "model_state": student.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val": best_val,
            "elapsed_seconds": elapsed_total
        }, last_path)

        save_history(all_history)

    if not best_path.exists():
        raise FileNotFoundError(
            f"Missing best checkpoint: {best_path}"
        )

    student.load_state_dict(
        torch.load(
            best_path,
            map_location="cpu",
            weights_only=True
        )
    )

    test_loss, test_acc = evaluate(
        student, test_loader
    )

    size_mb = best_path.stat().st_size / 1048576
    latency = benchmark_latency(student)

    result = {
        "model": name,
        "training_samples": TRAIN_SAMPLES,
        "epochs": EPOCHS,
        "parameters": count_parameters(student),
        "best_val_accuracy": best_val,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "checkpoint_mb": size_mb,
        "median_latency_ms": latency,
        "training_seconds": elapsed_total,
        "temperature": (
            TEMPERATURE if use_teacher else 0
        ),
        "alpha": ALPHA if use_teacher else 1.0,
        "kl_direction": (
            "student_to_teacher"
            if use_teacher else "none"
        )
    }

    print(
        f"\n{name} RESULTS"
        f"\nTest accuracy: {test_acc:.4f}"
        f"\nParameters: {count_parameters(student)}"
        f"\nCheckpoint size: {size_mb:.3f} MB"
        f"\nMedian batch-1 latency: {latency:.4f} ms",
        flush=True
    )

    return result


def main():
    torch.set_num_threads(2)
    set_seed()

    if not TEACHER_PATH.exists():
        raise FileNotFoundError(
            "Teacher checkpoint missing!"
        )

    print("Loading data...", flush=True)

    train_loader, val_loader, test_loader = (
        get_loaders(BATCH_SIZE)
    )

    # Fixed subset, shared by both student models.
    dataset = Subset(
        train_loader.dataset,
        range(TRAIN_SAMPLES)
    )

    print(
        f"Training subset: {TRAIN_SAMPLES}",
        flush=True
    )
    print(
        f"Epochs per student: {EPOCHS}",
        flush=True
    )

    teacher = TeacherCNN().cpu()
    teacher.load_state_dict(
        torch.load(
            TEACHER_PATH,
            map_location="cpu",
            weights_only=True
        )
    )
    teacher.eval()

    for p in teacher.parameters():
        p.requires_grad_(False)

    summary = load_existing_summary()
    history = load_existing_history()

    completed = {
        row["model"]
        for row in summary
    }

    experiments = [
        ("plain_student", False),
        ("distilled_student", True)
    ]

    for name, use_teacher in experiments:
        if name in completed:
            print(
                f"SKIPPING completed {name}",
                flush=True
            )
            continue

        result = train_student(
            name,
            use_teacher,
            dataset,
            val_loader,
            test_loader,
            teacher,
            history
        )

        summary.append(result)
        save_summary(summary)

    print(
        "\n=== FINAL DISTILLATION COMPARISON ===",
        flush=True
    )

    for row in summary:
        print(
            f"{row['model']:20s} "
            f"| Accuracy: "
            f"{float(row['test_accuracy']):.4f} "
            f"| Params: {int(row['parameters'])} "
            f"| Size: "
            f"{float(row['checkpoint_mb']):.3f} MB "
            f"| Latency: "
            f"{float(row['median_latency_ms']):.4f} ms",
            flush=True
        )

    print(
        "\nDistillation study complete!",
        flush=True
    )


if __name__ == "__main__":
    main()
