
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import csv
import random
import sys
import time
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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
from models import TeacherCNN, count_parameters

SEED = 42
BATCH_SIZE = 128
TRAIN_SAMPLES = 4096
EPOCHS = 3
LR = 0.0001
PRUNE_RATIOS = [0.10, 0.25, 0.50]

TEACHER_PATH = CHECKPOINTS / "teacher_best.pt"
RESULT_FILE = RESULTS / "structured_pruning.csv"


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class CompactTeacher(nn.Module):
    """
    Teacher architecture after physically removing
    convolutional output channels.
    """
    def __init__(self, c1, c2, c3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c2, c3, 3, padding=1),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 7 * 7, 160),
            nn.ReLU(),
            nn.Linear(160, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def top_filters(conv, keep):
    weights = conv.weight.detach()
    scores = weights.flatten(1).norm(p=2, dim=1)

    return torch.topk(
        scores, k=keep, largest=True
    ).indices.sort().values


def create_structured_model(teacher, ratio):
    conv1 = teacher.features[0]
    conv2 = teacher.features[3]
    conv3 = teacher.features[6]

    fc1 = teacher.classifier[1]
    fc2 = teacher.classifier[3]

    n1 = max(1, round(32 * (1 - ratio)))
    n2 = max(1, round(64 * (1 - ratio)))
    n3 = max(1, round(128 * (1 - ratio)))

    idx1 = top_filters(conv1, n1)
    idx2 = top_filters(conv2, n2)
    idx3 = top_filters(conv3, n3)

    compact = CompactTeacher(n1, n2, n3)

    with torch.no_grad():
        compact.features[0].weight.copy_(
            conv1.weight[idx1]
        )
        compact.features[0].bias.copy_(
            conv1.bias[idx1]
        )

        compact.features[3].weight.copy_(
            conv2.weight[idx2][:, idx1]
        )
        compact.features[3].bias.copy_(
            conv2.bias[idx2]
        )

        compact.features[6].weight.copy_(
            conv3.weight[idx3][:, idx2]
        )
        compact.features[6].bias.copy_(
            conv3.bias[idx3]
        )

        # Flattened 7x7 features corresponding
        # to the convolutional channels retained.
        fc_columns = torch.cat([
            torch.arange(
                int(channel) * 49,
                (int(channel) + 1) * 49
            )
            for channel in idx3
        ])

        compact.classifier[1].weight.copy_(
            fc1.weight[:, fc_columns]
        )
        compact.classifier[1].bias.copy_(
            fc1.bias
        )

        compact.classifier[3].weight.copy_(
            fc2.weight
        )
        compact.classifier[3].bias.copy_(
            fc2.bias
        )

    return compact, (n1, n2, n3)


def evaluate(model, loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.inference_mode():
        for x, y in loader:
            output = model(x)
            loss = criterion(output, y)

            total_loss += loss.item() * len(y)
            correct += (
                output.argmax(1) == y
            ).sum().item()
            total += len(y)

    return total_loss / total, correct / total


def latency_ms(model, batch_size=1):
    model.eval()
    x = torch.randn(batch_size, 1, 28, 28)

    with torch.inference_mode():
        for _ in range(15):
            model(x)

        times = []
        for _ in range(60):
            start = time.perf_counter()
            model(x)
            times.append(
                (time.perf_counter() - start) * 1000
            )

    return statistics.median(times)


def estimate_macs(c1, c2, c3):
    # Convolutions and linear layers.
    conv1 = 28 * 28 * c1 * 1 * 3 * 3
    conv2 = 14 * 14 * c2 * c1 * 3 * 3
    conv3 = 7 * 7 * c3 * c2 * 3 * 3

    fc1 = c3 * 7 * 7 * 160
    fc2 = 160 * 10

    return conv1 + conv2 + conv3 + fc1 + fc2


def save_result(row):
    exists = RESULT_FILE.exists()
    with open(
        RESULT_FILE, "a", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(row.keys())
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def completed_ratios():
    if not RESULT_FILE.exists():
        return set()

    with open(
        RESULT_FILE, newline="", encoding="utf-8"
    ) as f:
        return {
            round(float(row["pruning_ratio"]), 4)
            for row in csv.DictReader(f)
        }


def plot_results():
    if not RESULT_FILE.exists():
        return

    with open(
        RESULT_FILE, newline="", encoding="utf-8"
    ) as f:
        rows = sorted(
            list(csv.DictReader(f)),
            key=lambda r: float(r["pruning_ratio"])
        )

    x = [float(r["pruning_ratio"]) * 100 for r in rows]
    y = [float(r["val_accuracy"]) * 100 for r in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker="o")
    plt.xlabel("Removed filters per convolutional layer (%)")
    plt.ylabel("Validation accuracy (%)")
    plt.title("Structured Filter Pruning")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        RESULTS / "structured_pruning_curve.png",
        dpi=160
    )
    plt.close()


def main():
    torch.set_num_threads(2)
    set_seed()

    if not TEACHER_PATH.exists():
        raise FileNotFoundError(
            "Missing teacher_best.pt"
        )

    train_loader, val_loader, test_loader = (
        get_loaders(BATCH_SIZE)
    )

    subset = Subset(
        train_loader.dataset,
        range(TRAIN_SAMPLES)
    )

    teacher = TeacherCNN().cpu()
    teacher.load_state_dict(
        torch.load(
            TEACHER_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    original_params = count_parameters(teacher)
    original_macs = estimate_macs(32, 64, 128)

    print("=== ORIGINAL TEACHER ===", flush=True)
    print("Parameters:", original_params)
    print(
        "Estimated MACs:",
        f"{original_macs / 1e6:.3f} million"
    )
    print(
        "Batch-1 median latency:",
        f"{latency_ms(teacher):.4f} ms"
    )

    completed = completed_ratios()

    for ratio in PRUNE_RATIOS:
        if round(ratio, 4) in completed:
            print(
                f"SKIPPING completed {ratio:.0%}",
                flush=True
            )
            continue

        print(
            f"\n=== STRUCTURED PRUNING {ratio:.0%} ===",
            flush=True
        )

        set_seed()
        model, channels = create_structured_model(
            teacher, ratio
        )

        n1, n2, n3 = channels
        params = count_parameters(model)

        initial_loss, initial_acc = evaluate(
            model, val_loader
        )

        print("Channels:", channels, flush=True)
        print("Parameters:", params, flush=True)
        print(
            "Initial val accuracy:",
            f"{initial_acc:.4f}",
            flush=True
        )

        optimizer = torch.optim.Adam(
            model.parameters(), lr=LR
        )
        criterion = nn.CrossEntropyLoss()

        start_time = time.perf_counter()

        for epoch in range(1, EPOCHS + 1):
            model.train()

            epoch_loader = DataLoader(
                subset,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=0,
                generator=torch.Generator().manual_seed(
                    SEED + epoch
                )
            )

            for x, y in epoch_loader:
                optimizer.zero_grad(set_to_none=True)
                output = model(x)
                loss = criterion(output, y)
                loss.backward()
                optimizer.step()

            val_loss, val_acc = evaluate(
                model, val_loader
            )

            print(
                f"Epoch {epoch}/{EPOCHS}"
                f" | Val accuracy: {val_acc:.4f}",
                flush=True
            )

        seconds = time.perf_counter() - start_time

        test_loss, test_acc = evaluate(
            model, test_loader
        )

        save_path = CHECKPOINTS / (
            f"teacher_structured_{int(ratio * 100)}.pt"
        )
        torch.save(model.state_dict(), save_path)

        size_mb = save_path.stat().st_size / 1048576
        macs = estimate_macs(n1, n2, n3)
        latency = latency_ms(model)

        row = {
            "method": "structured_L2_filter",
            "pruning_ratio": ratio,
            "channels": f"{n1}-{n2}-{n3}",
            "parameters": params,
            "parameter_reduction": (
                1 - params / original_params
            ),
            "estimated_macs": macs,
            "mac_reduction": (
                1 - macs / original_macs
            ),
            "initial_val_accuracy": initial_acc,
            "val_accuracy": val_acc,
            "test_accuracy": test_acc,
            "model_size_mb": size_mb,
            "latency_batch1_ms": latency,
            "fine_tune_epochs": EPOCHS,
            "fine_tune_samples": TRAIN_SAMPLES,
            "seconds": seconds
        }

        save_result(row)
        plot_results()

        print(
            f"\nRESULT SAVED!"
            f"\nTest accuracy: {test_acc:.4f}"
            f"\nModel size: {size_mb:.3f} MB"
            f"\nBatch-1 latency: {latency:.4f} ms"
            f"\nParameter reduction: "
            f"{100 * row['parameter_reduction']:.1f}%\n",
            flush=True
        )

    print("\n=== STRUCTURED PRUNING COMPLETE ===")
    print("Saved:", RESULT_FILE)
    print(
        "Graph:",
        RESULTS / "structured_pruning_curve.png"
    )


if __name__ == "__main__":
    main()
