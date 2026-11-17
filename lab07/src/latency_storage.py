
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

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab07"
RESULTS = LAB / "results"
CHECKPOINTS = LAB / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(LAB / "src"))
from models import TeacherCNN, count_parameters

SEED = 42
RUNS = 100
WARMUP = 25

MODELS = [
    ("teacher_baseline", "teacher_best.pt"),
    ("global_50", "teacher_global_50.pt"),
    ("global_90", "teacher_global_90.pt"),
    ("layerwise_50", "teacher_layerwise_50.pt"),
    ("layerwise_90", "teacher_layerwise_90.pt"),
]


def sparsity_stats(model):
    total = 0
    zeros = 0

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weight = module.weight.detach()
            total += weight.numel()
            zeros += (weight == 0).sum().item()

    return total, zeros, zeros / total


def benchmark_latency(model):
    model.eval()

    x = torch.randn(1, 1, 28, 28)

    times = []

    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)

        for _ in range(RUNS):
            start = time.perf_counter()
            model(x)
            elapsed = (
                time.perf_counter() - start
            ) * 1000
            times.append(elapsed)

    times.sort()

    return {
        "median_ms": statistics.median(times),
        "p95_ms": times[
            min(
                len(times) - 1,
                int(0.95 * len(times))
            )
        ],
    }


def save_sparse_state(model, destination):
    """
    Store prunable weights using sparse COO format.
    Biases and other tensors remain dense.

    This is a storage representation experiment:
    sparse COO tensors are NOT used for inference.
    """
    sparse_state = {}

    for name, tensor in model.state_dict().items():
        dense_tensor = tensor.detach().cpu()

        if name.endswith(".weight") and dense_tensor.ndim >= 2:
            sparse_state[name] = (
                dense_tensor.to_sparse_coo().coalesce()
            )
        else:
            sparse_state[name] = dense_tensor.clone()

    torch.save(sparse_state, destination)


def main():
    torch.set_num_threads(2)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    output_rows = []

    for name, filename in MODELS:
        checkpoint_path = CHECKPOINTS / filename

        if not checkpoint_path.exists():
            print(
                f"SKIPPING: {filename} not found",
                flush=True
            )
            continue

        print(f"\n=== {name.upper()} ===", flush=True)

        model = TeacherCNN().cpu()
        state = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )
        model.load_state_dict(state)
        model.eval()

        total, zeros, sparsity = sparsity_stats(model)

        latency = benchmark_latency(model)

        # Save plain dense state_dict and sparse COO version
        dense_path = RESULTS / f"{name}_dense.pt"
        sparse_path = RESULTS / f"{name}_sparse_coo.pt"

        torch.save(model.state_dict(), dense_path)
        save_sparse_state(model, sparse_path)

        dense_mb = dense_path.stat().st_size / 1048576
        sparse_mb = sparse_path.stat().st_size / 1048576

        row = {
            "model": name,
            "parameters": count_parameters(model),
            "prunable_weights": total,
            "zero_weights": zeros,
            "actual_sparsity": sparsity,
            "dense_mb": dense_mb,
            "sparse_coo_mb": sparse_mb,
            "median_latency_ms": latency["median_ms"],
            "p95_latency_ms": latency["p95_ms"],
            "batch_size": 1,
            "cpu_threads": 2,
        }
        output_rows.append(row)

        print(
            f"Sparsity: {sparsity * 100:.2f}%"
            f"\nDense size: {dense_mb:.3f} MB"
            f"\nSparse COO size: {sparse_mb:.3f} MB"
            f"\nMedian latency: "
            f"{latency['median_ms']:.4f} ms"
            f"\nP95 latency: "
            f"{latency['p95_ms']:.4f} ms",
            flush=True
        )

    if not output_rows:
        raise RuntimeError(
            "No model checkpoints were found."
        )

    csv_path = RESULTS / "latency_storage.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=output_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n=== FINAL LATENCY & STORAGE STUDY ===")

    for row in output_rows:
        print(
            f"{row['model']:18s} "
            f"| Sparsity: "
            f"{row['actual_sparsity'] * 100:6.1f}% "
            f"| Dense: {row['dense_mb']:.3f} MB "
            f"| Sparse: {row['sparse_coo_mb']:.3f} MB "
            f"| Latency: "
            f"{row['median_latency_ms']:.4f} ms"
        )

    print("\nSaved:", csv_path)
    print("Storage/latency test complete!")


if __name__ == "__main__":
    main()
