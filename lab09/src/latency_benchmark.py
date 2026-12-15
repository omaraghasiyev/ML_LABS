
import sys
import csv
import time
import random
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

LAB07 = ROOT / "lab07"
LAB09 = ROOT / "lab09"

sys.path.insert(0, str(ROOT / "lab03" / "src"))
sys.path.insert(0, str(LAB07 / "src"))

from data import get_loaders
from models import TeacherCNN

RESULTS = LAB09 / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42
WARMUP = 10
RUNS = 100
THREADS = 2


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def main():

    set_seed()

    torch.set_num_threads(THREADS)

    print("=== LAB 9: LATENCY BENCHMARK ===")

    print("CPU threads:", THREADS)
    print("Warm-up iterations:", WARMUP)
    print("Measured repetitions:", RUNS)

    # Load trained Teacher CNN

    model = TeacherCNN().cpu()

    model.load_state_dict(
        torch.load(
            LAB07 / "checkpoints" / "teacher_best.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    # Load a real Fashion-MNIST sample

    _, _, test_loader = get_loaders(
        batch_size=128
    )

    images, _ = next(iter(test_loader))

    sample = images[:1].contiguous()

    print("Input shape:", sample.shape)

    latencies = []

    with torch.inference_mode():

        # Cold-start inference

        start = time.perf_counter()

        model(sample)

        cold_start = (
            time.perf_counter() - start
        ) * 1000

        print(
            f"\nCold-start latency: "
            f"{cold_start:.4f} ms"
        )

        # Warm-up

        for _ in range(WARMUP):

            model(sample)

        print("Warm-up complete!")

        # Measure steady-state inference

        for _ in range(RUNS):

            start = time.perf_counter()

            model(sample)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

    # Calculate latency statistics

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))

    mean = float(np.mean(latencies))
    std = float(np.std(latencies))

    minimum = float(np.min(latencies))
    maximum = float(np.max(latencies))

    throughput = 1000 / mean

    cold_start_ratio = cold_start / p50

    print("\n=== LATENCY RESULTS ===")

    print(f"Mean latency: {mean:.4f} ms")
    print(f"p50 latency: {p50:.4f} ms")
    print(f"p95 latency: {p95:.4f} ms")
    print(f"p99 latency: {p99:.4f} ms")
    print(f"Minimum latency: {minimum:.4f} ms")
    print(f"Maximum latency: {maximum:.4f} ms")
    print(f"Standard deviation: {std:.4f} ms")

    print(
        f"Throughput: "
        f"{throughput:.2f} samples/sec"
    )

    print(
        f"Cold-start / p50 ratio: "
        f"{cold_start_ratio:.2f}x"
    )

    # Save individual measurements

    raw_path = RESULTS / "latency_samples.csv"

    with open(
        raw_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "iteration",
            "latency_ms"
        ])

        for index, latency in enumerate(
            latencies,
            start=1
        ):

            writer.writerow([
                index,
                latency
            ])

    # Save summary

    summary = {
        "cold_start_ms": cold_start,
        "mean_ms": mean,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "minimum_ms": minimum,
        "maximum_ms": maximum,
        "std_ms": std,
        "throughput_samples_sec": throughput,
        "cold_start_ratio": cold_start_ratio,
        "warmup": WARMUP,
        "repetitions": RUNS,
        "cpu_threads": THREADS,
        "batch_size": 1,
        "seed": SEED
    }

    summary_path = RESULTS / "latency_summary.csv"

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=summary.keys()
        )

        writer.writeheader()
        writer.writerow(summary)

    # Plot latency histogram

    plt.figure(figsize=(10, 6))

    plt.hist(
        latencies,
        bins=20,
        color="steelblue",
        edgecolor="black",
        alpha=0.8
    )

    plt.axvline(
        p50,
        color="green",
        linestyle="--",
        label=f"p50 = {p50:.4f} ms"
    )

    plt.axvline(
        p95,
        color="orange",
        linestyle="--",
        label=f"p95 = {p95:.4f} ms"
    )

    plt.axvline(
        p99,
        color="red",
        linestyle="--",
        label=f"p99 = {p99:.4f} ms"
    )

    plt.xlabel("Inference latency (ms)")
    plt.ylabel("Frequency")

    plt.title(
        "Fashion-MNIST CNN Inference Latency"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "latency_histogram.png",
        dpi=160
    )

    plt.close()

    print("\nResults saved:")
    print("latency_samples.csv")
    print("latency_summary.csv")
    print("latency_histogram.png")

    print("\nTask 2 complete!")


if __name__ == "__main__":
    main()
