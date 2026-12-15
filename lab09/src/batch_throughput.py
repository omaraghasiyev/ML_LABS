
import sys
import csv
import time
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

from latency_benchmark import set_seed

RESULTS = LAB09 / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]

WARMUP = 10
RUNS = 100
THREADS = 2


def benchmark_batch(model, images):

    latencies = []

    with torch.inference_mode():

        for _ in range(WARMUP):

            model(images)

        for _ in range(RUNS):

            start = time.perf_counter()

            model(images)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

    mean_latency = float(np.mean(latencies))

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))

    batch_size = images.shape[0]

    throughput = (
        batch_size * 1000 / mean_latency
    )

    return {
        "batch_size": batch_size,
        "mean_latency_ms": mean_latency,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "throughput_samples_sec": throughput,
        "latency_per_sample_ms": (
            mean_latency / batch_size
        ),
        "cpu_threads": THREADS,
        "warmup": WARMUP,
        "repetitions": RUNS
    }


def main():

    set_seed()

    torch.set_num_threads(THREADS)

    print("=== LAB 9: BATCH THROUGHPUT ===")

    print("CPU threads:", THREADS)
    print("Warm-up iterations:", WARMUP)
    print("Repetitions:", RUNS)

    model = TeacherCNN().cpu()

    model.load_state_dict(
        torch.load(
            LAB07 / "checkpoints" / "teacher_best.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    _, _, test_loader = get_loaders(
        batch_size=128
    )

    images, _ = next(iter(test_loader))

    results = []

    for batch_size in BATCH_SIZES:

        print(
            f"\n=== BATCH SIZE {batch_size} ===",
            flush=True
        )

        batch = images[:batch_size].contiguous()

        row = benchmark_batch(
            model,
            batch
        )

        results.append(row)

        print(
            f"Mean batch latency: "
            f"{row['mean_latency_ms']:.4f} ms"
        )

        print(
            f"p50 latency: "
            f"{row['p50_ms']:.4f} ms"
        )

        print(
            f"p95 latency: "
            f"{row['p95_ms']:.4f} ms"
        )

        print(
            f"p99 latency: "
            f"{row['p99_ms']:.4f} ms"
        )

        print(
            f"Throughput: "
            f"{row['throughput_samples_sec']:.2f} "
            f"samples/sec"
        )

        print(
            f"Latency per sample: "
            f"{row['latency_per_sample_ms']:.4f} ms"
        )

    baseline = results[0]["throughput_samples_sec"]

    for row in results:

        row["throughput_speedup"] = (
            row["throughput_samples_sec"]
            / baseline
        )

    output_file = RESULTS / "batch_throughput.csv"

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    batch_sizes = [
        row["batch_size"]
        for row in results
    ]

    throughputs = [
        row["throughput_samples_sec"]
        for row in results
    ]

    latencies = [
        row["mean_latency_ms"]
        for row in results
    ]

    # Throughput scaling plot

    plt.figure(figsize=(10, 6))

    plt.plot(
        batch_sizes,
        throughputs,
        marker="o",
        linewidth=2
    )

    plt.xscale("log", base=2)

    plt.xticks(
        batch_sizes,
        batch_sizes
    )

    plt.xlabel("Batch size")
    plt.ylabel("Throughput (samples/sec)")
    plt.title("Throughput vs Batch Size")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "throughput_vs_batch.png",
        dpi=160
    )

    plt.close()

    # Batch latency plot

    plt.figure(figsize=(10, 6))

    plt.plot(
        batch_sizes,
        latencies,
        marker="o",
        linewidth=2
    )

    plt.xscale("log", base=2)

    plt.xticks(
        batch_sizes,
        batch_sizes
    )

    plt.xlabel("Batch size")
    plt.ylabel("Mean batch latency (ms)")
    plt.title("Latency vs Batch Size")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "latency_vs_batch.png",
        dpi=160
    )

    plt.close()

    best = max(
        results,
        key=lambda row: row["throughput_samples_sec"]
    )

    print("\n=== FINAL COMPARISON ===")

    for row in results:

        print(
            f"Batch {row['batch_size']:3d} "
            f"| Latency: "
            f"{row['mean_latency_ms']:.4f} ms "
            f"| Throughput: "
            f"{row['throughput_samples_sec']:.2f} "
            f"samples/sec "
            f"| Speedup: "
            f"{row['throughput_speedup']:.2f}x"
        )

    print("\n=== BEST CONFIGURATION ===")

    print("Best batch size:", best["batch_size"])

    print(
        f"Maximum throughput: "
        f"{best['throughput_samples_sec']:.2f} "
        f"samples/sec"
    )

    print("\nResults saved:")
    print("batch_throughput.csv")
    print("throughput_vs_batch.png")
    print("latency_vs_batch.png")

    print("\nTask 3 complete!")


if __name__ == "__main__":
    main()
