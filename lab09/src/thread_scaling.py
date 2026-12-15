
import sys
import csv
import time
from pathlib import Path

import numpy as np
import torch
import psutil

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

MAX_THREADS = psutil.cpu_count(logical=True) or 1

THREAD_COUNTS = sorted(
    set([1, 2, 4, 8, MAX_THREADS])
)

WARMUP = 10
RUNS = 100


def benchmark_threads(model, sample, threads):

    torch.set_num_threads(threads)

    latencies = []

    with torch.inference_mode():

        # Warm-up after changing CPU thread count

        for _ in range(WARMUP):

            model(sample)

        # Measure steady-state inference

        for _ in range(RUNS):

            start = time.perf_counter()

            model(sample)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

    mean_latency = float(np.mean(latencies))

    return {
        "threads": threads,

        "actual_threads": torch.get_num_threads(),

        "mean_latency_ms": mean_latency,

        "p50_ms": float(
            np.percentile(latencies, 50)
        ),

        "p95_ms": float(
            np.percentile(latencies, 95)
        ),

        "p99_ms": float(
            np.percentile(latencies, 99)
        ),

        "std_ms": float(
            np.std(latencies)
        ),

        "throughput_samples_sec":
            1000 / mean_latency,

        "maximum_logical_cores": MAX_THREADS,

        "oversubscription":
            threads > MAX_THREADS,

        "batch_size": 1,

        "warmup": WARMUP,

        "repetitions": RUNS
    }


def main():

    set_seed()

    torch.set_num_threads(1)

    print("=== LAB 9: CPU THREAD SCALING ===")

    print(
        "Physical cores:",
        psutil.cpu_count(logical=False)
    )

    print("Logical cores:", MAX_THREADS)
    print("Thread configurations:", THREAD_COUNTS)
    print("Warm-up iterations:", WARMUP)
    print("Measured repetitions:", RUNS)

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

    sample = images[:1].contiguous()

    results = []

    for threads in THREAD_COUNTS:

        print(
            f"\n=== {threads} CPU THREADS ===",
            flush=True
        )

        row = benchmark_threads(
            model,
            sample,
            threads
        )

        results.append(row)

        print(
            "Actual CPU threads:",
            row["actual_threads"]
        )

        print(
            f"Mean latency: "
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

        if row["oversubscription"]:

            print("Oversubscription: YES")

    baseline = results[0]["p50_ms"]

    for row in results:

        row["actual_speedup"] = (
            baseline / row["p50_ms"]
        )

        row["ideal_speedup"] = row["threads"]

        row["parallel_efficiency_percent"] = (
            row["actual_speedup"]
            / row["threads"]
        ) * 100

    output_file = RESULTS / "thread_scaling.csv"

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

    threads = [
        row["threads"]
        for row in results
    ]

    actual_speedup = [
        row["actual_speedup"]
        for row in results
    ]

    ideal_speedup = [
        row["ideal_speedup"]
        for row in results
    ]

    latency = [
        row["p50_ms"]
        for row in results
    ]

    # Actual vs ideal speedup

    plt.figure(figsize=(10, 6))

    plt.plot(
        threads,
        actual_speedup,
        marker="o",
        linewidth=2,
        label="Measured speedup"
    )

    plt.plot(
        threads,
        ideal_speedup,
        linestyle="--",
        marker="s",
        label="Ideal linear speedup"
    )

    plt.axvline(
        MAX_THREADS,
        linestyle=":",
        color="gray",
        label="Maximum logical cores"
    )

    plt.xticks(threads)

    plt.xlabel("CPU thread count")
    plt.ylabel("Speedup relative to one thread")

    plt.title(
        "CPU Thread Scaling: Measured vs Ideal"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "thread_speedup.png",
        dpi=160
    )

    plt.close()

    # Latency vs CPU threads

    plt.figure(figsize=(10, 6))

    plt.plot(
        threads,
        latency,
        marker="o",
        linewidth=2
    )

    plt.xticks(threads)

    plt.xlabel("CPU thread count")
    plt.ylabel("Median latency (ms)")
    plt.title("Inference Latency vs CPU Threads")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "latency_vs_threads.png",
        dpi=160
    )

    plt.close()

    print("\n=== FINAL COMPARISON ===")

    for row in results:

        print(
            f"Threads: {row['threads']} "
            f"| p50: {row['p50_ms']:.4f} ms "
            f"| Speedup: "
            f"{row['actual_speedup']:.2f}x "
            f"| Ideal: "
            f"{row['ideal_speedup']}x "
            f"| Efficiency: "
            f"{row['parallel_efficiency_percent']:.2f}%"
        )

    best = min(
        results,
        key=lambda row: row["p50_ms"]
    )

    print("\n=== BEST CONFIGURATION ===")

    print("Best thread count:", best["threads"])

    print(
        f"Lowest median latency: "
        f"{best['p50_ms']:.4f} ms"
    )

    print("\nResults saved:")
    print("thread_scaling.csv")
    print("thread_speedup.png")
    print("latency_vs_threads.png")

    print("\nTask 4 complete!")


if __name__ == "__main__":
    main()
