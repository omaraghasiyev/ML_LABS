
import csv
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from latency_benchmark import set_seed

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "lab09" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

MATRIX_SIZES = [128, 256, 512, 1024, 2048]

N = 10_000_000

THREADS = 2
WARMUP = 10
RUNS = 100

PEAK_GFLOPS = 192.0


def benchmark(operation):

    times = []

    with torch.inference_mode():

        for _ in range(WARMUP):

            operation()

        for _ in range(RUNS):

            start = time.perf_counter()

            operation()

            elapsed = (
                time.perf_counter() - start
            )

            times.append(elapsed)

    return float(np.median(times))


def benchmark_memory():

    print("\n=== MEMORY BANDWIDTH ===")

    a = torch.rand(N, dtype=torch.float32)
    b = torch.rand(N, dtype=torch.float32)
    c = torch.empty_like(a)

    seconds = benchmark(
        lambda: torch.add(a, b, out=c)
    )

    # Two input reads and one output write

    bytes_transferred = 3 * 4 * N

    bandwidth = (
        bytes_transferred / seconds / 1e9
    )

    gflops = N / seconds / 1e9

    result = {
        "workload": "elementwise_add",
        "size": N,
        "median_ms": seconds * 1000,
        "gflops": gflops,
        "bandwidth_gb_s": bandwidth,
        "arithmetic_intensity": 1 / 12
    }

    print("Number of elements:", N)

    print(
        f"Median latency: "
        f"{seconds * 1000:.4f} ms"
    )

    print(
        f"Achieved bandwidth: "
        f"{bandwidth:.4f} GB/s"
    )

    print(
        f"Achieved GFLOP/s: "
        f"{gflops:.4f}"
    )

    return result


def benchmark_matmul(n):

    a = torch.rand(
        n, n, dtype=torch.float32
    )

    b = torch.rand(
        n, n, dtype=torch.float32
    )

    c = torch.empty_like(a)

    seconds = benchmark(
        lambda: torch.mm(a, b, out=c)
    )

    flops = 2 * n ** 3

    minimum_bytes = 3 * n ** 2 * 4

    gflops = flops / seconds / 1e9

    intensity = flops / minimum_bytes

    return {
        "workload": "matrix_multiplication",
        "size": n,
        "median_ms": seconds * 1000,
        "gflops": gflops,
        "bandwidth_gb_s": None,
        "arithmetic_intensity": intensity
    }


def plot_roofline(results, bandwidth):

    intensity = np.logspace(-2, 3, 500)

    roofline = np.minimum(
        PEAK_GFLOPS,
        bandwidth * intensity
    )

    ridge_point = PEAK_GFLOPS / bandwidth

    plt.figure(figsize=(11, 7))

    plt.loglog(
        intensity,
        roofline,
        linewidth=2,
        label="Estimated roofline"
    )

    plt.axhline(
        PEAK_GFLOPS,
        linestyle="--",
        color="gray",
        label="Theoretical compute peak"
    )

    plt.axvline(
        ridge_point,
        linestyle=":",
        color="red",
        label="Ridge point"
    )

    for row in results:

        x = row["arithmetic_intensity"]
        y = row["gflops"]

        if row["workload"] == "elementwise_add":

            name = "Element-wise add"

        else:

            name = f"MatMul {row['size']}"

        plt.scatter(x, y, s=80)

        plt.annotate(
            name,
            (x, y),
            xytext=(5, 6),
            textcoords="offset points"
        )

    plt.xlabel(
        "Arithmetic intensity (FLOP/byte)"
    )

    plt.ylabel("Performance (GFLOP/s)")

    plt.title(
        "CPU Roofline-Style Performance Analysis"
    )

    plt.legend()

    plt.grid(
        True,
        which="both",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS / "roofline_plot.png",
        dpi=160
    )

    plt.close()


def plot_matmul(results):

    rows = [
        row for row in results
        if row["workload"] ==
        "matrix_multiplication"
    ]

    sizes = [
        row["size"] for row in rows
    ]

    performance = [
        row["gflops"] for row in rows
    ]

    plt.figure(figsize=(10, 6))

    plt.plot(
        sizes,
        performance,
        marker="o",
        linewidth=2,
        label="Measured GFLOP/s"
    )

    plt.axhline(
        PEAK_GFLOPS,
        linestyle="--",
        color="red",
        label="Estimated theoretical peak"
    )

    plt.xscale("log", base=2)

    plt.xticks(sizes, sizes)

    plt.xlabel("Matrix size")
    plt.ylabel("GFLOP/s")

    plt.title(
        "Matrix Multiplication Performance"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "matmul_performance.png",
        dpi=160
    )

    plt.close()


def main():

    set_seed()

    torch.set_num_threads(THREADS)

    print("=== LAB 9: ROOFLINE EXPERIMENT ===")

    print("CPU: Intel Core i3-1115G4")

    print("CPU threads:", THREADS)
    print("Warm-up iterations:", WARMUP)
    print("Measured repetitions:", RUNS)

    print(
        "Estimated theoretical FP32 peak:",
        PEAK_GFLOPS,
        "GFLOP/s"
    )

    memory = benchmark_memory()

    bandwidth = memory["bandwidth_gb_s"]

    ridge_point = PEAK_GFLOPS / bandwidth

    print(
        f"\nEstimated ridge point: "
        f"{ridge_point:.4f} FLOP/byte"
    )

    results = [memory]

    for n in MATRIX_SIZES:

        print(
            f"\n=== MATRIX {n} x {n} ===",
            flush=True
        )

        row = benchmark_matmul(n)

        results.append(row)

        print(
            f"Median latency: "
            f"{row['median_ms']:.4f} ms"
        )

        print(
            f"Achieved GFLOP/s: "
            f"{row['gflops']:.4f}"
        )

        print(
            f"Arithmetic intensity: "
            f"{row['arithmetic_intensity']:.4f} "
            f"FLOP/byte"
        )

    for row in results:

        intensity = row[
            "arithmetic_intensity"
        ]

        if intensity < ridge_point:

            classification = "memory-bound"

        else:

            classification = "compute-bound"

        estimated_roof = min(
            PEAK_GFLOPS,
            bandwidth * intensity
        )

        row["classification"] = classification

        row["estimated_roof_gflops"] = (
            estimated_roof
        )

        row["theoretical_peak_gflops"] = (
            PEAK_GFLOPS
        )

        row["compute_peak_utilization_percent"] = (
            row["gflops"] / PEAK_GFLOPS
        ) * 100

        row["ridge_point"] = ridge_point

        row["cpu_threads"] = THREADS

        row["warmup"] = WARMUP

        row["repetitions"] = RUNS

    output_file = RESULTS / "roofline_results.csv"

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

    plot_roofline(results, bandwidth)

    plot_matmul(results)

    print("\n=== FINAL ROOFLINE RESULTS ===")

    for row in results:

        print(
            f"{row['workload']:24s} "
            f"| Size: {row['size']:8d} "
            f"| GFLOP/s: {row['gflops']:.4f} "
            f"| Intensity: "
            f"{row['arithmetic_intensity']:.4f} "
            f"| {row['classification']}"
        )

    print("\nResults saved:")
    print("roofline_results.csv")
    print("roofline_plot.png")
    print("matmul_performance.png")

    print("\nTask 5 complete!")


if __name__ == "__main__":
    main()
