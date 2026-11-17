
import csv
import sys
import time
import gc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "lab06" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lab03" / "src"))

from data import get_loaders

BATCH_SIZE = 128
WORKER_COUNTS = [0, 1, 2, 4, 8]

# Measure the same number of batches per configuration.
MAX_BATCHES = 100

def benchmark_workers(dataset, num_workers):
    generator = torch.Generator().manual_seed(42)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        persistent_workers=False,
    )

    iterator = None
    samples = 0
    start = time.perf_counter()

    try:
        # Includes worker startup time.
        iterator = iter(loader)

        for batch_index, (images, labels) in enumerate(
            iterator
        ):
            samples += images.size(0)

            if batch_index + 1 >= MAX_BATCHES:
                break

        elapsed = time.perf_counter() - start

        return {
            "num_workers": num_workers,
            "samples": samples,
            "seconds": elapsed,
            "samples_per_second": samples / elapsed,
            "status": "OK",
        }

    finally:
        # Explicitly release worker processes on Windows.
        del iterator
        del loader
        gc.collect()

def main():
    torch.set_num_threads(4)

    print("Loading Fashion-MNIST dataset...", flush=True)
    train_loader, _, _ = get_loaders(
        batch_size=BATCH_SIZE
    )

    dataset = train_loader.dataset
    rows = []

    print("\n=== DATA LOADING BENCHMARK ===")
    print("Batch size:", BATCH_SIZE)
    print("Batches per test:", MAX_BATCHES)

    for workers in WORKER_COUNTS:
        print(
            f"\nTesting num_workers={workers}...",
            flush=True
        )

        try:
            result = benchmark_workers(
                dataset, workers
            )

            print(
                f"Time: {result['seconds']:.3f}s | "
                f"Throughput: "
                f"{result['samples_per_second']:.2f} "
                f"samples/s",
                flush=True
            )

        except (RuntimeError, OSError, MemoryError) as error:
            print(
                f"FAILED: {type(error).__name__}: {error}",
                flush=True
            )
            result = {
                "num_workers": workers,
                "samples": 0,
                "seconds": "",
                "samples_per_second": "",
                "status": "FAILED",
            }

        rows.append(result)

        with open(
            RESULTS / "workers_study.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(rows)

    successful = [
        row for row in rows
        if row["status"] == "OK"
    ]

    if successful:
        counts = [
            row["num_workers"] for row in successful
        ]
        speeds = [
            row["samples_per_second"]
            for row in successful
        ]

        plt.figure(figsize=(8, 5))
        plt.bar(
            [str(n) for n in counts],
            speeds
        )
        plt.title("Data Loading Throughput vs Workers")
        plt.xlabel("Number of DataLoader Workers")
        plt.ylabel("Throughput (samples/second)")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            RESULTS / "workers_throughput.png",
            dpi=200
        )
        plt.close()

        best = max(
            successful,
            key=lambda x: x["samples_per_second"]
        )

        print("\n=== BEST CONFIGURATION ===")
        print("Workers:", best["num_workers"])
        print(
            "Throughput:",
            round(best["samples_per_second"], 2),
            "samples/s"
        )

    print("\nSaved workers_study.csv")
    print("Saved workers_throughput.png")
    print("\nWorkers benchmark complete!")

if __name__ == "__main__":
    main()