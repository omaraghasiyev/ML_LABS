
import sys
import csv
import time
import copy
import statistics
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
LAB07 = ROOT / "lab07"
LAB08 = ROOT / "lab08"

sys.path.insert(0, str(ROOT / "lab03" / "src"))
sys.path.insert(0, str(LAB07 / "src"))

from data import get_loaders
from models import TeacherCNN

RESULTS = LAB08 / "results"
CHECKPOINTS = LAB08 / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
torch.set_num_threads(2)

torch.backends.quantized.engine = "fbgemm"

WARMUP = 25
RUNS = 100


def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in loader:

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += len(labels)

    return correct / total


def benchmark_latency(model, sample):

    model.eval()

    times = []

    with torch.inference_mode():

        for _ in range(WARMUP):
            model(sample)

        for _ in range(RUNS):

            start = time.perf_counter()

            model(sample)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            times.append(elapsed)

    return statistics.median(times)


def main():

    print("=== LAB 8: DYNAMIC QUANTIZATION ===")

    print(
        "Quantization backend:",
        torch.backends.quantized.engine
    )

    _, _, test_loader = get_loaders(
        batch_size=128
    )

    print("Test samples:", len(test_loader.dataset))

    baseline = TeacherCNN().cpu()

    baseline.load_state_dict(
        torch.load(
            LAB07 / "checkpoints" / "teacher_best.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    baseline.eval()

    quantized = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(baseline),
        {nn.Linear},
        dtype=torch.qint8
    )

    quantized.eval()

    sample = next(iter(test_loader))[0][:1]

    models = [
        ("baseline_fp32", baseline),
        ("dynamic_int8", quantized)
    ]

    results = []

    for name, model in models:

        print(f"\nEvaluating {name}...", flush=True)

        accuracy = evaluate(model, test_loader)

        latency = benchmark_latency(model, sample)

        model_path = CHECKPOINTS / f"{name}.pt"

        torch.save(
            model.state_dict(),
            model_path
        )

        size_mb = model_path.stat().st_size / 1048576

        results.append({
            "model": name,
            "accuracy": accuracy,
            "size_mb": size_mb,
            "latency_ms": latency,
            "backend": "fbgemm" if name == "dynamic_int8"
            else "none"
        })

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Model size: {size_mb:.4f} MB")
        print(f"Median latency: {latency:.4f} ms")

    base = results[0]
    quant = results[1]

    size_reduction = (
        1 - quant["size_mb"] / base["size_mb"]
    ) * 100

    speedup = (
        base["latency_ms"] / quant["latency_ms"]
    )

    accuracy_drop = (
        base["accuracy"] - quant["accuracy"]
    ) * 100

    print("\n=== COMPARISON ===")
    print(f"Size reduction: {size_reduction:.2f}%")
    print(f"Speedup: {speedup:.4f}x")
    print(f"Accuracy drop: {accuracy_drop:.4f} pp")

    output_file = RESULTS / "dynamic_quantization.csv"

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

    print("\nResults saved:", output_file)
    print("Task 2 complete!")


if __name__ == "__main__":
    main()
