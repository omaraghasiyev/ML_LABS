
import sys
import csv
import copy
from pathlib import Path

import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset

from torch.ao.quantization import (
    fuse_modules,
    get_default_qconfig,
    prepare,
    convert
)

ROOT = Path(__file__).resolve().parents[2]
LAB07 = ROOT / "lab07"
LAB08 = ROOT / "lab08"

sys.path.insert(0, str(ROOT / "lab03" / "src"))
sys.path.insert(0, str(LAB07 / "src"))

from data import get_loaders

from models import TeacherCNN, StudentCNN

from structured_pruning import CompactTeacher

from dynamic_quantization import (
    evaluate,
    benchmark_latency
)

from static_quantization import (
    QuantizableTeacherCNN
)

RESULTS = LAB08 / "results"
CHECKPOINTS = LAB08 / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
torch.set_num_threads(2)

torch.backends.quantized.engine = "fbgemm"


def load_model(model, filename):

    checkpoint = LAB07 / "checkpoints" / filename

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    return model.cpu().eval()


def dynamic_quantize(model):

    quantized = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model),
        {nn.Linear},
        dtype=torch.qint8
    )

    return quantized.eval()


def static_quantize(model, calibration_loader):

    wrapped = QuantizableTeacherCNN(
        copy.deepcopy(model)
    ).eval()

    fuse_modules(
        wrapped,
        [
            ["features.0", "features.1"],
            ["features.3", "features.4"],
            ["features.6", "features.7"],
            ["classifier.1", "classifier.2"]
        ],
        inplace=True
    )

    wrapped.qconfig = get_default_qconfig(
        "fbgemm"
    )

    prepared = prepare(
        wrapped,
        inplace=False
    )

    with torch.inference_mode():

        for images, _ in calibration_loader:

            prepared(images)

    quantized = convert(
        prepared,
        inplace=False
    )

    return quantized.eval()


def plot_results(results):

    names = [row["model"] for row in results]

    accuracy = [
        row["accuracy"] * 100
        for row in results
    ]

    latency = [
        row["latency_ms"]
        for row in results
    ]

    size = [
        row["size_mb"]
        for row in results
    ]

    # Accuracy vs latency

    plt.figure(figsize=(10, 6))

    for name, x, y in zip(
        names, latency, accuracy
    ):

        plt.scatter(x, y, s=90, label=name)

    plt.xlabel("Median inference latency (ms)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Accuracy vs Inference Latency")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "accuracy_vs_latency.png",
        dpi=160
    )

    plt.close()

    # Accuracy vs model size

    plt.figure(figsize=(10, 6))

    for name, x, y in zip(
        names, size, accuracy
    ):

        plt.scatter(x, y, s=90, label=name)

    plt.xlabel("Model size (MB)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Accuracy vs Model Size")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "accuracy_vs_size.png",
        dpi=160
    )

    plt.close()

    # Model size comparison

    plt.figure(figsize=(11, 6))

    plt.bar(names, size)

    plt.ylabel("Model size (MB)")
    plt.title("Model Size Comparison")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "model_size_comparison.png",
        dpi=160
    )

    plt.close()


def main():

    print("=== LAB 8: MODEL COMPARISON ===")

    print(
        "Quantization backend:",
        torch.backends.quantized.engine
    )

    train_loader, _, test_loader = get_loaders(
        batch_size=128
    )

    print("Test samples:", len(test_loader.dataset))

    # Load original teacher

    baseline = load_model(
        TeacherCNN(),
        "teacher_best.pt"
    )

    # Load 25% structured pruned teacher

    pruned = load_model(
        CompactTeacher(24, 48, 96),
        "teacher_structured_25.pt"
    )

    # Load distilled student

    distilled = load_model(
        StudentCNN(),
        "distilled_student_best.pt"
    )

    # Create calibration subset

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(train_loader.dataset),
        generator=generator
    )[:500].tolist()

    calibration_loader = DataLoader(
        Subset(train_loader.dataset, indices),
        batch_size=50,
        shuffle=False,
        num_workers=0
    )

    print("Calibration samples: 500")

    # Quantized variants

    print("Preparing model variants...", flush=True)

    dynamic = dynamic_quantize(baseline)

    static = static_quantize(
        baseline,
        calibration_loader
    )

    pruned_quant = dynamic_quantize(pruned)

    distilled_quant = dynamic_quantize(distilled)

    models = [
        ("baseline", baseline),
        ("pruned", pruned),
        ("distilled", distilled),
        ("dynamic_quant", dynamic),
        ("static_quant", static),
        ("pruned_quant", pruned_quant),
        ("distilled_quant", distilled_quant)
    ]

    sample = next(iter(test_loader))[0][:1]

    results = []

    for name, model in models:

        print(
            f"\n=== {name.upper()} ===",
            flush=True
        )

        accuracy = evaluate(
            model,
            test_loader
        )

        latency = benchmark_latency(
            model,
            sample
        )

        model_path = (
            CHECKPOINTS / f"comparison_{name}.pt"
        )

        torch.save(
            model.state_dict(),
            model_path
        )

        size_bytes = model_path.stat().st_size

        size_mb = size_bytes / 1048576

        results.append({
            "model": name,
            "accuracy": accuracy,
            "size_mb": size_mb,
            "size_kb": size_bytes / 1024,
            "latency_ms": latency,
            "batch_size": 1,
            "cpu_threads": 2,
            "backend": (
                "fbgemm"
                if "quant" in name else "none"
            )
        })

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Model size: {size_mb:.4f} MB")
        print(f"Median latency: {latency:.4f} ms")

    base = results[0]

    for row in results:

        row["size_reduction_percent"] = (
            1 - row["size_mb"] / base["size_mb"]
        ) * 100

        row["speedup"] = (
            base["latency_ms"] / row["latency_ms"]
        )

        row["accuracy_drop_pp"] = (
            base["accuracy"] - row["accuracy"]
        ) * 100

    output_file = RESULTS / "model_comparison.csv"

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

    plot_results(results)

    print("\n=== FINAL COMPARISON ===")

    for row in results:

        print(
            f"{row['model']:18s} "
            f"| Accuracy: {row['accuracy']:.4f} "
            f"| Size: {row['size_mb']:.4f} MB "
            f"| Latency: {row['latency_ms']:.4f} ms "
            f"| Speedup: {row['speedup']:.2f}x"
        )

    print("\nResults saved:", output_file)

    print("Graphs saved:")
    print("accuracy_vs_latency.png")
    print("accuracy_vs_size.png")
    print("model_size_comparison.png")

    print("\nModel comparison complete!")


if __name__ == "__main__":
    main()
