
import sys
import csv
import time
import statistics
from pathlib import Path

import numpy as np
import torch
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
LAB07 = ROOT / "lab07"
LAB08 = ROOT / "lab08"

sys.path.insert(0, str(ROOT / "lab03" / "src"))
sys.path.insert(0, str(LAB07 / "src"))

from data import get_loaders
from models import TeacherCNN

from dynamic_quantization import (
    evaluate,
    benchmark_latency
)

RESULTS = LAB08 / "results"
CHECKPOINTS = LAB08 / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
torch.set_num_threads(2)

WARMUP = 25
RUNS = 100
TOLERANCE = 1e-4


def benchmark_onnx(session, sample):

    inputs = {
        "input": sample.numpy()
    }

    times = []

    for _ in range(WARMUP):

        session.run(None, inputs)

    for _ in range(RUNS):

        start = time.perf_counter()

        session.run(None, inputs)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        times.append(elapsed)

    return statistics.median(times)


def main():

    print("=== LAB 8: ONNX EXPORT ===")

    _, _, test_loader = get_loaders(
        batch_size=128
    )

    model = TeacherCNN().cpu()

    model.load_state_dict(
        torch.load(
            LAB07 / "checkpoints" / "teacher_best.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    sample = next(iter(test_loader))[0][:1]

    onnx_path = CHECKPOINTS / "teacher_model.onnx"

    print("Exporting model to ONNX...", flush=True)

    torch.onnx.export(
        model,
        sample,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    )

    print("ONNX export complete!")

    # Validate ONNX model structure

    onnx_model = onnx.load(str(onnx_path))

    onnx.checker.check_model(onnx_model)

    print("ONNX model structure: VALID")

    # Create ONNX Runtime CPU session

    options = ort.SessionOptions()

    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    print("Provider:", session.get_providers())

    # Compare PyTorch and ONNX outputs

    max_difference = 0.0
    correct = 0
    total = 0

    print("\nValidating ONNX outputs...", flush=True)

    with torch.inference_mode():

        for images, labels in test_loader:

            pytorch_output = model(images).numpy()

            onnx_output = session.run(
                None,
                {"input": images.numpy()}
            )[0]

            difference = np.max(
                np.abs(pytorch_output - onnx_output)
            )

            max_difference = max(
                max_difference,
                float(difference)
            )

            predictions = np.argmax(
                onnx_output,
                axis=1
            )

            correct += (
                predictions == labels.numpy()
            ).sum()

            total += len(labels)

    onnx_accuracy = float(correct / total)

    validation_passed = (
        max_difference <= TOLERANCE
    )

    print("Test samples:", total)

    print(
        f"Maximum absolute difference: "
        f"{max_difference:.10f}"
    )

    print(f"Required tolerance: {TOLERANCE}")

    print(
        "Validation:",
        "PASSED" if validation_passed
        else "FAILED"
    )

    # Evaluate PyTorch model

    pytorch_accuracy = evaluate(
        model,
        test_loader
    )

    pytorch_latency = benchmark_latency(
        model,
        sample
    )

    onnx_latency = benchmark_onnx(
        session,
        sample
    )

    pytorch_size = (
        LAB07 / "checkpoints" / "teacher_best.pt"
    ).stat().st_size / 1048576

    onnx_size = onnx_path.stat().st_size / 1048576

    speedup = pytorch_latency / onnx_latency

    print("\n=== PYTORCH VS ONNX ===")

    print(f"PyTorch accuracy: {pytorch_accuracy:.4f}")
    print(f"ONNX accuracy: {onnx_accuracy:.4f}")

    print(f"PyTorch size: {pytorch_size:.4f} MB")
    print(f"ONNX size: {onnx_size:.4f} MB")

    print(f"PyTorch latency: {pytorch_latency:.4f} ms")
    print(f"ONNX latency: {onnx_latency:.4f} ms")

    print(f"ONNX speedup: {speedup:.4f}x")

    results = [
        {
            "model": "pytorch_fp32",
            "accuracy": pytorch_accuracy,
            "size_mb": pytorch_size,
            "latency_ms": pytorch_latency,
            "max_absolute_difference": 0.0,
            "validation_passed": True
        },
        {
            "model": "onnx_fp32",
            "accuracy": onnx_accuracy,
            "size_mb": onnx_size,
            "latency_ms": onnx_latency,
            "max_absolute_difference": max_difference,
            "validation_passed": validation_passed
        }
    ]

    output_file = RESULTS / "onnx_export.csv"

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

    print("\nONNX model saved:", onnx_path)
    print("Results saved:", output_file)

    if not validation_passed:
        raise RuntimeError(
            "ONNX numerical validation failed!"
        )

    print("Task 4 complete!")


if __name__ == "__main__":
    main()
