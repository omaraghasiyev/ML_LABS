
import sys
import csv
import copy
from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torch.ao.quantization import (
    QuantStub,
    DeQuantStub,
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

torch.backends.quantized.engine = "fbgemm"

CALIBRATION_SAMPLES = 500


class QuantizableTeacherCNN(nn.Module):

    def __init__(self, model):

        super().__init__()

        self.quant = QuantStub()

        self.features = model.features
        self.classifier = model.classifier

        self.dequant = DeQuantStub()

    def forward(self, x):

        x = self.quant(x)

        x = self.features(x)
        x = self.classifier(x)

        x = self.dequant(x)

        return x


def main():

    print("=== LAB 8: STATIC QUANTIZATION ===")

    print(
        "Quantization backend:",
        torch.backends.quantized.engine
    )

    train_loader, _, test_loader = get_loaders(
        batch_size=128
    )

    baseline = TeacherCNN().cpu()

    baseline.load_state_dict(
        torch.load(
            LAB07 / "checkpoints" / "teacher_best.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    baseline.eval()

    model = QuantizableTeacherCNN(
        copy.deepcopy(baseline)
    )

    model.eval()

    # Fuse convolution, linear and ReLU layers

    fuse_modules(
        model,
        [
            ["features.0", "features.1"],
            ["features.3", "features.4"],
            ["features.6", "features.7"],
            ["classifier.1", "classifier.2"]
        ],
        inplace=True
    )

    print("Layer fusion complete!")

    # Set quantization configuration

    model.qconfig = get_default_qconfig(
        "fbgemm"
    )

    prepared_model = prepare(
        model,
        inplace=False
    )

    # Randomly select 500 training images

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(train_loader.dataset),
        generator=generator
    )[:CALIBRATION_SAMPLES].tolist()

    calibration_dataset = Subset(
        train_loader.dataset,
        indices
    )

    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=50,
        shuffle=False,
        num_workers=0
    )

    print(
        "Calibration samples:",
        len(calibration_dataset)
    )

    print("Calibrating model...", flush=True)

    with torch.inference_mode():

        for images, _ in calibration_loader:

            prepared_model(images)

    print("Calibration complete!")

    quantized_model = convert(
        prepared_model,
        inplace=False
    )

    quantized_model.eval()

    print("Static quantization complete!")

    sample = next(iter(test_loader))[0][:1]

    models = [
        ("baseline_fp32", baseline),
        ("static_int8", quantized_model)
    ]

    results = []

    for name, current_model in models:

        print(f"\nEvaluating {name}...", flush=True)

        accuracy = evaluate(
            current_model,
            test_loader
        )

        latency = benchmark_latency(
            current_model,
            sample
        )

        if name == "baseline_fp32":

            model_path = CHECKPOINTS / "baseline_fp32.pt"

        else:

            model_path = CHECKPOINTS / "static_int8.pt"

            torch.save(
                current_model.state_dict(),
                model_path
            )

        size_mb = model_path.stat().st_size / 1048576

        results.append({
            "model": name,
            "accuracy": accuracy,
            "size_mb": size_mb,
            "latency_ms": latency,
            "backend": "fbgemm" if name == "static_int8"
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

    output_file = RESULTS / "static_quantization.csv"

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
    print("Task 3 complete!")


if __name__ == "__main__":
    main()
