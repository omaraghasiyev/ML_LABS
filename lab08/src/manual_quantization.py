
import sys
import csv
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
LAB07 = ROOT / "lab07"
LAB08 = ROOT / "lab08"

sys.path.insert(0, str(LAB07 / "src"))

from models import TeacherCNN

RESULTS_DIR = LAB08 / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
torch.set_num_threads(2)


def quantize_tensor(weights, bits, per_channel=False):

    qmax = 2 ** (bits - 1) - 1

    if per_channel:
        dimensions = tuple(range(1, weights.ndim))
        scale = weights.abs().amax(
            dim=dimensions, keepdim=True
        ) / qmax
    else:
        scale = weights.abs().max() / qmax

    scale = torch.where(
        scale == 0,
        torch.ones_like(scale),
        scale
    )

    quantized = torch.round(weights / scale)
    quantized = torch.clamp(
        quantized, -qmax, qmax
    ).to(torch.int8)

    reconstructed = quantized.float() * scale

    mse = torch.mean(
        (weights - reconstructed) ** 2
    ).item()

    return mse


def main():

    print("=== LAB 8: MANUAL QUANTIZATION ===")

    model = TeacherCNN().cpu()

    checkpoint = LAB07 / "checkpoints" / "teacher_best.pt"

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    weights = model.features[0].weight.detach()

    print("Weight tensor shape:", weights.shape)
    print("Original data type:", weights.dtype)

    results = []

    for bits in [8, 4, 2]:

        for mode in ["per_tensor", "per_channel"]:

            mse = quantize_tensor(
                weights,
                bits,
                per_channel=(mode == "per_channel")
            )

            results.append({
                "bits": bits,
                "mode": mode,
                "mse": mse
            })

            print(
                f"{bits}-bit | {mode:12s} "
                f"| MSE: {mse:.10f}"
            )

    output_file = RESULTS_DIR / "manual_quantization.csv"

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["bits", "mode", "mse"]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved:", output_file)
    print("Task 1 complete!")


if __name__ == "__main__":
    main()
