
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from codecarbon import OfflineEmissionsTracker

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

SEED = 42
THREADS = 2

TRAIN_SAMPLES = 4096
BATCH_SIZE = 128
EPOCHS = 1

INFERENCE_RUNS = 10000
COUNTRY = "POL"


def create_tracker(name):

    return OfflineEmissionsTracker(
        country_iso_code=COUNTRY,
        project_name=name,
        measure_power_secs=1,
        tracking_mode="machine",
        output_dir=str(RESULTS),
        output_file=f"{name}_emissions.csv",
        save_to_file=True,
        log_level="warning"
    )


def read_measurement(name, samples, seconds):

    path = RESULTS / f"{name}_emissions.csv"

    df = pd.read_csv(path)

    record = df.iloc[-1]

    energy_kwh = float(
        record["energy_consumed"]
    )

    emissions_kg = float(
        record["emissions"]
    )

    return {
        "workload": name,
        "duration_seconds": seconds,
        "samples": samples,
        "energy_kwh": energy_kwh,
        "energy_wh": energy_kwh * 1000,
        "energy_joules": energy_kwh * 3600000,
        "emissions_kg": emissions_kg,
        "emissions_grams": emissions_kg * 1000,
        "energy_per_sample_joules":
            energy_kwh * 3600000 / samples,
        "country": COUNTRY,
        "cpu_threads": THREADS
    }


def measure_training(train_loader):

    print("\n=== TRAINING ENERGY ===", flush=True)

    model = TeacherCNN().cpu()

    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    tracker = create_tracker("training")

    tracker.start()

    start = time.perf_counter()

    correct = 0
    total = 0
    total_loss = 0.0

    try:

        for epoch in range(EPOCHS):

            for images, labels in train_loader:

                optimizer.zero_grad(
                    set_to_none=True
                )

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

                loss.backward()

                optimizer.step()

                total_loss += (
                    loss.item() * len(labels)
                )

                correct += (
                    outputs.argmax(dim=1)
                    == labels
                ).sum().item()

                total += len(labels)

    finally:

        duration = (
            time.perf_counter() - start
        )

        tracker.stop()

    print("Training samples:", total)

    print(
        f"Training accuracy: "
        f"{correct / total:.4f}"
    )

    print(
        f"Training loss: "
        f"{total_loss / total:.4f}"
    )

    return read_measurement(
        "training",
        total,
        duration
    )


def measure_inference(test_loader):

    print("\n=== INFERENCE ENERGY ===", flush=True)

    model = TeacherCNN().cpu()

    model.load_state_dict(
        torch.load(
            LAB07 / "checkpoints" / "teacher_best.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    images, _ = next(iter(test_loader))

    sample = images[:1].contiguous()

    # Warm-up outside the tracked interval

    with torch.inference_mode():

        for _ in range(10):

            model(sample)

    tracker = create_tracker("inference")

    tracker.start()

    start = time.perf_counter()

    try:

        with torch.inference_mode():

            for i in range(INFERENCE_RUNS):

                model(sample)

                if (i + 1) % 2000 == 0:

                    print(
                        f"Inference: "
                        f"{i + 1}/{INFERENCE_RUNS}",
                        flush=True
                    )

    finally:

        duration = (
            time.perf_counter() - start
        )

        tracker.stop()

    return read_measurement(
        "inference",
        INFERENCE_RUNS,
        duration
    )


def plot_results(results):

    names = [
        row["workload"]
        for row in results
    ]

    energy = [
        row["energy_wh"]
        for row in results
    ]

    emissions = [
        row["emissions_grams"]
        for row in results
    ]

    plt.figure(figsize=(8, 5))

    plt.bar(names, energy)

    plt.ylabel("Energy consumption (Wh)")
    plt.title("Training vs Inference Energy")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "energy_comparison.png",
        dpi=160
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.bar(names, emissions)

    plt.ylabel("Carbon emissions (g CO2eq)")
    plt.title("Training vs Inference Carbon Emissions")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "carbon_comparison.png",
        dpi=160
    )

    plt.close()


def main():

    set_seed()

    torch.set_num_threads(THREADS)

    print("=== LAB 9: ENERGY AND CARBON ===")

    print("CPU threads:", THREADS)
    print("Country:", COUNTRY)
    print("Training epochs:", EPOCHS)
    print("Training samples:", TRAIN_SAMPLES)
    print("Inference runs:", INFERENCE_RUNS)

    train_loader, _, test_loader = get_loaders(
        batch_size=BATCH_SIZE
    )

    generator = torch.Generator().manual_seed(SEED)

    indices = torch.randperm(
        len(train_loader.dataset),
        generator=generator
    )[:TRAIN_SAMPLES].tolist()

    subset = Subset(
        train_loader.dataset,
        indices
    )

    training_loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    training = measure_training(
        training_loader
    )

    inference = measure_inference(
        test_loader
    )

    results = [training, inference]

    df = pd.DataFrame(results)

    df.to_csv(
        RESULTS / "energy_carbon_summary.csv",
        index=False
    )

    plot_results(results)

    print("\n=== FINAL ENERGY RESULTS ===")

    for row in results:

        print(
            f"\n--- {row['workload'].upper()} ---"
        )

        print(
            f"Duration: "
            f"{row['duration_seconds']:.4f} s"
        )

        print("Samples:", row["samples"])

        print(
            f"Energy: "
            f"{row['energy_kwh']:.10f} kWh"
        )

        print(
            f"Energy: "
            f"{row['energy_wh']:.8f} Wh"
        )

        print(
            f"Energy: "
            f"{row['energy_joules']:.6f} J"
        )

        print(
            f"Carbon emissions: "
            f"{row['emissions_grams']:.8f} g CO2eq"
        )

        print(
            f"Energy per sample: "
            f"{row['energy_per_sample_joules']:.8f} J"
        )

    print("\nResults saved:")
    print("training_emissions.csv")
    print("inference_emissions.csv")
    print("energy_carbon_summary.csv")
    print("energy_comparison.png")
    print("carbon_comparison.png")

    print("\nTask 6 complete!")


if __name__ == "__main__":
    main()
