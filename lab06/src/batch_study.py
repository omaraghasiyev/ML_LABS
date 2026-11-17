
import csv
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "lab06" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lab03" / "src"))

from data import get_loaders
from models import CNN

BATCH_SIZES = [32, 64, 128, 256, 512]
EPOCHS = 5
LR = 0.001
SEED = 42

OUTPUT = RESULTS / "batch_size_study.csv"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MemoryMonitor:
    """Sample process RSS memory during training."""

    def __init__(self):
        self.process = psutil.Process()
        self.peak_bytes = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._monitor,
            daemon=True
        )

    def _monitor(self):
        while not self.stop_event.is_set():
            rss = self.process.memory_info().rss
            self.peak_bytes = max(
                self.peak_bytes, rss
            )
            self.stop_event.wait(0.02)

    def start(self):
        self.peak_bytes = self.process.memory_info().rss
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        return self.peak_bytes / (1024 ** 2)


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images)
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            total += labels.size(0)

    return correct / total


def save_results(rows):
    with open(
        OUTPUT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "batch_size",
                "epochs",
                "training_seconds",
                "throughput_samples_per_sec",
                "peak_process_rss_mb",
                "test_accuracy"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(
        min(4, torch.get_num_threads())
    )

    # Load the dataset once.
    base_train, _, base_test = get_loaders(128)

    train_dataset = base_train.dataset
    test_dataset = base_test.dataset

    results = []

    for batch_size in BATCH_SIZES:
        set_seed(SEED)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(SEED)
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        model = CNN().cpu()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LR
        )

        print(
            f"\n=== BATCH SIZE {batch_size} ===",
            flush=True
        )

        samples_processed = 0
        monitor = MemoryMonitor()
        monitor.start()

        start = time.perf_counter()

        for epoch in range(1, EPOCHS + 1):
            model.train()
            running_loss = 0.0
            seen = 0

            for images, labels in train_loader:
                optimizer.zero_grad(set_to_none=True)

                outputs = model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                count = labels.size(0)
                seen += count
                samples_processed += count
                running_loss += loss.item() * count

            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Loss: {running_loss / seen:.4f}",
                flush=True
            )

        training_seconds = (
            time.perf_counter() - start
        )

        peak_mb = monitor.stop()

        throughput = (
            samples_processed / training_seconds
        )

        accuracy = evaluate(model, test_loader)

        row = {
            "batch_size": batch_size,
            "epochs": EPOCHS,
            "training_seconds": round(
                training_seconds, 4
            ),
            "throughput_samples_per_sec": round(
                throughput, 2
            ),
            "peak_process_rss_mb": round(
                peak_mb, 2
            ),
            "test_accuracy": round(
                accuracy, 6
            )
        }

        results.append(row)
        save_results(results)

        print(
            f"Throughput: {throughput:.2f} samples/s",
            flush=True
        )
        print(
            f"Peak memory: {peak_mb:.2f} MB",
            flush=True
        )
        print(
            f"Test accuracy: {accuracy:.4f}",
            flush=True
        )
        print("Result saved!", flush=True)

    print("\n=== FINAL BATCH SIZE STUDY ===")

    for row in results:
        print(row)

    print("\nBatch size study complete!")


if __name__ == "__main__":
    main()
