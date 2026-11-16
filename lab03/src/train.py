
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data import get_loaders
from models import get_models

SEED = 42
EPOCHS = 5
LR = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# CPU configuration
torch.set_num_threads(min(4, torch.get_num_threads()))
device = torch.device("cpu")

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

train_loader, val_loader, test_loader = get_loaders(128)

criterion = nn.CrossEntropyLoss()


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


history = []
final_results = []

models = get_models()

for name, model in models.items():
    print(f"\n{'=' * 45}", flush=True)
    print(f"TRAINING: {name}", flush=True)
    print("=" * 45, flush=True)

    torch.manual_seed(SEED)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        train_loss = running_loss / seen
        val_loss, val_accuracy = evaluate(
            model, val_loader
        )

        history.append({
            "model": name,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })

        # Save progress after every epoch
        pd.DataFrame(history).to_csv(
            RESULTS / "training_history.csv",
            index=False
        )

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}",
            flush=True
        )

    test_loss, test_accuracy = evaluate(
        model, test_loader
    )

    training_seconds = time.perf_counter() - model_start

    print(
        f"\n{name} TEST ACCURACY: "
        f"{test_accuracy:.4f}",
        flush=True
    )

    final_results.append({
        "model": name,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "training_seconds": training_seconds
    })

    # Save results after each completed model
    pd.DataFrame(final_results).to_csv(
        RESULTS / "training_results.csv",
        index=False
    )

    torch.save(
        model.state_dict(),
        RESULTS / f"{name.lower()}_model.pth"
    )

print("\n=== FINAL TRAINING RESULTS ===")
print(pd.DataFrame(final_results).to_string(index=False))
print("\nTraining complete!")
