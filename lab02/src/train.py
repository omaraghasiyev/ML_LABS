
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neural_network import (
    NeuralNetwork,
    load_data,
    cross_entropy
)

random.seed(42)
np.random.seed(42)

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

X_train, X_test, Y_train, Y_test = load_data()

WIDTHS = [16, 64]
LEARNING_RATES = [0.001, 0.01, 0.1]
EPOCHS = 50
BATCH_SIZE = 32

all_results = []
all_losses = []

plt.figure(figsize=(11, 7))

for width in WIDTHS:
    for lr in LEARNING_RATES:

        print(
            f"\nTraining: width={width}, lr={lr}",
            flush=True
        )

        model = NeuralNetwork(width=width, seed=42)
        rng = np.random.default_rng(42)

        losses = []

        for epoch in range(EPOCHS):

            # Shuffle training data
            indices = rng.permutation(len(X_train))

            for start in range(0, len(indices), BATCH_SIZE):
                batch_idx = indices[start:start + BATCH_SIZE]

                X_batch = X_train[batch_idx]
                Y_batch = Y_train[batch_idx]

                # Forward propagation
                predictions, cache = model.forward(X_batch)

                # Backpropagation
                gradients = model.backward(Y_batch, cache)

                # Gradient descent
                for key in model.params:
                    model.params[key] -= lr * gradients[key]

            # Log loss after every epoch
            train_probs, _ = model.forward(X_train)
            loss = cross_entropy(Y_train, train_probs)
            losses.append(loss)

            print(
                f"Epoch {epoch + 1:02d}/{EPOCHS} "
                f"| Loss: {loss:.6f}",
                flush=True
            )

            all_losses.append({
                "width": width,
                "learning_rate": lr,
                "epoch": epoch + 1,
                "loss": float(loss)
            })

        # Final test accuracy
        test_probs, _ = model.forward(X_test)

        accuracy = np.mean(
            np.argmax(test_probs, axis=1)
            == np.argmax(Y_test, axis=1)
        )

        print(f"Final test accuracy: {accuracy:.4f}")

        all_results.append({
            "width": width,
            "learning_rate": lr,
            "final_loss": float(losses[-1]),
            "test_accuracy": float(accuracy)
        })

        plt.plot(
            range(1, EPOCHS + 1),
            losses,
            label=f"W={width}, LR={lr}"
        )

# Save loss curves
plt.title("Lab 2 - Neural Network Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS / "loss_curves.png",
    dpi=200
)
plt.close()

# Save experiment results
df = pd.DataFrame(all_results)
df.to_csv(
    RESULTS / "training_results.csv",
    index=False
)

pd.DataFrame(all_losses).to_csv(
    RESULTS / "epoch_losses.csv",
    index=False
)

print("\n=== FINAL RESULTS ===")
print(df.to_string(index=False))
print("\nSaved loss_curves.png")
print("Saved training_results.csv")
print("Saved epoch_losses.csv")
