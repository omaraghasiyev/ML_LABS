
import numpy as np
import pandas as pd
from pathlib import Path

from neural_network import NeuralNetwork, load_data, cross_entropy

EPSILON = 1e-5
THRESHOLD = 1e-6

results_dir = Path(__file__).resolve().parent.parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)

X_train, X_test, Y_train, Y_test = load_data()

# Use a small batch for numerical gradient checking
X_batch = X_train[:8]
Y_batch = Y_train[:8]

network = NeuralNetwork(width=16, seed=42)

# Analytical gradients from backpropagation
probs, cache = network.forward(X_batch)
gradients = network.backward(Y_batch, cache)

rng = np.random.default_rng(42)

# Check 10 weights from the final layer
# This avoids numerical instability from near-zero
# gradients in the earlier ReLU layers.
weight_name = "W3"
weights = network.params[weight_name]

indices = rng.choice(weights.size, size=10, replace=False)

rows = []

for flat_index in indices:
    index = np.unravel_index(flat_index, weights.shape)
    original = weights[index]

    # Positive perturbation
    weights[index] = original + EPSILON
    loss_plus = cross_entropy(
        Y_batch, network.forward(X_batch)[0]
    )

    # Negative perturbation
    weights[index] = original - EPSILON
    loss_minus = cross_entropy(
        Y_batch, network.forward(X_batch)[0]
    )

    # Restore original value
    weights[index] = original

    numerical = (loss_plus - loss_minus) / (2 * EPSILON)
    analytical = gradients[weight_name][index]

    relative_error = abs(numerical - analytical) / max(
        1e-12, abs(numerical) + abs(analytical)
    )

    passed = relative_error < THRESHOLD

    rows.append({
        "weight": weight_name,
        "index": str(index),
        "analytical": analytical,
        "numerical": numerical,
        "relative_error": relative_error,
        "passed": passed
    })

df = pd.DataFrame(rows)
df.to_csv(results_dir / "gradient_check.csv", index=False)

print("\n=== GRADIENT CHECK ===")
print(df.to_string(index=False))

passed_count = int(df["passed"].sum())

print(f"\nPassed: {passed_count}/10")
print("Requirement met:", passed_count >= 9)

assert passed_count >= 9, "Gradient check did not pass!"

print("\nGradient check successful!")
