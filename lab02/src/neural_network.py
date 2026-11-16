
import random
import numpy as np

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# Reproducibility
random.seed(42)
np.random.seed(42)


def load_data():
    X, y = load_digits(return_X_y=True)

    # Pixel values: 0-16 -> 0-1
    X = X.astype(np.float64) / 16.0

    # One-hot encoding
    Y = np.eye(10)[y]

    return train_test_split(
        X, Y,
        test_size=0.30,
        stratify=y,
        random_state=42
    )


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(np.float64)


def softmax(x):
    # Numerical stability
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(
        exp_values, axis=1, keepdims=True
    )


def cross_entropy(y_true, y_pred):
    probabilities = np.clip(y_pred, 1e-12, 1.0)
    return -np.mean(
        np.sum(y_true * np.log(probabilities), axis=1)
    )


class NeuralNetwork:
    def __init__(self, width=16, seed=42):
        rng = np.random.default_rng(seed)

        self.params = {
            "W1": rng.normal(0, 0.01, (64, width)),
            "b1": np.zeros(width),
            "W2": rng.normal(0, 0.01, (width, width)),
            "b2": np.zeros(width),
            "W3": rng.normal(0, 0.01, (width, 10)),
            "b3": np.zeros(10)
        }

    def forward(self, X):
        p = self.params

        z1 = X @ p["W1"] + p["b1"]
        a1 = relu(z1)

        z2 = a1 @ p["W2"] + p["b2"]
        a2 = relu(z2)

        z3 = a2 @ p["W3"] + p["b3"]
        probs = softmax(z3)

        cache = {
            "X": X,
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
            "probs": probs
        }

        return probs, cache

    def backward(self, Y, cache):
        p = self.params
        n = Y.shape[0]

        # Output layer
        dz3 = (cache["probs"] - Y) / n
        dW3 = cache["a2"].T @ dz3
        db3 = np.sum(dz3, axis=0)

        # Hidden layer 2
        da2 = dz3 @ p["W3"].T
        dz2 = da2 * relu_derivative(cache["z2"])
        dW2 = cache["a1"].T @ dz2
        db2 = np.sum(dz2, axis=0)

        # Hidden layer 1
        da1 = dz2 @ p["W2"].T
        dz1 = da1 * relu_derivative(cache["z1"])
        dW1 = cache["X"].T @ dz1
        db1 = np.sum(dz1, axis=0)

        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W3": dW3,
            "b3": db3
        }


if __name__ == "__main__":
    X_train, X_test, Y_train, Y_test = load_data()

    print("=== DATASET ===")
    print("Training:", X_train.shape)
    print("Testing:", X_test.shape)
    print("One-hot labels:", Y_train.shape)

    network = NeuralNetwork(width=16)

    probabilities, cache = network.forward(
        X_train[:32]
    )

    print("\n=== FORWARD PASS ===")
    print("Output shape:", probabilities.shape)

    row_sums = np.sum(probabilities, axis=1)

    print(
        "All rows sum to 1:",
        np.allclose(row_sums, 1.0, atol=1e-6)
    )

    loss = cross_entropy(
        Y_train[:32], probabilities
    )

    print("\n=== CROSS-ENTROPY ===")
    print("Initial loss:", round(loss, 6))
    print("Expected loss:", round(np.log(10), 6))

    gradients = network.backward(
        Y_train[:32], cache
    )

    print("\n=== BACKPROPAGATION ===")
    for name, gradient in gradients.items():
        print(name, gradient.shape)

    print("\nInitial network checks complete!")
