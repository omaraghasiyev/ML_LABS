
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

from value import Value

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(1)

RUNS = 5
EPOCHS = 20
LR = 0.1

# Same dataset for both frameworks
X, y = make_moons(
    n_samples=100,
    noise=0.15,
    random_state=42
)

X = StandardScaler().fit_transform(X)
X = X.astype(np.float64)
y = y.astype(np.float64)

x_torch = torch.tensor(X, dtype=torch.float64)
y_torch = torch.tensor(y, dtype=torch.float64)


def initial_weights(seed):
    rng = np.random.default_rng(seed)

    return [
        rng.normal(0, 0.4, (2, 8)),
        np.zeros(8),
        rng.normal(0, 0.4, (8, 1)),
        np.zeros(1),
    ]


def train_custom(weights):
    w1, b1, w2, b2 = [
        np.array(a, copy=True) for a in weights
    ]

    W1 = [[Value(v) for v in row] for row in w1]
    B1 = [Value(v) for v in b1]
    W2 = [Value(v) for v in w2[:, 0]]
    B2 = Value(b2[0])

    params = (
        [v for row in W1 for v in row]
        + B1 + W2 + [B2]
    )

    start = time.perf_counter()

    for epoch in range(EPOCHS):
        losses = []

        for inputs, label in zip(X, y):
            hidden = [
                (
                    B1[j]
                    + sum(
                        Value(inputs[i]) * W1[i][j]
                        for i in range(2)
                    )
                ).relu()
                for j in range(8)
            ]

            logit = B2 + sum(
                hidden[j] * W2[j]
                for j in range(8)
            )

            probability = logit.sigmoid()

            # Stable BCE with epsilon for log domain
            eps = 1e-12
            loss = (
                -label * (probability + eps).log()
                - (1 - label)
                * (1 - probability + eps).log()
            )

            losses.append(loss)

        total_loss = sum(losses) * (1.0 / len(losses))

        total_loss.backward()

        for parameter in params:
            parameter.data -= LR * parameter.grad

    elapsed = time.perf_counter() - start

    # Accuracy using trained custom parameters
    predictions = []

    for inputs in X:
        hidden = [
            max(
                0.0,
                B1[j].data
                + sum(
                    inputs[i] * W1[i][j].data
                    for i in range(2)
                ),
            )
            for j in range(8)
        ]

        logit = B2.data + sum(
            hidden[j] * W2[j].data
            for j in range(8)
        )
        predictions.append(int(logit >= 0))

    accuracy = np.mean(np.array(predictions) == y)

    return elapsed, accuracy


def train_torch(weights):
    w1, b1, w2, b2 = weights

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 1),
    ).double()

    with torch.no_grad():
        model[0].weight.copy_(
            torch.tensor(w1.T.copy())
        )
        model[0].bias.copy_(torch.tensor(b1))
        model[2].weight.copy_(
            torch.tensor(w2.T.copy())
        )
        model[2].bias.copy_(torch.tensor(b2))

    optimizer = torch.optim.SGD(
        model.parameters(), lr=LR
    )

    start = time.perf_counter()

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        logits = model(x_torch).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(
            logits, y_torch
        )

        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - start

    with torch.no_grad():
        logits = model(x_torch).squeeze(1)
        predictions = (logits >= 0).numpy()
        accuracy = np.mean(predictions == y)

    return elapsed, accuracy


rows = []

for run in range(1, RUNS + 1):
    weights = initial_weights(42 + run)

    custom_time, custom_acc = train_custom(weights)
    torch_time, torch_acc = train_torch(weights)

    rows.append({
        "run": run,
        "custom_seconds": custom_time,
        "pytorch_seconds": torch_time,
        "custom_accuracy": custom_acc,
        "pytorch_accuracy": torch_acc
    })

    print(
        f"Run {run}/5 | "
        f"Custom: {custom_time:.3f}s "
        f"(acc={custom_acc:.3f}) | "
        f"PyTorch: {torch_time:.3f}s "
        f"(acc={torch_acc:.3f})",
        flush=True
    )

with open(
    RESULTS / "moons_training.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

custom_median = np.median(
    [row["custom_seconds"] for row in rows]
)
torch_median = np.median(
    [row["pytorch_seconds"] for row in rows]
)

print("\n=== MEDIAN OF 5 RUNS ===")
print(f"Custom engine: {custom_median:.4f} seconds")
print(f"PyTorch:       {torch_median:.4f} seconds")
print(f"Speed ratio:   {custom_median / torch_median:.2f}x")
print("\nSaved moons_training.csv")
