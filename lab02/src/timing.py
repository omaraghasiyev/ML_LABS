
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from neural_network import NeuralNetwork, load_data

random.seed(42)
np.random.seed(42)

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

X_train, X_test, Y_train, Y_test = load_data()

BATCH_SIZE = 32
REPETITIONS = 100

rows = []

for width in [16, 64]:

    model = NeuralNetwork(width=width, seed=42)

    X_batch = X_train[:BATCH_SIZE]
    Y_batch = Y_train[:BATCH_SIZE]

    # Warm-up
    _, cache = model.forward(X_batch)
    model.backward(Y_batch, cache)

    forward_times = []
    backward_times = []

    for _ in range(REPETITIONS):

        start = time.perf_counter()
        probabilities, cache = model.forward(X_batch)
        forward_times.append(
            (time.perf_counter() - start) * 1000
        )

        start = time.perf_counter()
        gradients = model.backward(Y_batch, cache)
        backward_times.append(
            (time.perf_counter() - start) * 1000
        )

    forward_median = float(np.median(forward_times))
    backward_median = float(np.median(backward_times))

    rows.append({
        "width": width,
        "forward_median_ms": round(forward_median, 6),
        "backward_median_ms": round(backward_median, 6),
        "backward_forward_ratio": round(
            backward_median / max(forward_median, 1e-12),
            4
        )
    })

df = pd.DataFrame(rows)
df.to_csv(RESULTS / "timing_results.csv", index=False)

print("\n=== TIMING RESULTS ===")
print(df.to_string(index=False))
print("\nSaved timing_results.csv")
