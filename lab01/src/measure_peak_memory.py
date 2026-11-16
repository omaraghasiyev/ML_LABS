
import random
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

results_dir = Path(__file__).resolve().parent.parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

models = {
    "Logistic Regression": lambda: LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

process = psutil.Process()


def measure_peak(function):
    peak = [process.memory_info().rss]
    running = threading.Event()
    running.set()

    def monitor():
        while running.is_set():
            rss = process.memory_info().rss
            peak[0] = max(peak[0], rss)
            time.sleep(0.001)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()

    try:
        function()
    finally:
        running.clear()
        thread.join()
        peak[0] = max(peak[0], process.memory_info().rss)

    return peak[0] / (1024 * 1024)


rows = []

for name, create_model in models.items():
    print(f"Measuring peak memory: {name}", flush=True)

    # Warm-up
    warmup = create_model()
    warmup.fit(X_train, y_train)
    warmup.predict(X_test[:1])

    training_peaks = []
    inference_peaks = []

    for _ in range(5):
        model = create_model()

        training_peaks.append(
            measure_peak(lambda: model.fit(X_train, y_train))
        )

        inference_peaks.append(
            measure_peak(lambda: model.predict(X_test[:1]))
        )

    rows.append({
        "model": name,
        "training_peak_mb": round(max(training_peaks), 4),
        "inference_peak_mb": round(max(inference_peaks), 4),
        "peak_memory_mb": round(
            max(training_peaks + inference_peaks), 4
        )
    })

df = pd.DataFrame(rows)
df.to_csv(results_dir / "peak_memory.csv", index=False)

print("\n--- PEAK MEMORY ---")
print(df.to_string(index=False))
print("\nSaved to peak_memory.csv")
