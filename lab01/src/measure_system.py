
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import torch

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Fixed seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

results_dir = Path(__file__).resolve().parent.parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

process = psutil.Process()
results = []

for name, model in models.items():
    print(f"\nMeasuring {name}...")

    # One warm-up, followed by five training runs
    model.fit(X_train, y_train)
    training_times = []
    peak_rss = process.memory_info().rss

    for _ in range(5):
        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        training_times.append(elapsed)
        peak_rss = max(peak_rss, process.memory_info().rss)

    training_median_ms = np.median(training_times) * 1000

    # Warm up inference
    sample = X_test[:1]
    model.predict(sample)

    inference_times = []

    for _ in range(100):
        start = time.perf_counter()
        model.predict(sample)
        elapsed = time.perf_counter() - start

        inference_times.append(elapsed)
        peak_rss = max(peak_rss, process.memory_info().rss)

    inference_median_ms = np.median(inference_times) * 1000

    # Save each model separately
    filename = (
        "logistic_regression.joblib"
        if name == "Logistic Regression"
        else "random_forest.joblib"
    )
    model_path = results_dir / filename
    joblib.dump(model, model_path)

    size_bytes = model_path.stat().st_size

    results.append({
        "model": name,
        "training_median_ms": round(float(training_median_ms), 4),
        "inference_median_ms": round(float(inference_median_ms), 4),
        "model_size_bytes": size_bytes,
        "model_size_kb": round(size_bytes / 1024, 4),
        "observed_peak_rss_mb": round(
            peak_rss / (1024 * 1024), 4
        )
    })

df = pd.DataFrame(results)
df.to_csv(results_dir / "system_measurements.csv", index=False)

print("\n--- SYSTEM MEASUREMENTS ---")
print(df.to_string(index=False))
print("\nResults saved to system_measurements.csv")