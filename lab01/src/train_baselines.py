
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Reproducibility
random.seed(42)
np.random.seed(42)

# Results folder
results_dir = Path(__file__).resolve().parent.parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)

# Load dataset
X, y = load_breast_cancer(return_X_y=True)

# 70% training, 30% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

# Create models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []

# Train and evaluate
for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "model": name,
        "accuracy": round(accuracy, 4)
    })

    print(f"{name}: Accuracy = {accuracy:.4f}")

# Save accuracy results
df = pd.DataFrame(results)
df.to_csv(results_dir / "baseline_accuracy.csv", index=False)

print("\nResults saved to baseline_accuracy.csv")