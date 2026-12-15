
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

ROOT = Path(__file__).resolve().parents[2]

PROJECT = ROOT / "project"
DATA = PROJECT / "data"
RESULTS = PROJECT / "results"
CHECKPOINTS = PROJECT / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

SEED = 42

LABELS = ["A", "D", "H"]

FEATURES = [
    "home_points_last5",
    "home_goals_scored_last5",
    "home_goals_conceded_last5",
    "home_season_ppg",
    "home_venue_ppg",

    "away_points_last5",
    "away_goals_scored_last5",
    "away_goals_conceded_last5",
    "away_season_ppg",
    "away_venue_ppg",

    "form_difference",
    "goal_difference"
]


def evaluate(model, X, y):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    # Align probability columns with label order

    indices = [
        list(model.classes_).index(label)
        for label in LABELS
    ]

    probabilities = probabilities[:, indices]

    return {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "macro_f1": float(
            f1_score(
                y,
                predictions,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),

        "log_loss": float(
            log_loss(
                y,
                probabilities,
                labels=LABELS
            )
        ),

        "confusion_matrix": confusion_matrix(
            y,
            predictions,
            labels=LABELS
        ).tolist()
    }


def plot_confusion_matrix(model, X, y, name):

    predictions = model.predict(X)

    matrix = confusion_matrix(
        y,
        predictions,
        labels=LABELS
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            "Away Win",
            "Draw",
            "Home Win"
        ]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    plt.title(
        f"{name} - Test Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS / f"{name}_confusion_matrix.png",
        dpi=160
    )

    plt.close(fig)


def main():

    print("=== EPL PROJECT: BASELINE TRAINING ===")

    df = pd.read_csv(
        DATA / "processed_matches.csv"
    )

    train = df[df["split"] == "train"]

    validation = df[
        df["split"] == "validation"
    ]

    test = df[df["split"] == "test"]

    X_train = train[FEATURES]
    y_train = train["target"]

    X_val = validation[FEATURES]
    y_val = validation["target"]

    X_test = test[FEATURES]
    y_test = test["target"]

    print("Training samples:", len(train))
    print("Validation samples:", len(validation))
    print("Test samples:", len(test))
    print("Number of features:", len(FEATURES))

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    models = {
        "majority_baseline": DummyClassifier(
            strategy="most_frequent",
            random_state=SEED
        ),

        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),

            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=SEED
            ))
        ])
    }

    with open(
        RESULTS / "data_summary.json",
        encoding="utf-8"
    ) as f:

        data_summary = json.load(f)

    metrics = {
        "project": "EPL Match Outcome Prediction",
        "seed": SEED,
        "features": FEATURES,
        "label_order": LABELS,

        "dataset_sha256": data_summary["sha256"],

        "split_counts": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test)
        },

        "models": {}
    }

    comparison = []

    for name, model in models.items():

        print(f"\n=== {name.upper()} ===")

        start = time.perf_counter()

        model.fit(X_train, y_train)

        training_ms = (
            time.perf_counter() - start
        ) * 1000

        val_metrics = evaluate(
            model,
            X_val,
            y_val
        )

        test_metrics = evaluate(
            model,
            X_test,
            y_test
        )

        model_path = (
            CHECKPOINTS / f"{name}.joblib"
        )

        joblib.dump(model, model_path)

        size_kb = (
            model_path.stat().st_size / 1024
        )

        metrics["models"][name] = {
            "validation": val_metrics,
            "test": test_metrics,
            "training_ms": training_ms,
            "model_size_kb": size_kb
        }

        comparison.append({
            "model": name,

            "validation_accuracy":
                val_metrics["accuracy"],

            "validation_macro_f1":
                val_metrics["macro_f1"],

            "test_accuracy":
                test_metrics["accuracy"],

            "test_macro_f1":
                test_metrics["macro_f1"],

            "test_log_loss":
                test_metrics["log_loss"],

            "model_size_kb": size_kb
        })

        print(
            f"Validation accuracy: "
            f"{val_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation macro F1: "
            f"{val_metrics['macro_f1']:.4f}"
        )

        print(
            f"Test accuracy: "
            f"{test_metrics['accuracy']:.4f}"
        )

        print(
            f"Test macro F1: "
            f"{test_metrics['macro_f1']:.4f}"
        )

        print(
            f"Test log loss: "
            f"{test_metrics['log_loss']:.4f}"
        )

        print(
            f"Training time: {training_ms:.4f} ms"
        )

        print(f"Model size: {size_kb:.4f} KB")

        print("\nClassification report:")

        print(
            classification_report(
                y_test,
                model.predict(X_test),
                labels=LABELS,
                target_names=[
                    "Away Win",
                    "Draw",
                    "Home Win"
                ],
                zero_division=0
            )
        )

        plot_confusion_matrix(
            model,
            X_test,
            y_test,
            name
        )

    with open(
        RESULTS / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(metrics, f, indent=4)

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        RESULTS / "baseline_comparison.csv",
        index=False
    )

    print("\n=== FINAL COMPARISON ===")

    print(
        comparison_df.to_string(index=False)
    )

    print("\nMetrics saved: results/metrics.json")
    print("Baseline models saved successfully!")
    print("Project baseline training complete!")


if __name__ == "__main__":
    main()
