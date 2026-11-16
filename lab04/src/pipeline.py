
from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "adult_raw.csv"
RESULTS = ROOT / "lab04" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

NUMERIC = [
    "age", "fnlwgt", "education-num",
    "capital-gain", "capital-loss", "hours-per-week"
]

CATEGORICAL = [
    "workclass", "education", "marital-status",
    "occupation", "relationship", "race",
    "sex", "native-country"
]

TARGET = "class"


def add_features(x):
    x = x.copy()
    x["capital_net"] = (
        x["capital-gain"] - x["capital-loss"]
    )
    x["hours_per_age"] = (
        x["hours-per-week"] / (x["age"] - 16)
    )
    return x


def clean_missing_markers(x):
    x = x.copy()

    for col in CATEGORICAL:
        x[col] = x[col].replace(
            ["?", "", "nan", "None"], np.nan
        )

    return x


def make_preprocessor(x_train, use_features):
    numeric = NUMERIC.copy()

    if use_features:
        numeric += ["capital_net", "hours_per_age"]

    # Percentiles are learned from TRAIN only.
    lower = x_train[numeric].quantile(0.01).to_numpy()
    upper = x_train[numeric].quantile(0.99).to_numpy()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", FunctionTransformer(
            np.clip,
            kw_args={
                "a_min": lower,
                "a_max": upper,
            }
        )),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        )),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, CATEGORICAL),
    ])

    return preprocessor


def main():
    df = pd.read_csv(RAW, keep_default_na=False)

    # Preserve numerical values and normalize
    # recognized missing markers.
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = clean_missing_markers(df)

    x = df.drop(columns=[TARGET])
    y = (df[TARGET] == ">50K").astype(int)

    # IMPORTANT: split BEFORE any fitted preprocessing.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=SEED,
        stratify=y,
    )

    print("Train before duplicate removal:", len(x_train))
    print("Test rows:", len(x_test))

    # Remove exact duplicates from TRAIN only.
    train_df = x_train.copy()
    train_df[TARGET] = y_train.to_numpy()

    before = len(train_df)
    train_df = train_df.drop_duplicates()
    removed = before - len(train_df)

    y_train = train_df[TARGET].copy()
    x_train = train_df.drop(columns=[TARGET])

    print("Train duplicates removed:", removed)
    print("Train after duplicate removal:", len(x_train))

    results = []

    for use_features in [False, True]:
        name = (
            "with_engineered_features"
            if use_features
            else "baseline"
        )

        print(f"\n=== TRAINING: {name} ===", flush=True)

        train_data = x_train.copy()
        test_data = x_test.copy()

        if use_features:
            train_data = add_features(train_data)
            test_data = add_features(test_data)

        preprocessor = make_preprocessor(
            train_data, use_features
        )

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=SEED,
            )),
        ])

        # Fitting uses TRAIN data only.
        model.fit(train_data, y_train)

        # TEST data is transformed using fitted
        # training statistics.
        predictions = model.predict(test_data)

        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1 score: {f1:.4f}")

        results.append({
            "experiment": name,
            "accuracy": accuracy,
            "f1_score": f1,
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "train_duplicates_removed": removed,
        })

        if use_features:
            joblib.dump(
                model.named_steps["preprocessor"],
                RESULTS / "preprocessor.joblib",
            )

            joblib.dump(
                model,
                RESULTS / "logistic_model.joblib",
            )

    pd.DataFrame(results).to_csv(
        RESULTS / "baseline_comparison.csv",
        index=False,
    )

    print("\n=== FINAL COMPARISON ===")
    print(pd.DataFrame(results).to_string(index=False))
    print("\nPipeline complete!")


if __name__ == "__main__":
    main()
