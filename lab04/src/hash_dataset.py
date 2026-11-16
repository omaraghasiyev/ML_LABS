
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.model_selection import train_test_split

from pipeline import (
    NUMERIC,
    TARGET,
    add_features,
    clean_missing_markers,
)

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab04"
RESULTS = LAB / "results"

with open(LAB / "config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

df = pd.read_csv(
    ROOT / "data" / "adult_raw.csv",
    keep_default_na=False
)

assert len(df) == config["dataset"]["expected_rows"]
assert len(df.columns) == config["dataset"]["expected_columns"]

for col in NUMERIC:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = clean_missing_markers(df)

x = df.drop(columns=[TARGET])
y = (df[TARGET] == ">50K").astype(int)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=config["experiment"]["test_size"],
    random_state=config["experiment"]["random_seed"],
    stratify=y,
)

# Match the training-only duplicate removal
train_df = x_train.copy()
train_df[TARGET] = y_train.to_numpy()
train_df = train_df.drop_duplicates()

y_train = train_df[TARGET].to_numpy(dtype=np.int64)
x_train = train_df.drop(columns=[TARGET])
y_test = y_test.to_numpy(dtype=np.int64)

# Match the engineered-feature experiment
x_train = add_features(x_train)
x_test = add_features(x_test)

model = joblib.load(
    RESULTS / "logistic_model.joblib"
)

preprocessor = model.named_steps["preprocessor"]

processed_train = sparse.csr_matrix(
    preprocessor.transform(x_train)
)
processed_test = sparse.csr_matrix(
    preprocessor.transform(x_test)
)

processed_train.sort_indices()
processed_test.sort_indices()

sparse.save_npz(
    RESULTS / "processed_train.npz",
    processed_train
)
sparse.save_npz(
    RESULTS / "processed_test.npz",
    processed_test
)

np.save(RESULTS / "train_labels.npy", y_train)
np.save(RESULTS / "test_labels.npy", y_test)


def update_hash(hasher, name, matrix, labels):
    """Hash transformed data and labels deterministically."""
    hasher.update(name.encode("utf-8"))

    matrix = matrix.tocsr(copy=True)
    matrix.sort_indices()

    for array, dtype in [
        (np.asarray(matrix.shape), "<i8"),
        (matrix.indptr, "<i8"),
        (matrix.indices, "<i8"),
        (matrix.data, "<f8"),
        (labels, "<i8"),
    ]:
        canonical = np.ascontiguousarray(
            array, dtype=dtype
        )
        hasher.update(canonical.tobytes())


hasher = hashlib.sha256()

update_hash(
    hasher, "train", processed_train, y_train
)
update_hash(
    hasher, "test", processed_test, y_test
)

digest = hasher.hexdigest()

report = {
    "algorithm": "SHA256",
    "scope": "processed train/test features and labels",
    "hash": digest,
    "train_rows": int(processed_train.shape[0]),
    "test_rows": int(processed_test.shape[0]),
    "feature_columns": int(processed_train.shape[1]),
    "seed": config["experiment"]["random_seed"],
}

with open(
    RESULTS / "dataset_hash.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(report, f, indent=2)

print("\n=== PROCESSED DATASET HASH ===")
print(json.dumps(report, indent=2))
print("\nProcessed data and hash saved!")
