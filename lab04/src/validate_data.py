
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "adult_raw.csv"
RESULTS = ROOT / "lab04" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW, keep_default_na=False)

numeric_cols = [
    "age", "fnlwgt", "education-num",
    "capital-gain", "capital-loss", "hours-per-week"
]

categorical_cols = [
    "workclass", "education", "marital-status",
    "occupation", "relationship", "race",
    "sex", "native-country", "class"
]

expected_cols = numeric_cols + categorical_cols

ranges = {
    "age": (17, 90),
    "hours-per-week": (1, 99),
    "capital-gain": (0, 99999),
    "capital-loss": (0, 4356)
}

report = {
    "rows": int(len(df)),
    "columns": int(len(df.columns)),
    "missing_columns": sorted(
        set(expected_cols) - set(df.columns)
    ),
    "unexpected_columns": sorted(
        set(df.columns) - set(expected_cols)
    ),
    "type_violations": {},
    "range_violations": {},
    "missing_values": {},
    "duplicate_rows": int(df.duplicated().sum()),
    "label_counts": {},
    "invalid_labels": 0
}

# Numeric schema validation
for col in numeric_cols:
    if col not in df:
        continue

    converted = pd.to_numeric(df[col], errors="coerce")
    missing = df[col].astype(str).str.strip().isin(
        ["", "?", "nan", "None"]
    )

    invalid = (
        converted.isna() & ~missing
    ) | (
        converted.notna() &
        (converted % 1 != 0)
    )

    report["type_violations"][col] = int(invalid.sum())

# Categorical schema validation:
# values should be strings or recognized missing markers.
for col in categorical_cols:
    if col not in df:
        continue
    report["type_violations"][col] = int(
        df[col].map(
            lambda x: not isinstance(x, str)
        ).sum()
    )

# Range validation
for col, (low, high) in ranges.items():
    if col not in df:
        continue

    values = pd.to_numeric(df[col], errors="coerce")
    report["range_violations"][col] = int(
        ((values < low) | (values > high)).sum()
    )

# Treat '?' as missing, even when OpenML already
# converted it to NaN in an earlier stage.
for col in df.columns:
    values = df[col].astype(str).str.strip()
    report["missing_values"][col] = int(
        values.isin(["", "?", "nan", "None"]).sum()
    )

# Validate label values
if "class" in df:
    labels = df["class"].astype(str).str.strip()
    allowed = {"<=50K", ">50K"}
    report["invalid_labels"] = int(
        (~labels.isin(allowed)).sum()
    )
    report["label_counts"] = {
        str(k): int(v)
        for k, v in labels.value_counts().items()
    }

# Save machine-readable report
with open(
    RESULTS / "validation_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=2)

# Save readable report
with open(
    RESULTS / "validation_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("LAB 4 - DATA VALIDATION REPORT\n")
    f.write("=" * 40 + "\n")
    f.write(json.dumps(report, indent=2))

print("\n=== DATA VALIDATION REPORT ===")
print(json.dumps(report, indent=2))
print("\nReports saved successfully!")

if report["missing_columns"] or report["unexpected_columns"]:
    raise ValueError("Dataset schema mismatch!")
