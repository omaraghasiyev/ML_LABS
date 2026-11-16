
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "adult_raw.csv"
RESULTS = ROOT / "lab04" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW, keep_default_na=False)

TARGET = "class"
FEATURES = [col for col in df.columns if col != TARGET]

# Normalize missing markers for consistent matching
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype(str).str.strip()
    df[col] = df[col].replace(
        ["", "nan", "None"], "?"
    )

print("=== LABEL CONFLICT AUDIT ===")

# Count distinct labels for each identical feature row
label_counts = df.groupby(
    FEATURES, dropna=False, observed=True
)[TARGET].nunique()

conflicting_groups = label_counts[
    label_counts > 1
]

# Recover all rows belonging to conflicting groups
if len(conflicting_groups) > 0:
    conflict_keys = conflicting_groups.index.to_frame(
        index=False
    )

    conflicting_rows = df.merge(
        conflict_keys,
        on=FEATURES,
        how="inner"
    )
else:
    conflicting_rows = df.iloc[0:0].copy()

conflicting_rows.to_csv(
    RESULTS / "conflicting_labels.csv",
    index=False
)

print("Conflicting feature groups:", len(conflicting_groups))
print("Rows in conflicting groups:", len(conflicting_rows))

print("\n=== RANDOM 50-ROW QUALITY AUDIT ===")

sample = df.sample(
    n=50,
    random_state=SEED
).copy()

numeric_ranges = {
    "age": (17, 90),
    "hours-per-week": (1, 99),
    "capital-gain": (0, 99999),
    "capital-loss": (0, 4356)
}

# Flag impossible values in the sampled rows
sample["audit_flags"] = ""

for index, row in sample.iterrows():
    flags = []

    for col, (minimum, maximum) in numeric_ranges.items():
        value = pd.to_numeric(
            row[col], errors="coerce"
        )

        if pd.isna(value):
            flags.append(f"{col}: invalid numeric value")
        elif not minimum <= value <= maximum:
            flags.append(f"{col}: outside expected range")

    if row[TARGET] not in ["<=50K", ">50K"]:
        flags.append("Invalid income label")

    if pd.to_numeric(
        row["education-num"], errors="coerce"
    ) <= 0:
        flags.append("Invalid education-num")

    sample.at[index, "audit_flags"] = (
        "; ".join(flags) if flags else "PASS"
    )

sample.to_csv(
    RESULTS / "sample_50_audit.csv",
    index=True,
    index_label="original_row_index"
)

flagged_rows = int(
    (sample["audit_flags"] != "PASS").sum()
)

report = {
    "total_rows": int(len(df)),
    "conflicting_feature_groups": int(
        len(conflicting_groups)
    ),
    "rows_in_conflicting_groups": int(
        len(conflicting_rows)
    ),
    "random_sample_size": 50,
    "sample_flagged_rows": flagged_rows,
    "sample_passed_rows": 50 - flagged_rows,
    "seed": SEED,
    "audit_scope": (
        "Automated schema and plausibility audit. "
        "Manual comparison with the UCI data "
        "dictionary is still required."
    )
}

with open(
    RESULTS / "label_audit_report.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, indent=2)

print("Sample size:", 50)
print("Passed rows:", 50 - flagged_rows)
print("Flagged rows:", flagged_rows)

print("\n=== AUDIT SUMMARY ===")
print(json.dumps(report, indent=2))
print("\nAudit files saved!")
