
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

print("Downloading/loading UCI Adult dataset...")

adult = fetch_openml(
    name="adult",
    version=2,
    as_frame=True
)

df = adult.frame.copy()

print("\n=== DATASET INFORMATION ===")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n=== COLUMN NAMES ===")
print(df.columns.tolist())

print("\n=== DATA TYPES ===")
print(df.dtypes.to_string())

print("\n=== FIRST FIVE ROWS ===")
print(df.head().to_string())

# Save an unchanged local copy for reproducibility.
raw_path = DATA / "adult_raw.csv"
df.to_csv(raw_path, index=False)

print("\nRaw dataset saved to:", raw_path)
print("Initial inspection complete!")
