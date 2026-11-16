
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"

training = pd.read_csv(RESULTS / "training_results.csv")
profile = pd.read_csv(RESULTS / "profile_results.csv")
latency = pd.read_csv(RESULTS / "latency_results.csv")

# Combine experiment results
df = training.merge(
    profile[["model", "parameters"]],
    on="model"
)

# Convert accuracy to percentage
df["accuracy_percent"] = df["test_accuracy"] * 100

# Plot 1: Accuracy vs Parameters
plt.figure(figsize=(8, 5))

for _, row in df.iterrows():
    plt.scatter(
        row["parameters"],
        row["accuracy_percent"],
        s=130,
        label=row["model"]
    )
    plt.annotate(
        row["model"],
        (row["parameters"], row["accuracy_percent"]),
        xytext=(7, 7),
        textcoords="offset points"
    )

plt.title("Accuracy vs Parameter Count")
plt.xlabel("Number of Parameters")
plt.ylabel("Test Accuracy (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    RESULTS / "accuracy_vs_parameters.png",
    dpi=200
)
plt.close()

# Plot 2: Accuracy vs Latency (batch=1)
latency_one = latency[
    latency["batch_size"] == 1
][["model", "median_latency_ms"]]

df_latency = df.merge(latency_one, on="model")

plt.figure(figsize=(8, 5))

for _, row in df_latency.iterrows():
    plt.scatter(
        row["median_latency_ms"],
        row["accuracy_percent"],
        s=130,
        label=row["model"]
    )
    plt.annotate(
        row["model"],
        (
            row["median_latency_ms"],
            row["accuracy_percent"]
        ),
        xytext=(7, 7),
        textcoords="offset points"
    )

plt.title("Accuracy vs Single-Sample Latency")
plt.xlabel("Median Inference Latency (ms)")
plt.ylabel("Test Accuracy (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    RESULTS / "accuracy_vs_latency.png",
    dpi=200
)
plt.close()

print("Saved accuracy_vs_parameters.png")
print("Saved accuracy_vs_latency.png")
print("\nTrade-off plots complete!")
