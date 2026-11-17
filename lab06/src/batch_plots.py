
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"

df = pd.read_csv(RESULTS / "batch_size_study.csv")
df = df.sort_values("batch_size")

batch_sizes = df["batch_size"].astype(str).tolist()


def make_plot(column, title, ylabel, filename):
    plt.figure(figsize=(8, 5))

    plt.plot(
        batch_sizes,
        df[column],
        marker="o",
        linewidth=2
    )

    for x, y in zip(batch_sizes, df[column]):
        plt.annotate(
            f"{y:.2f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center"
        )

    plt.title(title)
    plt.xlabel("Batch Size")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / filename,
        dpi=200
    )
    plt.close()

    print(f"Saved {filename}")


# Accuracy in percentage
df["accuracy_percent"] = df["test_accuracy"] * 100

make_plot(
    "accuracy_percent",
    "Batch Size vs Test Accuracy",
    "Test Accuracy (%)",
    "batch_accuracy.png"
)

make_plot(
    "throughput_samples_per_sec",
    "Batch Size vs Training Throughput",
    "Samples per Second",
    "batch_throughput.png"
)

make_plot(
    "peak_process_rss_mb",
    "Batch Size vs Observed Peak Process Memory",
    "Peak Process RSS (MB)",
    "batch_memory.png"
)

print("\nAll batch study plots completed!")
