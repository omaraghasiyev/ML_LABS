
from pathlib import Path
import pandas as pd

results_dir = Path(__file__).resolve().parent.parent / "results"
df = pd.read_csv(results_dir / "system_measurements.csv")
peak_df = pd.read_csv(results_dir / "peak_memory.csv")
df = df.merge(peak_df[["model", "peak_memory_mb"]], on="model")

# Budgets from the lab manual
budgets = {
    "Cloud": {
        "memory_min": 1024,
        "memory_max": 1024,
        "latency_max": 100,
        "size_max": 500 * 1024
    },
    "Edge": {
        "memory_min": 256,
        "memory_max": 1024,
        "latency_max": 50,
        "size_max": 50 * 1024
    },
    "Mobile": {
        "memory_min": 64,
        "memory_max": 256,
        "latency_max": 20,
        "size_max": 10 * 1024
    },
    "TinyML": {
        "memory_min": 0,
        "memory_max": 256 / 1024,
        "latency_max": 10,
        "size_max": 100
    }
}

results = []

for _, model in df.iterrows():
    for platform, budget in budgets.items():

        memory = model["peak_memory_mb"]
        latency = model["inference_median_ms"]
        size = model["model_size_kb"]

        memory_ok = memory <= budget["memory_max"]
        latency_ok = latency <= budget["latency_max"]
        size_ok = size <= budget["size_max"]

        fits = memory_ok and latency_ok and size_ok

        results.append({
            "model": model["model"],
            "platform": platform,
            "memory_ok": memory_ok,
            "latency_ok": latency_ok,
            "model_size_ok": size_ok,
            "fits": fits
        })

output = pd.DataFrame(results)

output.to_csv(
    results_dir / "deployment_fit.csv",
    index=False
)

print("\n--- DEPLOYMENT FIT ---")
print(output.to_string(index=False))
print("\nResults saved to deployment_fit.csv")

