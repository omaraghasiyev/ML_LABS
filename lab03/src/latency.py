
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models import get_models

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(min(4, torch.get_num_threads()))

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

models = get_models()
rows = []

for name, model in models.items():

    # Load the actual trained model
    weights_path = RESULTS / f"{name.lower()}_model.pth"
    model.load_state_dict(
        torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    for batch_size, repetitions in [(1, 100), (128, 20)]:

        x = torch.randn(batch_size, 1, 28, 28)

        with torch.inference_mode():

            # Warm-up
            model(x)

            timings = []

            for _ in range(repetitions):
                start = time.perf_counter()
                model(x)
                elapsed = time.perf_counter() - start
                timings.append(elapsed * 1000)

        median_ms = float(np.median(timings))

        rows.append({
            "model": name,
            "batch_size": batch_size,
            "repetitions": repetitions,
            "median_latency_ms": median_ms
        })

        print(
            f"{name} | Batch {batch_size} | "
            f"Median: {median_ms:.4f} ms",
            flush=True
        )

df = pd.DataFrame(rows)

df.to_csv(
    RESULTS / "latency_results.csv",
    index=False
)

print("\n=== LATENCY RESULTS ===")
print(df.to_string(index=False))
print("\nSaved latency_results.csv")
