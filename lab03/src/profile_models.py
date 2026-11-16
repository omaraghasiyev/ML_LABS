
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torchinfo import summary
from thop import profile

from models import get_models

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# One image, as required for FLOPs comparison
sample = torch.randn(1, 1, 28, 28)

models = get_models()
rows = []

for name, model in models.items():
    model.eval()

    print(f"\n{'=' * 45}")
    print(f"MODEL: {name}")
    print("=" * 45)

    # Parameter counts from torchinfo
    info = summary(
        model,
        input_size=(1, 1, 28, 28),
        verbose=0,
        device="cpu"
    )

    parameters = info.total_params

    # THOP returns MACs, not FLOPs
    try:
        macs, thop_params = profile(
            model,
            inputs=(sample,),
            verbose=False
        )
        estimated_flops = 2 * macs

    except Exception as error:
        print("THOP profiling issue:", error)
        macs = float("nan")
        estimated_flops = float("nan")

    print("Parameters:", parameters)
    print("THOP MACs:", macs)
    print("Estimated FLOPs (2 x MACs):", estimated_flops)

    rows.append({
        "model": name,
        "parameters": parameters,
        "thop_macs": macs,
        "estimated_flops": estimated_flops
    })

with open(
    RESULTS / "profile_results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nProfiling saved to profile_results.csv")
