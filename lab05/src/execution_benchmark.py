
import csv
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
torch.set_num_threads(1)

DEVICE = "cpu"


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


model = SmallModel().to(DEVICE).eval()

sample = torch.randn(128, 2, device=DEVICE)

# Trace model with a representative input.
traced_model = torch.jit.trace(model, sample)
traced_model.eval()

print("=== TRACED COMPUTATION GRAPH ===")
print(traced_model.inlined_graph)

print("\n=== TENSOR INFORMATION ===")
print("Shape:", tuple(sample.shape))
print("Dtype:", sample.dtype)
print("Contiguous:", sample.is_contiguous())


def median_latency(operation, runs=100, warmup=20):
    with torch.inference_mode():
        for _ in range(warmup):
            operation()

        times = []

        for _ in range(runs):
            start = time.perf_counter()
            operation()
            times.append(
                (time.perf_counter() - start) * 1000
            )

    return statistics.median(times)


# Eager vs traced inference
eager_ms = median_latency(
    lambda: model(sample)
)

traced_ms = median_latency(
    lambda: traced_model(sample)
)

print("\n=== EXECUTION MODE COMPARISON ===")
print(f"Eager median:  {eager_ms:.6f} ms")
print(f"Traced median: {traced_ms:.6f} ms")

if traced_ms > 0:
    print(f"Eager / Traced: {eager_ms / traced_ms:.3f}x")


# Tensor contiguity experiment
base = torch.randn(512, 512, device=DEVICE)
noncontiguous = base.T
contiguous_copy = noncontiguous.contiguous()

assert not noncontiguous.is_contiguous()
assert contiguous_copy.is_contiguous()

print("\n=== CONTIGUITY INFORMATION ===")
print("Non-contiguous shape:", tuple(noncontiguous.shape))
print("Non-contiguous strides:", noncontiguous.stride())
print("Is contiguous:", noncontiguous.is_contiguous())

print("Contiguous copy shape:", tuple(contiguous_copy.shape))
print("Contiguous copy strides:", contiguous_copy.stride())
print("Is contiguous:", contiguous_copy.is_contiguous())

# Elementwise operation on same logical values
noncontig_ms = median_latency(
    lambda: torch.relu(noncontiguous)
)

contig_ms = median_latency(
    lambda: torch.relu(contiguous_copy)
)

print("\n=== TENSOR CONTIGUITY SPEED ===")
print(f"Non-contiguous: {noncontig_ms:.6f} ms")
print(f"Contiguous:     {contig_ms:.6f} ms")

rows = [
    {
        "experiment": "execution_mode",
        "configuration": "eager",
        "median_ms": eager_ms
    },
    {
        "experiment": "execution_mode",
        "configuration": "traced",
        "median_ms": traced_ms
    },
    {
        "experiment": "contiguity",
        "configuration": "non_contiguous",
        "median_ms": noncontig_ms
    },
    {
        "experiment": "contiguity",
        "configuration": "contiguous",
        "median_ms": contig_ms
    }
]

with open(
    RESULTS / "execution_benchmark.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "experiment",
            "configuration",
            "median_ms"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved execution_benchmark.csv")
print("Execution benchmark complete!")
