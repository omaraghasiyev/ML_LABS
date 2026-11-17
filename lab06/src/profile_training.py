
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function
)

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab06"
RESULTS = LAB / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lab03" / "src"))

from data import get_loaders
from models import CNN

with open(LAB / "config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

seed = int(config["training"]["seed"])

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(
    min(4, torch.get_num_threads())
)

batch_size = int(config["dataset"]["batch_size"])
num_workers = int(config["dataset"]["num_workers"])
lr = float(config["training"]["learning_rate"])

train_loader, _, _ = get_loaders(batch_size)

train_loader = torch.utils.data.DataLoader(
    train_loader.dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
)

model = CNN().cpu().train()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=lr
)

timings = {
    "data_loading": 0.0,
    "forward": 0.0,
    "backward": 0.0,
    "optimizer": 0.0,
}

print("=== LAB 6 - SAFE CPU PROFILING ===", flush=True)
print("Batch size:", batch_size, flush=True)
print("Workers:", num_workers, flush=True)

# Profile only 10 batches to prevent MemoryError.
PROFILE_BATCHES = 10

def train_batch(images, labels, use_markers=False):
    optimizer.zero_grad(set_to_none=True)

    if use_markers:
        with record_function("phase_forward"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        with record_function("phase_backward"):
            loss.backward()

        with record_function("phase_optimizer"):
            optimizer.step()
    else:
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

# =====================================
# PART 1: TORCH PROFILER (10 BATCHES)
# =====================================

print("\nProfiling first 10 batches...", flush=True)

iterator = iter(train_loader)

# Warm up before profiling
for _ in range(3):
    images, labels = next(iterator)
    train_batch(images, labels)

with profile(
    activities=[ProfilerActivity.CPU],
    record_shapes=False,
    profile_memory=False,
    with_stack=False,
    with_flops=False,
) as prof:

    for _ in range(PROFILE_BATCHES):
        images, labels = next(iterator)

        with record_function("phase_data_loading"):
            train_batch(images, labels, use_markers=True)

operator_table = prof.key_averages().table(
    sort_by="self_cpu_time_total",
    row_limit=15
)

with open(
    RESULTS / "torch_profiler_operations.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(operator_table)

print("Operator profiling saved!", flush=True)

# =====================================
# PART 2: FULL EPOCH WALL-CLOCK TIMING
# =====================================

print("\nMeasuring full epoch phase times...", flush=True)

# Use a fresh model for the full-epoch measurement
torch.manual_seed(seed)

model = CNN().cpu().train()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=lr
)

start_epoch = time.perf_counter()
iterator = iter(train_loader)

for step in range(len(train_loader)):

    start = time.perf_counter()
    images, labels = next(iterator)
    timings["data_loading"] += (
        time.perf_counter() - start
    )

    optimizer.zero_grad(set_to_none=True)

    start = time.perf_counter()
    outputs = model(images)
    loss = criterion(outputs, labels)
    timings["forward"] += (
        time.perf_counter() - start
    )

    start = time.perf_counter()
    loss.backward()
    timings["backward"] += (
        time.perf_counter() - start
    )

    start = time.perf_counter()
    optimizer.step()
    timings["optimizer"] += (
        time.perf_counter() - start
    )

    if (step + 1) % 100 == 0:
        print(
            f"Measured {step + 1}/{len(train_loader)} batches",
            flush=True
        )

epoch_seconds = time.perf_counter() - start_epoch
measured_total = sum(timings.values())

rows = []

print("\n=== PHASE BREAKDOWN ===")

for phase, seconds in timings.items():

    percentage = (
        100.0 * seconds / measured_total
    )

    rows.append({
        "phase": phase,
        "seconds": round(seconds, 6),
        "share_percent": round(percentage, 3),
    })

    print(
        f"{phase:15s} | "
        f"{seconds:.3f} s | "
        f"{percentage:.2f}%"
    )

with open(
    RESULTS / "profiling_breakdown.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "batch_size": batch_size,
    "num_workers": num_workers,
    "total_batches": len(train_loader),
    "profiler_batches": PROFILE_BATCHES,
    "epoch_seconds": round(epoch_seconds, 6),
    "phase_breakdown": rows,
    "method": (
        "Torch profiler on 10 batches; "
        "wall-clock phase timing across one epoch."
    )
}

with open(
    RESULTS / "profiling_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\n=== TOP CPU OPERATIONS ===")
print(operator_table)

print("\n=== SUMMARY ===")
print(f"Epoch wall time: {epoch_seconds:.3f} s")
print("Saved profiling_breakdown.csv")
print("Saved torch_profiler_operations.txt")
print("Saved profiling_summary.json")
print("\nProfiling complete!")