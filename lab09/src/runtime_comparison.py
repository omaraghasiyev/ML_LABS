
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import onnxruntime as ort

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

LAB07 = ROOT / "lab07"
LAB08 = ROOT / "lab08"
LAB09 = ROOT / "lab09"

sys.path.insert(0, str(ROOT / "lab03" / "src"))
sys.path.insert(0, str(LAB07 / "src"))

from data import get_loaders
from models import TeacherCNN
from latency_benchmark import set_seed

RESULTS = LAB09 / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

THREADS = 2
WARMUP = 10
RUNS = 100
SESSIONS = 5


def benchmark(operation):

    latencies = []

    for _ in range(WARMUP):

        operation()

    for _ in range(RUNS):

        start = time.perf_counter()

        operation()

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed)

    return latencies


def summarize(latencies):

    mean = float(np.mean(latencies))

    return {
        "mean_ms": mean,
        "p50_ms": float(
            np.percentile(latencies, 50)
        ),
        "p95_ms": float(
            np.percentile(latencies, 95)
        ),
        "p99_ms": float(
            np.percentile(latencies, 99)
        ),
        "std_ms": float(np.std(latencies)),
        "throughput_samples_sec": 1000 / mean
    }


def plot_results(summary, sessions):

    names = summary["runtime"].tolist()

    x = np.arange(len(names))

    width = 0.25

    plt.figure(figsize=(9, 6))

    for i, metric in enumerate(
        ["p50_ms", "p95_ms", "p99_ms"]
    ):

        plt.bar(
            x + (i - 1) * width,
            summary[metric],
            width,
            label=metric.replace("_ms", "")
        )

    plt.xticks(x, names)
    plt.ylabel("Latency (ms)")
    plt.title("PyTorch vs ONNX Latency Percentiles")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "runtime_latency_comparison.png",
        dpi=160
    )

    plt.close()

    # Session-to-session variation

    plt.figure(figsize=(10, 6))

    for name in names:

        rows = sessions[
            sessions["runtime"] == name
        ]

        plt.plot(
            rows["session"],
            rows["p50_ms"],
            marker="o",
            linewidth=2,
            label=name
        )

    plt.xticks(range(1, SESSIONS + 1))

    plt.xlabel("Benchmark session")
    plt.ylabel("Median latency (ms)")
    plt.title("Runtime Benchmark Variation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "runtime_variation.png",
        dpi=160
    )

    plt.close()

    # Throughput comparison

    plt.figure(figsize=(8, 5))

    plt.bar(
        names,
        summary["throughput_samples_sec"]
    )

    plt.ylabel("Throughput (samples/sec)")
    plt.title("PyTorch vs ONNX Throughput")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "runtime_throughput.png",
        dpi=160
    )

    plt.close()


def main():

    set_seed()

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)

    print("=== LAB 9: RUNTIME COMPARISON ===")

    print("CPU threads:", THREADS)
    print("Warm-up iterations:", WARMUP)
    print("Repetitions per session:", RUNS)
    print("Benchmark sessions:", SESSIONS)

    # Load PyTorch model

    model = TeacherCNN().cpu()

    model.load_state_dict(
        torch.load(
            LAB07 / "checkpoints" / "teacher_best.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    # Load ONNX model

    options = ort.SessionOptions()

    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(
            LAB08 / "checkpoints" /
            "teacher_model.onnx"
        ),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    print("ONNX provider:", session.get_providers())

    # Identical input for both runtimes

    _, _, test_loader = get_loaders(
        batch_size=128
    )

    images, _ = next(iter(test_loader))

    sample = images[:1].contiguous()

    onnx_inputs = {
        session.get_inputs()[0].name:
            sample.numpy()
    }

    def pytorch_inference():

        return model(sample)

    def onnx_inference():

        return session.run(None, onnx_inputs)

    runtimes = {
        "PyTorch": pytorch_inference,
        "ONNX Runtime": onnx_inference
    }

    session_results = []
    raw_results = []

    all_latencies = {
        name: [] for name in runtimes
    }

    with torch.inference_mode():

        # Verify numerical agreement

        pytorch_output = model(sample).numpy()

        onnx_output = onnx_inference()[0]

        difference = float(
            np.max(
                np.abs(
                    pytorch_output - onnx_output
                )
            )
        )

        print(
            f"Maximum output difference: "
            f"{difference:.10f}"
        )

        if difference > 1e-4:

            raise RuntimeError(
                "Numerical validation failed!"
            )

        print("Numerical validation: PASSED")

        for session_id in range(
            1, SESSIONS + 1
        ):

            print(
                f"\n=== SESSION {session_id} ===",
                flush=True
            )

            # Alternate execution order to reduce bias

            order = list(runtimes.keys())

            if session_id % 2 == 0:

                order.reverse()

            for name in order:

                latencies = benchmark(
                    runtimes[name]
                )

                stats = summarize(latencies)

                session_results.append({
                    "runtime": name,
                    "session": session_id,
                    **stats
                })

                all_latencies[name].extend(
                    latencies
                )

                for i, latency in enumerate(
                    latencies,
                    start=1
                ):

                    raw_results.append({
                        "runtime": name,
                        "session": session_id,
                        "iteration": i,
                        "latency_ms": latency
                    })

                print(
                    f"{name:15s} "
                    f"| p50: {stats['p50_ms']:.4f} ms "
                    f"| p95: {stats['p95_ms']:.4f} ms "
                    f"| p99: {stats['p99_ms']:.4f} ms"
                )

    sessions_df = pd.DataFrame(
        session_results
    )

    raw_df = pd.DataFrame(raw_results)

    summary_results = []

    for name in runtimes:

        stats = summarize(
            all_latencies[name]
        )

        session_medians = sessions_df[
            sessions_df["runtime"] == name
        ]["p50_ms"]

        summary_results.append({
            "runtime": name,
            **stats,

            "session_median_std_ms":
                float(
                    session_medians.std(ddof=1)
                ),

            "session_median_min_ms":
                float(session_medians.min()),

            "session_median_max_ms":
                float(session_medians.max()),

            "sessions": SESSIONS,
            "total_repetitions":
                SESSIONS * RUNS,

            "cpu_threads": THREADS,
            "batch_size": 1
        })

    summary_df = pd.DataFrame(
        summary_results
    )

    pytorch = summary_results[0]
    onnx = summary_results[1]

    speedup = (
        pytorch["p50_ms"] / onnx["p50_ms"]
    )

    latency_reduction = (
        1 - onnx["p50_ms"] /
        pytorch["p50_ms"]
    ) * 100

    # Compare paired session medians

    paired = sessions_df.pivot(
        index="session",
        columns="runtime",
        values="p50_ms"
    )

    paired["difference_ms"] = (
        paired["PyTorch"]
        - paired["ONNX Runtime"]
    )

    mean_difference = float(
        paired["difference_ms"].mean()
    )

    difference_std = float(
        paired["difference_ms"].std(ddof=1)
    )

    consistent = bool(
        (paired["difference_ms"] > 0).all()
    )

    exceeds_variation = (
        abs(mean_difference) > difference_std
    )

    comparison = {
        "onnx_speedup": speedup,

        "latency_reduction_percent":
            latency_reduction,

        "mean_paired_difference_ms":
            mean_difference,

        "paired_difference_std_ms":
            difference_std,

        "onnx_faster_in_all_sessions":
            consistent,

        "difference_exceeds_observed_std":
            exceeds_variation,

        "max_output_difference":
            difference
    }

    sessions_df.to_csv(
        RESULTS / "runtime_sessions.csv",
        index=False
    )

    raw_df.to_csv(
        RESULTS / "runtime_raw_latencies.csv",
        index=False
    )

    summary_df.to_csv(
        RESULTS / "runtime_summary.csv",
        index=False
    )

    paired.to_csv(
        RESULTS / "runtime_paired_sessions.csv"
    )

    pd.DataFrame([comparison]).to_csv(
        RESULTS / "runtime_comparison.csv",
        index=False
    )

    plot_results(summary_df, sessions_df)

    print("\n=== FINAL RUNTIME RESULTS ===")

    for row in summary_results:

        print(f"\n--- {row['runtime']} ---")

        print(
            f"Mean latency: "
            f"{row['mean_ms']:.4f} ms"
        )

        print(
            f"p50: {row['p50_ms']:.4f} ms"
        )

        print(
            f"p95: {row['p95_ms']:.4f} ms"
        )

        print(
            f"p99: {row['p99_ms']:.4f} ms"
        )

        print(
            f"Throughput: "
            f"{row['throughput_samples_sec']:.2f} "
            f"samples/sec"
        )

        print(
            f"Session median std: "
            f"{row['session_median_std_ms']:.4f} ms"
        )

        print(
            f"Session median range: "
            f"{row['session_median_min_ms']:.4f} - "
            f"{row['session_median_max_ms']:.4f} ms"
        )

    print("\n=== COMPARISON ===")

    print(f"ONNX speedup: {speedup:.4f}x")

    print(
        f"Latency reduction: "
        f"{latency_reduction:.2f}%"
    )

    print(
        f"Mean paired difference: "
        f"{mean_difference:.4f} ms"
    )

    print(
        f"Paired difference std: "
        f"{difference_std:.4f} ms"
    )

    print(
        "ONNX faster in all sessions:",
        consistent
    )

    print(
        "Difference exceeds observed variation:",
        exceeds_variation
    )

    print("\nResults saved:")
    print("runtime_sessions.csv")
    print("runtime_raw_latencies.csv")
    print("runtime_summary.csv")
    print("runtime_paired_sessions.csv")
    print("runtime_comparison.csv")
    print("runtime_latency_comparison.png")
    print("runtime_variation.png")
    print("runtime_throughput.png")

    print("\nTask 7 complete!")


if __name__ == "__main__":
    main()
