
# Lab 9 — Benchmark Protocol

**Course:** Machine Learning and Its Applications  
**Student:** Omar Aghasiyev  
**Student ID:** 68958  

## 1. Objective

The objective is to evaluate neural network inference
performance, hardware scaling, computational efficiency,
energy consumption, and runtime optimization under
controlled benchmarking conditions.

## 2. Hardware and Software

- CPU: Intel Core i3-1115G4 @ 3.00 GHz
- Physical CPU cores: 2
- Logical CPU cores: 4
- RAM: 7.8 GB
- Operating system: Windows
- Device: CPU
- PyTorch: 2.3.1+cpu
- ONNX Runtime: 1.18.0

## 3. Workload

- Dataset: Fashion-MNIST
- Model: Teacher CNN from Lab 7
- Checkpoint: lab07/checkpoints/teacher_best.pt
- ONNX model: lab08/checkpoints/teacher_model.onnx
- Input shape: [1, 1, 28, 28]
- Numerical precision: FP32
- Inference mode: enabled

## 4. Benchmark Configuration

- Random seed: 42
- Warm-up iterations: 10
- Measured repetitions: 100
- Default batch size: 1
- Default CPU threads: 2
- Timing function: time.perf_counter()

## 5. Evaluation Metrics

- Median latency (p50)
- 95th percentile latency (p95)
- 99th percentile latency (p99)
- Throughput (samples per second)
- CPU thread speedup
- Achieved floating-point operations per second
- Achieved memory bandwidth
- Estimated energy consumption
- Estimated carbon emissions

## 6. Scaling Experiments

Batch sizes:

1, 2, 4, 8, 16, 32, 64, 128

CPU thread counts:

1, 2, 4, 8, maximum available

The maximum available logical CPU count is 4.
The 8-thread configuration will be evaluated as an
oversubscription experiment.

## 7. Controlled Conditions

- Laptop connected to external power.
- Unnecessary background applications closed.
- Consistent model checkpoint and input data.
- Identical warm-up and repetition counts.
- No concurrent computationally intensive workloads.
- Data loading excluded from inference timing.
- Model initialization excluded from steady-state timing.
- Cold-start inference recorded separately.

## 8. Runtime Comparison

PyTorch and ONNX Runtime will be compared using the
same FP32 model, input tensors, CPU thread count,
warm-up iterations, and measurement repetitions.

Multiple benchmark sessions will be conducted to
evaluate run-to-run variation.

## 9. Energy and Carbon

CodeCarbon will be used to estimate energy consumption
and carbon emissions during training and inference.

These measurements are estimates and may depend on
hardware support, regional carbon intensity, and
power estimation methods.

## 10. Reproducibility

All benchmark scripts, configurations, numerical
results, and generated plots will be saved in the
Lab 9 directory.

The protocol is defined before benchmark measurements
are collected.
