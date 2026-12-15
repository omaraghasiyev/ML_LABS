
# Lab 9 — Benchmarking and Acceleration Concepts

**Course:** Machine Learning and Its Applications  
**Student:** Omar Aghasiyev  
**Student ID:** 68958  
**Dataset:** Fashion-MNIST  
**Framework:** PyTorch 2.3.1  
**ONNX Runtime:** 1.18.0  
**Hardware:** Intel Core i3-1115G4, Windows  

## 1. Objective

The objective of this laboratory was to investigate neural
network benchmarking, inference latency, throughput scaling,
CPU parallelism, computational efficiency, energy consumption,
and runtime acceleration.

The trained Teacher CNN from Lab 7 and the exported ONNX
model from Lab 8 were reused.

## 2. Benchmark Protocol

A benchmark protocol was prepared before collecting
performance measurements.

### Hardware Configuration

| Component | Specification |
|---|---|
| CPU | Intel Core i3-1115G4 |
| Base frequency (TDP-up) | 3.00 GHz |
| Physical cores | 2 |
| Logical cores | 4 |
| RAM | 7.8 GB |
| Operating system | Windows |
| Device | CPU |

### Benchmark Configuration

| Parameter | Value |
|---|---:|
| Random seed | 42 |
| Warm-up iterations | 10 |
| Measured repetitions | 100 |
| Default CPU threads | 2 |
| Default batch size | 1 |
| Numerical precision | FP32 |

The inference benchmarks excluded model initialization
and dataset loading.

Cold-start inference was measured separately.

The experimental protocol is documented in
`benchmark_protocol.md`.

The protocol specified external power and minimal background
activity as intended controlled conditions.

## 3. Single-Sample Inference Latency

The trained Teacher CNN was evaluated using a real
Fashion-MNIST test image.

A total of 100 inference measurements were collected after
10 warm-up iterations.

| Metric | Result |
|---|---:|
| Cold-start latency | 239.8978 ms |
| Mean latency | 1.3168 ms |
| p50 latency | 1.2750 ms |
| p95 latency | 2.1520 ms |
| p99 latency | 2.3424 ms |
| Minimum latency | 0.7433 ms |
| Maximum latency | 2.3730 ms |
| Standard deviation | 0.3573 ms |
| Throughput | 759.39 samples/sec |

The cold-start inference was approximately 188.16 times
slower than the median steady-state inference.

This difference may be associated with runtime
initialization, kernel preparation, and caching effects.

The experiment demonstrates the importance of separating
cold-start latency from steady-state measurements.

The cold-start measurement excludes model loading time.

### Latency Distribution

![Latency Histogram](results/latency_histogram.png)

Evidence:

- `results/latency_samples.csv`
- `results/latency_summary.csv`

## 4. Batch Size and Throughput Scaling

Eight batch sizes were evaluated using the same model,
two CPU threads, and identical benchmark parameters.

| Batch Size | Mean Latency (ms) | Throughput (samples/sec) | Speedup |
|---:|---:|---:|---:|
| 1 | 1.5640 | 639.37 | 1.00x |
| 2 | 3.0427 | 657.32 | 1.03x |
| 4 | 13.6706 | 292.60 | 0.46x |
| 8 | 5.4920 | 1456.67 | 2.28x |
| 16 | 10.6272 | 1505.57 | 2.35x |
| 32 | 16.1903 | 1976.49 | 3.09x |
| 64 | 29.8161 | 2146.49 | 3.36x |
| 128 | 59.3882 | 2155.31 | 3.37x |

Maximum measured throughput was achieved at batch size 128.

However, increasing the batch size from 64 to 128 improved
throughput by only approximately 0.41%, while almost doubling
the mean batch latency.

Therefore, throughput effectively saturated around batch
size 64 under the tested conditions.

Batch size 4 demonstrated unusually high latency variation,
including a p99 latency of 183.3131 ms.

Possible explanations include operating system scheduling
and background activity. The exact cause was not verified.

The anomalous measurements were retained rather than removed.

### Throughput Scaling

![Throughput vs Batch Size](results/throughput_vs_batch.png)

### Batch Latency

![Latency vs Batch Size](results/latency_vs_batch.png)

Evidence: `results/batch_throughput.csv`.

## 5. CPU Thread Scaling

Single-sample inference was evaluated using 1, 2, 4,
and 8 CPU threads.

The processor provides two physical cores and four
logical cores.

Eight threads represent an oversubscription configuration.

| Threads | p50 (ms) | p95 (ms) | Actual Speedup | Ideal Speedup | Efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.2871 | 1.7722 | 1.00x | 1x | 100.00% |
| 2 | 1.4734 | 1.9837 | 0.87x | 2x | 43.68% |
| 4 | 1.4938 | 2.7811 | 0.86x | 4x | 21.54% |
| 8 | 3.5509 | 37.8760 | 0.36x | 8x | 4.53% |

The best measured configuration was one CPU thread,
with a median latency of 1.2871 ms.

Increasing the thread count did not improve single-sample
inference performance.

The relatively small workload may not provide enough
parallel computation to compensate for synchronization
and thread-management overhead.

Oversubscription further increased latency and reduced
parallel efficiency.

The ideal linear speedup represents a mathematical
reference, not an achievable guarantee on this hardware.

### Actual vs Ideal Speedup

![CPU Thread Speedup](results/thread_speedup.png)

### Latency vs Thread Count

![CPU Thread Latency](results/latency_vs_threads.png)

Evidence: `results/thread_scaling.csv`.

## 6. Roofline-Style Performance Analysis

Matrix multiplication and element-wise addition were
benchmarked to investigate computational performance
and effective memory bandwidth.

All operations used FP32 tensors and two CPU threads.

### Theoretical Compute Reference

The estimated AVX2 FP32 compute reference was calculated
using the following assumptions:

- Two physical CPU cores
- 3.00 GHz configurable TDP-up base frequency
- Eight FP32 elements per 256-bit vector
- Two floating-point operations per FMA
- Two vector FMA operations per core per cycle

Estimated reference:

2 × 3.00 × 8 × 2 × 2 = 192 GFLOP/s

This is an illustrative theoretical estimate, not an
official Intel-published GFLOP/s benchmark or absolute
hardware performance ceiling.

Actual performance depends on CPU frequency, instruction
selection, supported execution units, and thermal conditions.

Processor specifications:

https://www.intel.com/content/www/us/en/products/sku/208652/intel-core-i31115g4-processor-6m-cache-up-to-4-10-ghz/specifications.html

### Memory Bandwidth

Element-wise addition was performed using 10 million
FP32 elements.

| Metric | Result |
|---|---:|
| Number of elements | 10,000,000 |
| Median execution time | 7.0262 ms |
| Effective memory bandwidth | 17.0791 GB/s |
| Achieved performance | 1.4233 GFLOP/s |
| Arithmetic intensity | 0.0833 FLOP/byte |

The effective bandwidth was calculated using two input
reads and one output write.

Estimated ridge point:

192 / 17.0791 = 11.2418 FLOP/byte

### Matrix Multiplication

Floating-point operation count was approximated as 2*n^3.

Arithmetic intensity was estimated using the minimum
storage traffic of two input matrices and one output matrix.

| Matrix Size | Median Latency (ms) | GFLOP/s | FLOP/byte | Classification |
|---:|---:|---:|---:|---|
| 128 | 0.0363 | 115.5456 | 21.3333 | Compute-bound |
| 256 | 0.2844 | 117.9832 | 42.6667 | Compute-bound |
| 512 | 2.6716 | 100.4774 | 85.3333 | Compute-bound |
| 1024 | 18.5586 | 115.7140 | 170.6667 | Compute-bound |
| 2048 | 130.8097 | 131.3349 | 341.3333 | Compute-bound |

The highest measured performance was 131.3349 GFLOP/s
for the 2048 × 2048 matrix multiplication.

This corresponds to approximately 68.4% of the
assumed 192 GFLOP/s reference.

Element-wise addition was classified as memory-bound
because of its low arithmetic intensity.

All matrix multiplication workloads were classified
as compute-bound according to the simplified roofline model.

These classifications are preliminary. Actual cache traffic,
memory transactions, CPU frequency, and hardware performance
counters were not measured.

### Roofline Plot

![Roofline Analysis](results/roofline_plot.png)

### Matrix Multiplication Performance

![Matrix Performance](results/matmul_performance.png)

Evidence: `results/roofline_results.csv`.

## 7. Energy and Carbon Estimation

CodeCarbon OfflineEmissionsTracker was used to estimate
energy consumption and carbon emissions.

The configured country was Poland (POL).

The tracking interval was one second, and machine-level
tracking was used.

### Training Configuration

- Model: Teacher CNN initialized from scratch
- Training samples: 4096
- Epochs: 1
- Batch size: 128
- Optimizer: Adam
- Learning rate: 0.001
- Training accuracy: 59.86%
- Training loss: 1.1425

### Inference Configuration

- Model: Trained Teacher CNN checkpoint from Lab 7
- Inference repetitions: 10,000
- Batch size: 1
- Warm-up iterations: 10

### Energy Results

| Metric | Training | Inference |
|---|---:|---:|
| Duration (s) | 5.1742 | 9.5178 |
| Samples | 4096 | 10000 |
| Energy (kWh) | 0.0000243299 | 0.0000447520 |
| Energy (Wh) | 0.02432993 | 0.04475205 |
| Energy (J) | 87.587759 | 161.107379 |
| Carbon emissions (g CO2eq) | 0.01540639 | 0.02833825 |
| Energy per sample (J) | 0.02138373 | 0.01611074 |

The inference workload consumed more estimated total energy
because it processed more samples and ran for a longer time.

However, estimated energy per sample was approximately
24.66% lower during inference.

CodeCarbon could not access direct CPU power monitoring
and therefore used constant CPU power estimation.

Consequently, these measurements primarily reflect
estimated power consumption and workload duration rather
than directly measured differences in hardware power.

The workloads also used different batch sizes and sample
counts, limiting direct efficiency comparisons.

Regional carbon intensity introduces additional uncertainty.

These results should not be interpreted as precise
electrical power measurements.

### Energy Comparison

![Energy Comparison](results/energy_comparison.png)

### Carbon Comparison

![Carbon Comparison](results/carbon_comparison.png)

Evidence:

- `results/training_emissions.csv`
- `results/inference_emissions.csv`
- `results/energy_carbon_summary.csv`

## 8. PyTorch vs ONNX Runtime

The PyTorch Teacher CNN and its ONNX representation
were evaluated using an identical input image.

Both runtimes used FP32 precision, two intra-operation
CPU threads, and one inter-operation thread.

Five benchmark sessions were performed, each containing
10 warm-up iterations and 100 measured repetitions.

The execution order was alternated between sessions
to reduce systematic ordering bias.

### Numerical Validation

Maximum absolute output difference: 0.0000009537.

Required tolerance: 0.0001.

Validation result: PASSED.

### Session-Level Median Latency

| Session | PyTorch (ms) | ONNX Runtime (ms) |
|---:|---:|---:|
| 1 | 0.9835 | 0.2098 |
| 2 | 0.7236 | 0.1566 |
| 3 | 0.6495 | 0.1473 |
| 4 | 0.7346 | 0.2363 |
| 5 | 0.7734 | 0.1875 |

### Combined Results

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Mean latency (ms) | 0.8485 | 0.2108 |
| p50 latency (ms) | 0.7367 | 0.1668 |
| p95 latency (ms) | 1.5134 | 0.3447 |
| p99 latency (ms) | 2.1652 | 0.8214 |
| Throughput (samples/sec) | 1178.60 | 4743.38 |
| Session median standard deviation (ms) | 0.1259 | 0.0369 |

Measured ONNX median latency speedup: 4.4167x.

Median latency reduction: 77.36%.

Mean paired session difference: 0.5854 ms.

Standard deviation of paired differences: 0.1121 ms.

ONNX Runtime achieved lower median latency in all
five benchmark sessions.

The mean paired difference exceeded the observed
standard deviation of the paired differences.

The measured runtime performance difference was therefore
larger than the observed run-to-run variation.

This is descriptive experimental evidence rather than
a formal statistical significance test.

The results demonstrate that runtime-level optimization
can improve inference performance without modifying
the model weights.

### Runtime Latency Comparison

![Runtime Latency](results/runtime_latency_comparison.png)

### Run-to-Run Variation

![Runtime Variation](results/runtime_variation.png)

### Runtime Throughput

![Runtime Throughput](results/runtime_throughput.png)

Evidence:

- `results/runtime_sessions.csv`
- `results/runtime_raw_latencies.csv`
- `results/runtime_summary.csv`
- `results/runtime_paired_sessions.csv`
- `results/runtime_comparison.csv`

## 9. Limitations

- All experiments were conducted on a single Windows laptop.
- Operating system scheduling and background activity may
  have influenced latency measurements.
- CPU frequency and temperature were not recorded.
- Batch-size measurements contained unexplained latency
  anomalies.
- The roofline analysis used simplified arithmetic intensity
  and memory traffic estimates.
- The theoretical FP32 compute reference was calculated
  rather than obtained from an official performance benchmark.
- CodeCarbon used constant CPU power estimation.
- Energy consumption was not measured using a physical
  power meter.
- Runtime comparison involved only five benchmark sessions.
- Results may differ on other CPUs and deployment platforms.

## 10. Conclusions

1. Cold-start inference was substantially slower than
   steady-state inference, demonstrating the importance
   of warm-up iterations.

2. Batch processing increased throughput by approximately
   3.37 times, with throughput effectively saturating
   around batch size 64.

3. Increasing CPU thread count did not improve the
   tested single-sample workload. One thread provided
   the lowest observed median latency.

4. Oversubscription significantly increased inference
   latency and reduced parallel efficiency.

5. The simplified roofline analysis classified element-wise
   addition as memory-bound and matrix multiplication
   as compute-bound.

6. CodeCarbon provided useful approximate energy and
   carbon estimates, although direct CPU power monitoring
   was unavailable.

7. ONNX Runtime achieved approximately 4.42x lower
   median inference latency than PyTorch and consistently
   outperformed PyTorch across all five sessions.

8. Controlled benchmarking, repeated measurements, and
   transparent reporting of limitations are essential for
   reliable machine learning system evaluation.
