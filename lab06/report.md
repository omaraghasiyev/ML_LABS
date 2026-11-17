# Lab 6: Training Pipelines and Project Proposal

## 1. Objective

The objective of Lab 6 was to create a reproducible YAML-driven training pipeline using the best model from Lab 3, analyze computational bottlenecks, compare training configurations, validate gradient accumulation and checkpoint recovery, and prepare an individual project proposal.

The selected architecture was the Fashion-MNIST CNN with 20,490 trainable parameters.

## 2. Reproducible Training and MLflow

The training pipeline uses a YAML configuration containing the random seed, batch size, worker count, learning rate, optimizer, scheduler, gradient accumulation, device, and checkpoint settings.

PyTorch was used for training, and MLflow recorded model parameters, training metrics, validation metrics, test accuracy, and configuration artifacts.

The initial five-epoch CNN experiment achieved:

| Metric | Value |
|---|---:|
| Test accuracy | 89.59% |
| Test loss | 0.2887 |
| Final validation accuracy | 89.86% |

A checkpoint was saved after each epoch.

## 3. Profiling Results

One training epoch was profiled using CPU-based measurements. Detailed PyTorch operator profiling used a limited sample of 10 batches to avoid excessive profiler memory consumption.

| Training phase | Time (s) | Share |
|---|---:|---:|
| Data loading | 20.778 | 32.71% |
| Forward | 18.826 | 29.63% |
| Backward | 21.014 | 33.08% |
| Optimizer | 2.914 | 4.59% |

The total measured epoch wall time was 63.769 seconds.

The most significant costs were backward computation, data loading, and forward computation.

The PyTorch operator-level profile also identified DataLoader processing, convolution backward, max-pooling, and convolution operations as important contributors.

## 4. DataLoader Worker Study

Five worker configurations were benchmarked using 100 batches of Fashion-MNIST images.

| Workers | Throughput (samples/s) |
|---|---:|
| 0 | 2402.25 |
| 1 | 731.10 |
| 2 | 485.88 |
| 4 | 171.71 |
| 8 | 104.38 |

The fastest configuration was `num_workers=0`.

On this Windows CPU system, additional worker creation and inter-process communication introduced substantial overhead for this relatively simple dataset.

The benchmark included worker startup time, so results should not be generalized to longer-running pipelines with persistent workers.

## 5. Batch-Size Study

Five batch sizes were evaluated using Adam with learning rate 0.001 over five epochs.

| Batch Size | Throughput (samples/s) | Peak RSS (MB) | Test Accuracy |
|---|---:|---:|---:|
| 32 | 1027.37 | 312.37 | 90.02% |
| 64 | 1270.55 | 141.50 | 90.06% |
| 128 | 1477.66 | 130.51 | 89.24% |
| 256 | 1561.88 | 161.18 | 88.85% |
| 512 | 1585.79 | 295.79 | 87.82% |

Batch size 64 produced the highest test accuracy, while batch size 512 achieved the greatest training throughput.

The memory figures represent sampled process RSS rather than isolated tensor allocation or GPU memory.

## 6. Optimizer and Scheduler Study

Adam and SGD with momentum were compared using equal ten-epoch budgets and three learning-rate schedulers.

Adam used an initial learning rate of 0.001, while SGD used 0.01.

| Optimizer | Scheduler | Test Accuracy |
|---|---|---:|
| Adam | StepLR | 90.16% |
| Adam | CosineAnnealingLR | 90.28% |
| Adam | ReduceLROnPlateau | 89.80% |
| SGD | StepLR | 90.32% |
| SGD | CosineAnnealingLR | 90.37% |
| SGD | ReduceLROnPlateau | 90.04% |

The highest observed accuracy was 90.37%, achieved using SGD with momentum and CosineAnnealingLR.

The results reflect the selected optimizer-specific learning rates and should not be interpreted as a universal ranking of optimization algorithms.

## 7. Gradient Accumulation

Direct batch-size 256 training was compared against four microbatches of 64 samples with gradient accumulation.

A controlled experiment used 1,024 samples and two epochs.

| Metric | Direct Batch 256 | Batch 64 × 4 |
|---|---:|---:|
| Final training loss | 1.922151 | 1.922151 |
| Final training accuracy | 49.51% | 49.51% |

The maximum parameter difference was approximately `0.00000006`.

The nearly identical results confirm that correctly scaled gradient accumulation can reproduce the behavior of a larger logical batch.

## 8. Checkpoint Recovery

A five-epoch experiment was performed using both uninterrupted training and training interrupted after epoch 3.

The interrupted experiment saved model state, optimizer state, training history, and random number generator states. Training resumed from epoch 4.

| Epoch | Uninterrupted Loss | Resumed Loss |
|---|---:|---:|
| 1 | 2.128421 | 2.128421 |
| 2 | 1.494958 | 1.494958 |
| 3 | 1.046790 | 1.046790 |
| 4 | 0.874551 | 0.874551 |
| 5 | 0.759164 | 0.759164 |

Both maximum parameter difference and maximum loss difference were zero at the reported precision.

The checkpoint recovery test passed.

## 9. Individual Project Proposal

A separate one-page project proposal was prepared under `project_proposal.md`.

The proposed project investigates Fashion-MNIST CNN optimization for CPU edge deployment, targeting inference latency no greater than 50 ms and model size no greater than 5 MB.

Quantization is the planned optimization method.

The proposal requires instructor approval.

## 10. Conclusions

1. A configurable training pipeline was implemented with YAML, MLflow tracking, and checkpoint saving.
2. Profiling identified backward computation and data loading as major runtime contributors.
3. Zero DataLoader workers performed best in the tested Windows environment.
4. Larger batch sizes improved throughput but did not produce the best classification accuracy.
5. SGD with momentum and CosineAnnealingLR achieved the highest accuracy in the optimizer study.
6. Gradient accumulation closely reproduced the behavior of direct batch-size 256 training.
7. Checkpoint recovery reproduced uninterrupted training results.
8. The individual project proposal defines measurable accuracy and deployment objectives.