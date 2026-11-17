# Lab 7 — Model Compression: Pruning and Knowledge Distillation

**Course:** Machine Learning and Its Applications  
**Dataset:** Fashion-MNIST  
**Framework:** PyTorch  
**Hardware:** CPU, Windows  
**Student:** [Omar Aghasiyev]  
**Student ID:** [68958]

## 1. Objective

The objective of Lab 7 was to study neural network compression through global magnitude pruning, layer-wise pruning, structured filter pruning, and knowledge distillation. The experiments investigated classification accuracy, parameter count, checkpoint size, CPU inference latency, computational cost, and energy-related trade-offs.

## 2. Baseline Teacher Model

An oversized CNN was trained on Fashion-MNIST for three epochs using 55,000 training images and 5,000 validation images.

| Metric | Result |
|---|---:|
| Trainable parameters | 1,097,962 |
| Best validation accuracy | 90.24% |
| Test accuracy | 90.29% |
| Test loss | 0.2617 |
| Checkpoint size | 4.192 MB |
| Estimated inference MACs | 8.456 million |

The trained teacher checkpoint was reused for all subsequent pruning and distillation experiments.

## 3. Global and Layer-wise Magnitude Pruning

Weights were ranked according to absolute magnitude. Global pruning selected weights across eligible layers, whereas layer-wise pruning applied the target sparsity independently to each eligible layer.

Six sparsity levels were evaluated: 0%, 25%, 50%, 75%, 90%, and 95%.

The pruned models were fine-tuned for three epochs on a fixed subset of 4,096 training samples. Validation accuracy was evaluated using 5,000 samples.

| Target Sparsity | Global Validation Accuracy | Layer-wise Validation Accuracy |
|---|---:|---:|
| 0% | 91.60% | 91.60% |
| 25% | 91.58% | 91.52% |
| 50% | 91.54% | 91.22% |
| 75% | 91.56% | 85.12% |
| 90% | 91.20% | 64.46% |
| 95% | 89.30% | 23.78% |

Global pruning maintained high classification accuracy even at 90% sparsity. Layer-wise pruning suffered a much larger accuracy degradation at high sparsity, possibly because applying the same pruning ratio independently to every layer removed weights from particularly sensitive layers.

The pruning masks remained fixed during fine-tuning.

**Evidence:** `pruning_accuracy_curve.png`, `pruning_results.csv`, and `pruning_history.csv`.

## 4. Structured Filter Pruning

Structured pruning selected convolutional filters according to their L2 norms. Selected channels were retained, and subsequent layer dimensions were adjusted to construct smaller dense networks.

The structured models were fine-tuned for three epochs using 4,096 training samples.

| Filter Pruning | Parameters | Test Accuracy | Size | Median Latency |
|---|---:|---:|---:|---:|
| 10% | 979,001 | 91.32% | 3.738 MB | 0.9524 ms |
| 25% | 806,634 | 91.09% | 3.080 MB | 0.7768 ms |
| 50% | 526,826 | 89.81% | 2.013 MB | 0.8016 ms |

The 25% structured-pruning configuration reduced the parameter count by approximately 26.5% while maintaining 91.09% test accuracy.

Unlike unstructured pruning, structured filter removal actually changed tensor dimensions. This reduced dense model storage and the number of arithmetic operations required.

Latency values are single-session observations and should not be considered precise hardware speedup guarantees without repeated controlled measurements.

**Evidence:** `structured_pruning.csv` and `structured_pruning_curve.png`.

## 5. Dense vs Sparse Storage and CPU Latency

The baseline and selected unstructured-pruning checkpoints were exported in ordinary dense and sparse COO storage representations.

All inference timings used the dense CNN implementation with batch size 1 and two CPU threads. The sparse COO representation was used only for disk storage comparisons.

| Model | Sparsity | Dense Size | Sparse COO Size | Median CPU Latency |
|---|---:|---:|---:|---:|
| Teacher | 0% | 4.192 MB | 22.351 MB | 1.1364 ms |
| Global 50% | 50% | 4.192 MB | 11.620 MB | 1.5605 ms |
| Global 90% | 90% | 4.192 MB | 2.649 MB | 1.2696 ms |
| Layer-wise 50% | 50% | 4.192 MB | 11.178 MB | 1.6235 ms |
| Layer-wise 90% | 90% | 4.192 MB | 2.240 MB | 1.5011 ms |

Dense checkpoint sizes remained approximately constant after unstructured pruning because tensor shapes were unchanged.

Sparse COO storage became more space-efficient at high sparsity. However, at low sparsity it required substantially more space because tensor indices also had to be stored.

Unstructured pruning did not demonstrate a reliable CPU latency improvement. Standard dense convolution and linear kernels do not automatically skip zero-valued weights.

The latency benchmark measured 100 iterations after 25 warm-up