# Lab 3: Architectures and Their Costs

## 1. Goal

The goal of this laboratory was to implement and compare three deep neural network architectures—Multi-Layer Perceptron (MLP), Convolutional Neural Network (CNN), and an attention-based Transformer—in terms of classification accuracy, parameter count, computational cost, inference latency, and memory-access characteristics.

## 2. Method

### Dataset

Fashion-MNIST was loaded using `torchvision.datasets.FashionMNIST`.

Images were transformed using `ToTensor()` and `Normalize((0.2860,), (0.3530,))`.

The official 60,000 training samples were divided into 55,000 training and 5,000 validation samples using random seed 42. The official 10,000 test samples were kept separately.

Batch size was 128.

### Model Architectures

Three architectures were implemented in PyTorch:

**MLP:** Flatten 784 → Linear 256 → ReLU → Linear 128 → ReLU → Linear 10.

**CNN:** Conv2d(1,16,3,padding=1) → ReLU → MaxPool2d(2) → Conv2d(16,32,3,padding=1) → ReLU → MaxPool2d(2) → Flatten → Linear(1568,10).

**Attention:** Each 28×28 image was divided into 16 patches of 7×7. Each patch was projected into a 64-dimensional representation, followed by two Transformer encoder layers with four attention heads and feedforward dimension 128. Mean pooling and a final linear classifier were used.

The exact architectures from the manual were preserved, although their parameter counts did not meet the suggested 100k–150k parameter range.

### Experimental Protocol

All three models were trained for five epochs with Adam optimizer, learning rate 0.001, and batch size 128.

Model parameters were counted using `torchinfo.summary`. Computational operations were profiled using `thop.profile`, with estimated FLOPs calculated as twice the reported MACs.

Representative layer FLOPs were also calculated manually using the formulas from the laboratory manual.

Inference latency was measured on CPU after warm-up, using the median of 100 runs for batch size 1 and 20 runs for batch size 128.

## 3. Results

### Model Accuracy and Training Time

| Model | Test Accuracy | Test Loss | Training Time |
|---|---:|---:|---:|
| MLP | 87.90% | 0.345610 | 122.89 s |
| CNN | 89.57% | 0.291865 | 245.92 s |
| Attention | 83.55% | 0.468957 | 501.25 s |

CNN achieved the highest test accuracy, while MLP required the least training time.

### Parameter Count and Profiling

| Model | Parameters | THOP MACs | Estimated FLOPs |
|---|---:|---:|---:|
| MLP | 235,146 | 234,752 | 469,504 |
| CNN | 20,490 | 1,031,744 | 2,063,488 |
| Attention | 70,794 | 50,816 | 101,632 |

The Attention profiling result is incomplete because THOP does not capture all internal Transformer operations. Therefore, it should not be interpreted as the full computational cost of the architecture.

### Hand-Calculated FLOPs

| Architecture | Representative Operation | Manual FLOPs |
|---|---|---:|
| MLP | Linear 784→256 | 401,408 |
| CNN | Conv2d 1→16, kernel 3×3, output 28×28 | 225,792 |
| Attention | QKV projections, one encoder layer | 393,216 |
| Attention | Attention score calculation, one encoder layer | 32,768 |

For the MLP, the hand-calculated first-layer value accounts for 401,408 of the model's 469,504 estimated FLOPs, with the remaining operations primarily arising from later linear layers.

For the CNN, the first convolution requires 225,792 FLOPs, but the complete model requires substantially more computation due to additional convolutional and fully connected operations.

The attention-based model has additional matrix multiplications, attention score calculations, weighted value aggregation, feedforward operations, normalization, and activation functions. These are not all reflected in THOP's reported count.

Differences between manual calculations and profiling results also depend on operator coverage and counting conventions.

### Inference Latency

| Model | Batch 1 Median | Batch 128 Median |
|---|---:|---:|
| MLP | 0.1080 ms | 0.8616 ms |
| CNN | 0.4967 ms | 25.0023 ms |
| Attention | 1.2354 ms | 27.6289 ms |

MLP demonstrated the lowest inference latency for both batch sizes.

### Accuracy–Cost Trade-Off

The following plots were generated:

- `results/accuracy_vs_parameters.png`
- `results/accuracy_vs_latency.png`

CNN provided the highest accuracy despite having the fewest parameters. Convolutional weight sharing reduces parameter storage and exploits spatial locality, but convolutional feature-map computation increases the arithmetic workload and runtime.

MLP had the fastest inference in these CPU measurements. Its dense layers use regular matrix multiplication with relatively predictable memory access, although the architecture requires substantially more stored weights.

The attention-based model performed worst in accuracy and latency in this experiment. Self-attention requires interactions between image patches, creating additional matrix operations and access to intermediate attention representations. Although attention can model relationships between distant patches, this advantage did not outweigh its computational costs for the tested Fashion-MNIST setup.

## 4. Conclusions

1. CNN achieved the best classification accuracy (89.57%) with only 20,490 parameters, demonstrating that convolutional weight sharing can provide strong parameter efficiency for image classification.

2. MLP was the fastest model for both batch sizes, making it attractive when inference latency is the primary constraint. However, it had lower accuracy and a larger parameter count than CNN.

3. Attention was the slowest architecture and achieved the lowest accuracy in this experiment. The results demonstrate that architectural complexity does not automatically translate into higher accuracy, and that parameter count alone is insufficient to describe computational cost.