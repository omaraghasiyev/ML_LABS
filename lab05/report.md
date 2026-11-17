# Lab 5: Frameworks and Automatic Differentiation

## 1. Objective

The objective of this laboratory was to investigate computation graphs, automatic differentiation, framework execution modes, and tensor representations.

A scalar automatic differentiation engine was implemented from scratch and compared with PyTorch autograd and numerical gradients. A small neural network was trained using both implementations, followed by experiments comparing eager and traced execution and the performance of contiguous and non-contiguous tensors.

## 2. Scalar Automatic Differentiation Engine

A custom `Value` class was implemented to represent scalar nodes in a computation graph.

Each node stores:

- Its numerical value (`data`)
- Its accumulated gradient (`grad`)
- References to parent nodes (`_prev`)
- The operation that created the node (`_op`)
- A local backward function (`_backward`)

The engine supports addition, multiplication, powers, ReLU, sigmoid, and logarithm operations.

During the forward pass, operations dynamically construct the computation graph. During the backward pass, nodes are topologically sorted and visited in reverse order.

The output gradient is initialized to 1. Gradients are accumulated rather than overwritten, allowing correct differentiation when values are reused in multiple graph branches.

## 3. Gradient Verification

The engine was validated on the following expression:

`((a * b + c) ** 2).relu().sum()`

With `a = 2`, `b = 3`, and `c = 1`, the output was 49.

| Variable | Custom gradient | PyTorch gradient |
|---|---:|---:|
| a | 42.0 | 42.0 |
| b | 28.0 | 28.0 |
| c | 14.0 | 14.0 |

The maximum absolute gradient differences were:

| Comparison | Maximum Absolute Difference |
|---|---:|
| Custom vs PyTorch | 0.000000000000 |
| Custom vs numerical | 0.000000000897 |

Both differences were below the required threshold of `1e-6`.

An additional gradient accumulation test used `x * x + x` with `x = 3`. The engine correctly calculated the gradient of 7.

## 4. Neural Network Training on make_moons

A small neural network with architecture 2 → 8 → 1 was trained on the `make_moons` dataset.

The model used ReLU in the hidden layer, sigmoid in the output layer, and binary cross-entropy loss.

The experiment used 100 samples, 20 epochs, learning rate 0.1, and full-batch stochastic gradient descent.

Both implementations used the same initialization and training configuration for each run.

### Training Performance

| Run | Custom Time (s) | PyTorch Time (s) | Accuracy |
|---|---:|---:|---:|
| 1 | 2.571 | 0.059 | 68% |
| 2 | 2.883 | 0.014 | 87% |
| 3 | 3.125 | 0.013 | 57% |
| 4 | 3.073 | 0.013 | 80% |
| 5 | 3.534 | 0.017 | 84% |

The displayed times are rounded. Both implementations produced identical training accuracy for each run.

**Median custom engine time:** 3.0727 seconds

**Median PyTorch time:** 0.0138 seconds

**Measured speed ratio:** 222.65×

PyTorch was substantially faster because it uses optimized tensor operations, while the custom engine creates and processes many individual Python objects and computation graph nodes.

## 5. Eager vs Traced Execution

A small PyTorch neural network with two linear layers, ReLU, and sigmoid was evaluated using eager execution and `torch.jit.trace`.

A traced computation graph was successfully generated and inspected. It contained the expected linear, ReLU, linear, and sigmoid operations.

After warm-up, inference latency was measured over 100 runs.

| Execution Mode | Median Latency |
|---|---:|
| Eager | 0.068050 ms |
| Traced | 0.054000 ms |

The eager-to-traced latency ratio was approximately 1.26×, indicating that traced execution was faster for this specific model and CPU environment.

### When Compilation or Tracing Helps

Tracing or compilation can reduce framework dispatch overhead, particularly when the same model is executed repeatedly with compatible inputs.

The benefit is workload-dependent. Small operations may benefit from reduced Python overhead, while larger workloads may be dominated by actual tensor computation. Tracing also requires an initial preparation step and may not correctly capture all dynamic Python control flow.

For short-lived workloads, the preparation cost may outweigh the runtime benefit.

## 6. Tensor Representation and Contiguity

The execution input tensor had:

- Shape: `(128, 2)`
- Data type: `torch.float32`
- Contiguous layout: `True`

A tensor of shape `(512, 512)` was transposed to create a non-contiguous view.

The non-contiguous tensor had strides `(1, 512)`, while its contiguous copy had strides `(512, 1)`.

### Contiguity Performance

| Tensor Layout | Median ReLU Latency |
|---|---:|
| Non-contiguous | 0.339250 ms |
| Contiguous | 0.341400 ms |

The difference was negligible in this experiment. The non-contiguous tensor was marginally faster, but this small difference does not establish a general performance advantage.

Contiguity effects depend on memory access patterns, operation implementation, hardware, and measurement variability.

## 7. Conclusions

1. The custom scalar automatic differentiation engine successfully implemented computation graph construction, reverse topological backpropagation, and gradient accumulation.

2. Gradient verification confirmed agreement with PyTorch autograd and numerical differentiation within the required tolerance.

3. PyTorch executed the small neural network training experiment approximately 222.65 times faster than the custom scalar engine, illustrating the computational overhead of Python-level scalar operations.

4. Traced execution provided a 1.26× inference speedup compared with eager execution for the tested CPU model.

5. Tensor contiguity did not produce a meaningful performance difference for the measured elementwise ReLU operation.

Overall, the laboratory demonstrated how automatic differentiation, computation graphs, framework implementation choices, and tensor memory layout influence machine learning system performance.