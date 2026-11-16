# Lab 2: A Neural Network from Scratch

## 1. Goal

The goal of this laboratory was to implement a two-hidden-layer neural network from scratch using NumPy, understand forward and backward propagation, verify the correctness of computed gradients, and compare model configurations and computational performance.

## 2. Method

### Dataset Preparation

The Optical Recognition of Handwritten Digits dataset was loaded using `sklearn.datasets.load_digits`.

The dataset contains 1,797 samples, each with 64 input features representing an 8×8 grayscale digit image.

The pixel values were normalized by dividing by 16. Labels were converted into one-hot vectors representing 10 digit classes.

The dataset was split into 70% training and 30% testing using stratified sampling and `random_state=42`, resulting in 1,257 training samples and 540 test samples.

### Network Architecture

A fully connected neural network with two hidden layers was implemented using NumPy.

The architecture was:

Input (64) → Hidden Layer 1 (W, ReLU) → Hidden Layer 2 (W, ReLU) → Output (10, Softmax).

Hidden widths of W=16 and W=64 were evaluated.

Weight matrices had shapes (64,W), (W,W), and (W,10). Bias vectors had shapes (W,), (W,), and (10,).

Weights were initialized from a normal distribution with mean 0 and standard deviation 0.01, and biases were initialized to zero.

### Forward and Backward Propagation

Forward propagation was implemented using matrix multiplication, ReLU activation, and numerically stable softmax.

Cross-entropy was used as the classification loss function.

The initial untrained loss was 2.302595, close to the expected value of ln(10) = 2.302585.

Backpropagation gradients were derived using the chain rule and implemented manually without relying on automatic differentiation.

### Gradient Checking

Numerical gradient checking was performed using central finite differences with epsilon = 1e-5.

Ten randomly selected weights from the final layer (W3) were checked against analytical gradients.

All 10 checks passed with a relative error below 1e-6, satisfying the laboratory's numerical checking requirement for the tested weights.

The gradient check covers W3 only; additional checks would be needed to validate every layer independently.

### Model Training

All six combinations of hidden widths [16,64] and learning rates [0.001,0.01,0.1] were trained.

Each configuration used 50 epochs, mini-batches of size 32, shuffled training data, and gradient descent.

Loss was recorded after every epoch and plotted in `results/loss_curves.png`.

### Computational Timing

Forward and backward passes were timed separately using a batch size of 32.

One warm-up pass was performed, followed by 100 measurements. Median execution times were reported.

## 3. Results

### Gradient Check

| Metric | Result |
|---|---|
| Weights tested | 10 (W3) |
| Perturbation epsilon | 1e-5 |
| Required relative error | Below 1e-6 |
| Passing checks | 10/10 |
| Requirement met | Yes |

### Training Results

| Hidden Width | Learning Rate | Final Loss | Test Accuracy |
|---|---|---|---|
| 16 | 0.001 | 2.302550 | 10.19% |
| 16 | 0.01 | 2.302476 | 10.19% |
| 16 | 0.1 | 1.597017 | 32.59% |
| 64 | 0.001 | 2.302526 | 10.19% |
| 64 | 0.01 | 2.302343 | 10.19% |
| 64 | 0.1 | 0.168405 | 93.89% |

The best-performing configuration was W=64 with learning rate 0.1, achieving 93.89% test accuracy.

Most lower-learning-rate configurations remained close to random-guessing accuracy, likely because the small initial weights produced very small gradients and slow learning within 50 epochs.

### Timing Results

| Hidden Width | Forward Median | Backward Median | Ratio |
|---|---|---|---|
| 16 | 0.05610 ms | 0.05985 ms | 1.0668 |
| 64 | 0.08090 ms | 0.10185 ms | 1.2590 |

Backward propagation was slower than forward propagation for both tested widths.

This is consistent with the additional matrix multiplication operations needed to compute gradients through the hidden layers.

## 4. Conclusions

1. The neural network's forward and backward calculations were implemented manually using NumPy. The softmax output shape and probabilities were correct, and all ten numerical gradient checks for the final-layer weights passed.

2. Learning rate and hidden-layer width had a major effect on training performance. The W=64, learning rate 0.1 configuration reached 93.89% test accuracy, while smaller learning rates resulted in little improvement within 50 epochs.

3. Backward propagation required more computation time than forward propagation, particularly for the wider network. This demonstrates how network dimensions and matrix multiplication influence training costs.