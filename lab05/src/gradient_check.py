
import numpy as np
import torch

from value import Value

# Fixed test inputs
A = 2.0
B = 3.0
C = 1.0
EPS = 1e-5
TOLERANCE = 1e-6


def expression(a, b, c):
    return max(0.0, (a * b + c) ** 2)


def numerical_gradient(values, index):
    plus = values.copy()
    minus = values.copy()

    plus[index] += EPS
    minus[index] -= EPS

    return (
        expression(*plus) - expression(*minus)
    ) / (2 * EPS)


# 1. Our custom autograd engine
a = Value(A)
b = Value(B)
c = Value(C)

output = ((a * b + c) ** 2).relu().sum()
output.backward()

custom_grads = np.array([
    a.grad, b.grad, c.grad
])

# 2. PyTorch autograd
ta = torch.tensor(A, dtype=torch.float64, requires_grad=True)
tb = torch.tensor(B, dtype=torch.float64, requires_grad=True)
tc = torch.tensor(C, dtype=torch.float64, requires_grad=True)

torch_output = ((ta * tb + tc) ** 2).relu().sum()
torch_output.backward()

torch_grads = np.array([
    ta.grad.item(),
    tb.grad.item(),
    tc.grad.item()
])

# 3. Numerical finite differences
inputs = [A, B, C]

numeric_grads = np.array([
    numerical_gradient(inputs, i)
    for i in range(3)
])

# Compare all three methods
custom_vs_torch = np.max(
    np.abs(custom_grads - torch_grads)
)

custom_vs_numeric = np.max(
    np.abs(custom_grads - numeric_grads)
)

print("\n=== GRADIENT COMPARISON ===")
print("Custom autograd:", custom_grads)
print("PyTorch autograd:", torch_grads)
print("Numerical grads:", numeric_grads)

print("\n=== MAX ABSOLUTE DIFFERENCES ===")
print(f"Custom vs PyTorch: {custom_vs_torch:.12f}")
print(f"Custom vs Numerical: {custom_vs_numeric:.12f}")

assert custom_vs_torch < TOLERANCE
assert custom_vs_numeric < TOLERANCE

print("\nAll gradient checks passed!")
