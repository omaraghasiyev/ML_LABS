
import math


class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0

        self._prev = tuple(_children)
        self._op = _op
        self._backward = lambda: None

    def __repr__(self):
        return (
            f"Value(data={self.data:.6f}, "
            f"grad={self.grad:.6f})"
        )

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)

        out = Value(
            self.data + other.data,
            (self, other),
            "+"
        )

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)

        out = Value(
            self.data * other.data,
            (self, other),
            "*"
        )

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __pow__(self, power):
        if not isinstance(power, (int, float)):
            raise TypeError(
                "Power must be an int or float"
            )

        out = Value(
            self.data ** power,
            (self,),
            f"**{power}"
        )

        def _backward():
            self.grad += (
                power * self.data ** (power - 1)
            ) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def relu(self):
        out = Value(
            max(0.0, self.data),
            (self,),
            "ReLU"
        )

        def _backward():
            self.grad += (
                1.0 if self.data > 0 else 0.0
            ) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        # Numerically stable sigmoid
        if self.data >= 0:
            z = math.exp(-self.data)
            result = 1.0 / (1.0 + z)
        else:
            z = math.exp(self.data)
            result = z / (1.0 + z)

        out = Value(
            result,
            (self,),
            "sigmoid"
        )

        def _backward():
            self.grad += (
                out.data * (1.0 - out.data)
            ) * out.grad

        out._backward = _backward
        return out

    def log(self):
        if self.data <= 0:
            raise ValueError(
                "log requires positive input"
            )

        out = Value(
            math.log(self.data),
            (self,),
            "log"
        )

        def _backward():
            self.grad += (
                1.0 / self.data
            ) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)

                for parent in node._prev:
                    build_topo(parent)

                topo.append(node)

        build_topo(self)

        # Reset gradients before backpropagation
        for node in topo:
            node.grad = 0.0

        # Output derivative starts at 1
        self.grad = 1.0

        # Reverse topological order
        for node in reversed(topo):
            node._backward()

    def sum(self):
        # Scalar Value already represents one number
        return self


if __name__ == "__main__":
    a = Value(2.0)
    b = Value(3.0)
    c = Value(1.0)

    result = ((a * b + c) ** 2).relu().sum()
    result.backward()

    print("Result:", result)
    print("a gradient:", a.grad)
    print("b gradient:", b.grad)
    print("c gradient:", c.grad)

    assert result.data == 49.0
    assert a.grad == 42.0
    assert b.grad == 28.0
    assert c.grad == 14.0

    # Test gradient accumulation when a variable
    # is used more than once
    x = Value(3.0)
    repeated = x * x + x
    repeated.backward()

    assert repeated.data == 12.0
    assert x.grad == 7.0
    # Test sigmoid and log
    z = Value(0.0)
    sigmoid_result = z.sigmoid()
    sigmoid_result.backward()

    assert abs(sigmoid_result.data - 0.5) < 1e-12
    assert abs(z.grad - 0.25) < 1e-12

    p = Value(2.0)
    log_result = p.log()
    log_result.backward()

    assert abs(p.grad - 0.5) < 1e-12

    print("\nAll autograd checks passed!")
