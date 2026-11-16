
import sys
from importlib.metadata import version, PackageNotFoundError

print("Python version:", sys.version)
print("-" * 45)

packages = [
    "numpy", "pandas", "scikit-learn", "scipy",
    "matplotlib", "seaborn", "torch", "torchvision",
    "torchinfo", "thop", "onnx", "onnxruntime",
    "mlflow", "memory-profiler", "psutil",
    "codecarbon", "fastapi", "uvicorn", "pytest",
    "httpx", "locust", "requests", "pyarrow",
    "joblib", "tqdm"
]

for package in packages:
    try:
        print(f"{package}: {version(package)}")
    except PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")