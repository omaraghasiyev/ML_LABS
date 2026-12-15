# Machine Learning and Its Applications — Laboratory Work

This repository contains laboratory assignments for the Machine Learning and Its Applications course.

The laboratories focus on machine learning model development, reproducibility, performance benchmarking, and deployment considerations.

## Project Structure

| Directory | Topic | Status |
|---|---|---|
| [`lab01/`](lab01/) | Environment and First System Measurements | Completed |
| [`lab02/`](lab02/) | A Neural Network from Scratch | Completed |
| [`lab03/`](lab03/) | Architectures and Their Costs | Completed |
| [`lab04/`](lab04/) | Data Pipeline and Quality | Completed |
| [`lab05/`](lab05/) | Frameworks and Automatic Differentiation | Completed |
| [`lab06/`](lab06/) | Training Pipelines and Project Proposal | Completed |
| [`lab07/`](lab07/) | Model Compression: Pruning and Knowledge Distillation | Completed |
| [`lab08/`](lab08/) | Quantization and Export | Completed |
| [`lab09/`](lab09/) | Benchmarking and Acceleration Concepts | Completed |
| [`project/`](project/) | Premier League Match Outcome Prediction | In progress |

- `requirements.txt` — Python dependencies
- `.gitignore` — Files excluded from Git tracking

Each completed laboratory contains source code, experimental results, and an individual report.

**Progress:** 9 laboratories completed. Lab 10 (Deployment and MLOps) is planned.

## Lab 1: Environment and First System Measurements

Lab 1 uses the Breast Cancer Wisconsin (Diagnostic) dataset to compare Logistic Regression and Random Forest.

The experiment evaluates:

- Classification accuracy
- Training time
- Single-sample inference latency
- Serialized model size
- Observed peak process memory
- Cloud, Edge, Mobile, and TinyML deployment suitability

## Laboratory Reports

| Lab | Main experiments and deliverables |
|---|---|
| [Lab 1](lab01/report.md) | Baseline models and deployment suitability |
| [Lab 2](lab02/report.md) | NumPy neural network, backpropagation and gradient checking |
| [Lab 3](lab03/report.md) | MLP, CNN and Transformer architecture comparison |
| [Lab 4](lab04/report.md) | Reproducible preprocessing, data validation and leakage prevention |
| [Lab 5](lab05/report.md) | Automatic differentiation, eager/traced execution and tensor layout |
| [Lab 6](lab06/report.md) | YAML-driven training, MLflow, profiling and checkpoint recovery |
| [Lab 7](lab07/report.md) | Global, layer-wise and structured pruning; knowledge distillation |
| [Lab 8](lab08/report.md) | Dynamic and static INT8 quantization, ONNX export and compression trade-offs |
| [Lab 9](lab09/report.md) | Latency percentiles, batch and thread scaling, roofline analysis, energy and runtime comparison |

### Selected Results — Labs 8 and 9

- The FP32 ONNX Teacher CNN retained 90.29% test accuracy on Fashion-MNIST.
- Lab 9 compared PyTorch and ONNX Runtime over five benchmark sessions on CPU.
- ONNX median latency was 0.1668 ms versus 0.7367 ms for PyTorch (4.42x speedup).
- Maximum measured batch throughput was 2,155.31 samples/sec.
- Energy and carbon estimates were collected using CodeCarbon, with limitations documented in the report.

See the individual reports for benchmark protocols, measurements and limitations.

## Individual Machine Learning Project

**Predicting English Premier League Football Match Outcomes Using Machine Learning**

The project predicts home wins, draws and away wins using historical match data and pre-match features.

Current progress:

- Historical Premier League data ingestion and chronological splitting.
- Leakage-aware feature engineering using recent team performance.
- Majority-class and Logistic Regression baselines.

Planned work includes MLP training, model evaluation, INT8 optimization, CPU inference benchmarking, a deployed prediction prototype and the final report.

Project files: [`project/`](project/).

## Environment Setup

The laboratory was tested locally with Python 3.11.9.

Create and activate a virtual environment on Windows:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

Install the dependencies:

```cmd
python -m pip install -r requirements.txt
```

Note: PyArrow 15.0.2 was used because the required MLflow 2.14.1 version is incompatible with PyArrow 16.1.0.

## Running Lab 1

Run the scripts from the repository root:

```cmd
python lab01\src\print_versions.py
python lab01\src\train_baselines.py
python lab01\src\measure_system.py
python lab01\src\measure_peak_memory.py
python lab01\src\deployment_fit.py
```

Results are saved in the `lab01/results/` directory.

## Reproducibility

Random seed 42 is used for the dataset split and model experiments where applicable. Benchmark protocols, warm-up counts, repetition counts and evaluation metrics are documented in the corresponding laboratory reports.

## Reports

Detailed methods, measurements, deployment decisions, and conclusions are documented in each laboratory's `report.md` file.
