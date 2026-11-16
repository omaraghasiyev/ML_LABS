# Machine Learning and Its Applications — Laboratory Work

This repository contains laboratory assignments for the Machine Learning and Its Applications course.

The laboratories focus on machine learning model development, reproducibility, performance benchmarking, and deployment considerations.

## Project Structure

- `lab01/` — Environment and first system measurements
- `lab02/` — Laboratory 2
- `lab03/` — Laboratory 3
- `lab04/` — Laboratory 4
- `lab05/` — Laboratory 5
- `lab06/` — Laboratory 6
- `lab07/` — Laboratory 7
- `requirements.txt` — Python dependencies
- `.gitignore` — Files excluded from Git tracking

Each completed laboratory contains source code, experimental results, and an individual report.

## Lab 1: Environment and First System Measurements

Lab 1 uses the Breast Cancer Wisconsin (Diagnostic) dataset to compare Logistic Regression and Random Forest.

The experiment evaluates:

- Classification accuracy
- Training time
- Single-sample inference latency
- Serialized model size
- Observed peak process memory
- Cloud, Edge, Mobile, and TinyML deployment suitability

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

Random seed 42 is used for the dataset split and model experiments. Training times are reported as medians of five runs after warm-up, and inference latencies are reported as medians of 100 repetitions.

## Reports

Detailed methods, measurements, deployment decisions, and conclusions are documented in each laboratory's `report.md` file.