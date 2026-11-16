# Lab 1: Environment and First System Measurements

## 1. Goal

The goal of this laboratory was to set up a reproducible Python environment, train and evaluate two baseline machine learning models, measure their computational costs, and assess their suitability for different deployment environments.

## 2. Method

The Breast Cancer Wisconsin (Diagnostic) dataset was loaded using `sklearn.datasets.load_breast_cancer`.

The dataset was split into 70% training data and 30% testing data using stratified sampling and `random_state=42`.

Two models were trained:

- Logistic Regression (`max_iter=1000`, `random_state=42`)
- Random Forest (`n_estimators=100`, `random_state=42`)

Accuracy was measured on the test dataset. Training time was measured as the median of five runs after one warm-up. Single-sample inference latency was measured over 100 repetitions after warm-up.

The trained models were saved using Joblib, and their file sizes were recorded. Process memory usage was sampled using Psutil.

The results were compared against the Cloud, Edge, Mobile, and TinyML resource budgets specified in the laboratory manual.

## 3. Results

### Model Accuracy

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.9415 |
| Random Forest | 0.9357 |

### System Measurements

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Training time (median) | 350.2760 ms | 323.2311 ms |
| Inference latency (median) | 0.1159 ms | 6.9596 ms |
| Model size | 1.0303 KB | 284.0713 KB |
| Observed peak process memory | 265.4375 MB | 266.2344 MB |
Peak process memory was sampled at approximately 1 ms intervals during training and inference. The reported values represent the highest observed resident memory usage (RSS) of the Python process, rather than the isolated model memory footprint. Very short memory spikes may not have been captured.

Logistic Regression also produced a convergence warning because the optimization reached its specified maximum of 1,000 iterations.

### Deployment Suitability

| Platform | Logistic Regression | Random Forest |
|---|---|---|
| Cloud | Suitable | Suitable |
| Edge | Suitable | Suitable |
| Mobile | Not suitable | Not suitable |
| TinyML | Not suitable | Not suitable |

Both models met the latency and model-size requirements for Cloud and Edge deployment. Their observed process memory usage exceeded the Mobile and TinyML budgets.

The Cloud assessment assumes a representative 1 GB memory budget, while the manual specifies Cloud memory of at least 1 GB.

These classifications are preliminary because measurements were collected on a Windows Python environment rather than the actual target devices.

### Environment

- Python: 3.11.9
- NumPy: 1.26.4
- Scikit-learn: 1.5.0
- PyArrow: 15.0.2
- MLflow: 2.14.1

The laboratory manual specifies Python 3.11.8 and PyArrow 16.1.0. Python 3.11.9 was used locally, and PyArrow 15.0.2 was used because MLflow 2.14.1 requires a PyArrow version below 16.

The complete installed package versions are recorded in `results/versions.txt`.

## 4. Conclusions

1. Logistic Regression achieved slightly higher test accuracy than Random Forest and provided significantly faster single-sample inference with a much smaller serialized model.

2. Random Forest trained slightly faster in this experiment, but its larger model size and higher inference latency make it less attractive for resource-constrained deployment.

3. Both models appear suitable for Cloud and Edge environments under the measured process-level resource budgets. Mobile and TinyML deployment would require further optimization and measurements on the actual target hardware.