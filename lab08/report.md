
# Lab 8 — Quantization and Export

**Course:** Machine Learning and Its Applications  
**Student:** Omar Aghasiyev  
**Student ID:** 68958  
**Dataset:** Fashion-MNIST  
**Framework:** PyTorch 2.3.1  
**Hardware:** CPU, Windows  
**Quantization Backend:** fbgemm  

## 1. Objective

The objective of this laboratory was to investigate numerical precision optimization, dynamic and static quantization, ONNX export, and combinations of model compression techniques.

The trained Teacher CNN, structurally pruned model, and distilled Student CNN from Lab 7 were reused.

The experiments evaluated test accuracy, model storage size, numerical reconstruction error, and CPU inference latency.

## 2. Manual Quantization

The first convolutional weight tensor of the trained Teacher CNN was selected for manual symmetric quantization.

The tensor shape was [32, 1, 3, 3], and its original data type was float32.

Symmetric quantization was implemented with a zero-point of zero and a scale calculated from the maximum absolute weight value.

Both per-tensor and per-channel quantization were evaluated at 8-bit, 4-bit, and 2-bit precision.

| Precision | Per-Tensor MSE | Per-Channel MSE |
|---|---:|---:|
| 8-bit | 0.0000009342 | 0.0000005851 |
| 4-bit | 0.0003271869 | 0.0001769244 |
| 2-bit | 0.0184789132 | 0.0104850465 |

Lower numerical precision resulted in higher reconstruction error.

Per-channel quantization produced lower MSE at every tested precision because each output channel received an independent scaling factor.

The 4-bit and 2-bit experiments simulated reduced numerical precision without physical bit packing.

Evidence: `results/manual_quantization.csv`.

## 3. Dynamic Quantization

Post-training dynamic INT8 quantization was applied to the linear layers of the Teacher CNN using the fbgemm backend.

Convolutional layers remained in FP32 precision.

| Metric | Baseline FP32 | Dynamic INT8 |
|---|---:|---:|
| Test accuracy | 90.29% | 90.28% |
| Model size | 4.1916 MB | 1.3175 MB |
| Median latency | 0.7054 ms | 0.7014 ms |

Model size reduction: 68.57%.

Measured speedup: 1.0057x.

Accuracy drop: 0.01 percentage points.

Dynamic quantization significantly reduced model storage requirements while preserving classification accuracy.

The measured latency difference was negligible and does not demonstrate a reliable speed improvement.

Evidence: `results/dynamic_quantization.csv`.

## 4. Static Quantization

Post-training static quantization was implemented using the fbgemm backend.

Convolutional and linear layers were fused with their corresponding ReLU activation functions where applicable.

Calibration was performed using 500 randomly selected training images with random seed 42.

| Metric | Baseline FP32 | Static INT8 |
|---|---:|---:|
| Test accuracy | 90.29% | 90.35% |
| Model size | 4.1916 MB | 1.0637 MB |
| Median latency | 0.8140 ms | 0.6236 ms |

Model size reduction: 74.62%.

Measured speedup: 1.3053x.

Accuracy change: +0.06 percentage points.

Representative calibration data is important because activation ranges must reflect the input distribution expected during inference.

Unrepresentative calibration samples may produce inappropriate scaling factors, increasing quantization error and reducing model accuracy.

The small observed accuracy improvement should not be interpreted as a general guarantee that quantization improves accuracy.

Evidence: `results/static_quantization.csv`.

## 5. ONNX Export and Validation

The original FP32 Teacher CNN was exported to ONNX using torch.onnx.export with opset version 17.

The exported model was validated using the ONNX checker and executed using the ONNX Runtime CPUExecutionProvider.

Numerical agreement was evaluated across all 10,000 test images.

| Metric | PyTorch FP32 | ONNX FP32 |
|---|---:|---:|
| Test accuracy | 90.29% | 90.29% |
| Model size | 4.1916 MB | 4.1908 MB |
| Median latency | 0.8257 ms | 0.1925 ms |

Maximum absolute output difference: 0.0000038147.

Required tolerance: 0.0001.

Numerical validation: PASSED.

Measured ONNX speedup: 4.2905x.

The ONNX model preserved classification accuracy and satisfied the required numerical tolerance.

The ONNX Runtime provided significantly lower measured CPU inference latency during this experiment.

Evidence:

- `results/onnx_export.csv`
- `checkpoints/teacher_model.onnx`

## 6. Combined Model Optimization

Seven model variants were evaluated using the same Fashion-MNIST test dataset containing 10,000 images.

Latency measurements used batch size 1, two CPU threads, 25 warm-up iterations, and 100 measured iterations.

The pruned variant used the 25% structured filter pruning checkpoint from Lab 7.

Dynamic INT8 quantization was applied to the pruned and distilled models to investigate combined compression.

| Model | Accuracy | Size (MB) | Latency (ms) | Speedup |
|---|---:|---:|---:|---:|
| Baseline | 90.29% | 4.1916 | 0.7257 | 1.00x |
| Pruned | 91.09% | 3.0804 | 0.4554 | 1.59x |
| Distilled | 85.45% | 0.4067 | 0.2671 | 2.72x |
| Dynamic Quantization | 90.28% | 1.3175 | 0.7908 | 0.92x |
| Static Quantization | 90.35% | 1.0637 | 1.2733 | 0.57x |
| Pruned + Quantization | 91.08% | 0.9239 | 0.6052 | 1.20x |
| Distilled + Quantization | 85.40% | 0.1192 | 0.7630 | 0.95x |

The structured pruned model achieved the highest test accuracy.

The distilled model achieved the lowest measured inference latency.

The distilled and quantized model achieved the smallest serialized model size, reducing storage requirements by approximately 97.16% compared with the baseline.

The pruned and quantized model provided a favorable balance between accuracy, model size, and latency.

Quantization did not consistently improve inference latency. Runtime overhead, supported CPU kernels, system load, and measurement variability may affect the observed performance.

The static quantization latency differed between the individual experiment and the combined benchmark. Therefore, the combined benchmark values were used for the final model comparison.

### Accuracy vs Latency

![Accuracy vs Latency](results/accuracy_vs_latency.png)

### Accuracy vs Model Size

![Accuracy vs Model Size](results/accuracy_vs_size.png)

### Model Size Comparison

![Model Size Comparison](results/model_size_comparison.png)

## 7. Deployment Recommendations

The deployment budgets introduced in Lab 1 were used to evaluate the model variants.

| Platform | Recommended Model | Justification |
|---|---|---|
| Cloud | Pruned | Highest observed accuracy and low inference latency |
| Edge | Pruned + Quantization | High accuracy with reduced storage requirements |
| Mobile | Pruned + Quantization | Compact model with high accuracy |
| TinyML | None | All evaluated serialized models exceed the 100 KB model-size budget |

The smallest model required approximately 122 KB of serialized storage, exceeding the TinyML model-size constraint.

Cloud, Edge, and Mobile recommendations are preliminary because peak memory consumption was not measured and experiments were conducted on a Windows CPU rather than the actual deployment platforms.

The reported storage measurements represent serialized model state dictionaries or ONNX model files, not complete deployment applications.

## 8. Individual Project Milestone

### Project Title

Predicting English Premier League Football Match Outcomes Using Machine Learning

### Dataset

Historical English Premier League results were obtained from Football-Data.co.uk through a publicly available GitHub dataset mirror.

The original website was inaccessible due to network filtering.

Dataset mirror:
https://github.com/datasets/football-datasets

Four seasons were included:

- 2021/22
- 2022/23
- 2023/24
- 2024/25

The dataset contained 1,520 original matches.

After excluding matches without sufficient historical information, 1,319 processed samples remained.

### Data Pipeline

A reproducible data pipeline was implemented with:

- Dataset ingestion
- Missing-value validation
- Duplicate-match detection
- Match outcome validation
- Historical feature engineering
- Chronological dataset splitting
- SHA256 dataset hashing

All predictive features were calculated from matches played before the prediction date.

The current match result and other post-match statistics were excluded from the input features.

| Split | Samples |
|---|---:|
| Training | 660 |
| Validation | 329 |
| Testing | 330 |
| Total | 1319 |

Missing values: 0.

Duplicate matches: 0.

Invalid match labels: 0.

Processed dataset SHA256:

486de9fec7d1e15a16d20ffa4f94c6ecc4099336e7a135415de49b1fab560840

### Baseline Models

Two baseline classifiers were implemented:

1. Majority Class Baseline
2. Logistic Regression with StandardScaler

Both models were trained using the chronological training partition.

The Logistic Regression model used 12 numerical features describing recent team performance, goals scored and conceded, points per game, and differences between home and away team form.

The scaler was fitted exclusively on training data.

### Baseline Results

| Metric | Majority Baseline | Logistic Regression |
|---|---:|---:|
| Validation accuracy | 0.4681 | 0.5593 |
| Validation macro F1 | 0.2126 | 0.4068 |
| Test accuracy | 0.4182 | 0.5212 |
| Test macro F1 | 0.1966 | 0.3928 |
| Test log loss | 20.9709 | 1.0072 |
| Training time (ms) | 1.4255 | 16.5792 |
| Model size (KB) | 1.3271 | 2.6387 |

Logistic Regression outperformed the majority-class baseline in accuracy and macro F1-score.

However, prediction of drawn matches remained challenging, with a draw recall of approximately 0.01.

The majority-class baseline always predicted home wins, resulting in zero recall for away wins and draws.

Its high log loss resulted from assigning zero probability to non-majority outcomes before numerical clipping.

The trained baseline models establish reference performance for the planned MLP neural network.

The MLP and its optimization remain future project stages.

### Project Evidence

- `../project/src/data_pipeline.py`
- `../project/src/train_baseline.py`
- `../project/results/data_summary.json`
- `../project/results/metrics.json`
- `../project/results/baseline_comparison.csv`
- `../project/checkpoints/majority_baseline.joblib`
- `../project/checkpoints/logistic_regression.joblib`

## 9. Limitations

- Latency measurements were performed on a single Windows CPU environment.
- Quantization did not consistently produce inference speed improvements.
- Peak process memory was not measured.
- Deployment recommendations were not validated on actual target devices.
- The individual project dataset contains a limited number of historical seasons.
- Early-season matches without sufficient historical information were excluded.
- Draw prediction remains challenging.
- The individual project MLP has not yet been trained.

## 10. Conclusions

1. Per-channel quantization achieved lower reconstruction error than per-tensor quantization at all tested precision levels.

2. Dynamic and static INT8 quantization substantially reduced model storage requirements while maintaining classification accuracy.

3. ONNX export preserved numerical agreement within the required tolerance and achieved a measured 4.2905x inference speedup.

4. Combining structured pruning with dynamic quantization provided an effective balance between accuracy, latency, and model size.

5. Quantization alone does not guarantee faster inference, demonstrating the importance of empirical system measurements.

6. The individual project data pipeline and trained baseline models were successfully implemented, establishing a reproducible foundation for future neural network development.
