:::writing{variant="document" id="68958"}
# Individual Project Proposal

**Course:** Machine Learning and Its Applications

**Project Title:** Efficient Fashion-MNIST Classification for Edge Deployment

**Student Name:** [Omar Aghasiyev]

**Student ID:** [68958]

## 1. Problem Definition

The project aims to develop an efficient convolutional neural network (CNN) that classifies Fashion-MNIST clothing images while meeting resource constraints for edge deployment.

The central challenge is balancing classification accuracy, inference latency, and model size.

## 2. Dataset

The project will use the Fashion-MNIST dataset, containing 60,000 training and 10,000 test grayscale images across 10 clothing categories.

The official training dataset will be divided into 55,000 training and 5,000 validation images using a fixed random seed. Images will be normalized consistently with Lab 3.

## 3. Baseline Model

The baseline is the CNN implemented in Lab 3, consisting of two convolutional layers, ReLU activations, max-pooling, and a fully connected classification layer.

The model contains **20,490 trainable parameters**.

Previous experimental results include:

- Lab 3 test accuracy: **89.57%**
- Lab 6 initial test accuracy: **89.59%**
- Best Lab 6 optimizer study accuracy: **90.37%**

The best optimizer configuration tested was SGD with momentum and CosineAnnealingLR over 10 epochs.

## 4. Success Metrics

The primary metric will be test classification accuracy, with a target of at least **90%**.

Deployment requirements:

- Single-image inference latency: **≤ 50 ms**
- Model storage size: **≤ 5 MB**
- Execution target: CPU-based edge environment
- Accuracy degradation after optimization: target **≤ 1 percentage point**

## 5. Planned Optimization

The primary optimization technique will be **dynamic or static quantization**, selected according to model compatibility and measured performance.

Static INT8 quantization will be investigated for convolutional layers where supported.

The optimized model will be compared against the FP32 baseline using classification accuracy, serialized model size, and median CPU inference latency.

## 6. Experiment Plan

1. Train and validate the baseline CNN with reproducible configurations.
2. Record model accuracy, parameter count, storage size, and inference latency.
3. Apply a compatible quantization approach.
4. Re-evaluate accuracy, latency, and model size.
5. Document improvements, limitations, and deployment trade-offs.

MLflow will record experiment configurations, evaluation metrics, and model artifacts.

## 7. Expected Outcome

The expected deliverable is a reproducible image classification pipeline with a baseline and optimized CNN, accompanied by a comparison of accuracy, latency, and model size.

The project will demonstrate whether lightweight model optimization improves deployment efficiency without significantly reducing classification quality.