# Data Card — UCI Adult Dataset

## 1. Dataset Overview

**Name:** UCI Adult (Census Income)

**Source:** UCI Machine Learning Repository, accessed through OpenML using `fetch_openml(name="adult", version=2, as_frame=True)`.

**Original authors:** Barry Becker and Ron Kohavi.

**Original data period:** 1994 US Census data.

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0).

**Reference:** Becker, B. & Kohavi, R. (1996). *Adult*. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

## 2. Purpose

The dataset is used for a binary classification task: predicting whether an individual's annual income exceeds $50,000.

The objective of this laboratory is to demonstrate a reproducible, leakage-free data processing workflow and evaluate a Logistic Regression baseline.

This dataset is intended for educational experimentation, not automated real-world employment, credit, or financial decisions.

## 3. Dataset Composition

| Property | Value |
|---|---|
| Total records | 48,842 |
| Original input features | 14 |
| Target column | `class` |
| Target classes | `<=50K`, `>50K` |
| Numerical features | 6 |
| Categorical features | 8 |
| Train rows after cleaning | 34,165 |
| Test rows | 14,653 |
| Transformed feature columns | 107 |

The dataset includes age, workclass, education, occupation, marital status, relationship, race, sex, capital gains, capital losses, hours worked, and country of origin.

## 4. Data Quality

Schema and range validation found no violations under the implemented rules.

Missing values were detected in:

- `workclass`: 2,799
- `occupation`: 2,809
- `native-country`: 857

The original dataset contained 52 exact duplicate rows. After the stratified train/test split, 24 exact duplicates were removed from the training partition only.

A duplicate-conflict audit found five feature-identical groups with conflicting income labels, involving ten rows.

An automated plausibility audit of 50 randomly selected records found no violations of the implemented checks. A separate manual review against the UCI data dictionary remains necessary.

## 5. Preprocessing and Feature Engineering

A stratified 70/30 train/test split was performed before fitted preprocessing.

Missing categorical values were imputed with the training mode; numerical values were imputed with the training median.

Numerical features were clipped using the 1st and 99th percentiles calculated from training data. Standard scaling and one-hot encoding were applied using training-fitted transformations.

Two additional features were evaluated:

- `capital_net = capital-gain - capital-loss`
- `hours_per_age = hours-per-week / (age - 16)`

The test partition remained untouched by duplicate removal and was transformed using parameters learned from training data.

## 6. Label Distribution

| Income class | Records |
|---|---:|
| `<=50K` | 37,155 |
| `>50K` | 11,687 |

The dataset is imbalanced, making F1 score useful alongside accuracy.

## 7. Experimental Results

| Model configuration | Accuracy | F1 score |
|---|---:|---:|
| Logistic Regression baseline | 0.853955 | 0.660102 |
| With engineered features | 0.857777 | 0.669626 |

The additional features improved both evaluation metrics in this experiment.

## 8. Known Biases and Limitations

The data reflects historical United States demographic and economic conditions and may not represent current populations.

Protected and sensitive demographic attributes, including race and sex, are present. Predictions may reproduce historical social and economic inequalities.

The dataset also has missing values, class imbalance, duplicate records, and some conflicting labels.

No subgroup fairness evaluation was conducted. Model accuracy should not be interpreted as evidence of fairness.

## 9. Privacy and Responsible Use

The dataset contains individual-level census-derived records with demographic and employment-related attributes.

Although direct personal identifiers are not included among the model features, combinations of attributes may raise privacy and re-identification concerns.

Access, redistribution, and downstream use should follow the dataset license and appropriate privacy safeguards.

## 10. Reproducibility

The experiment uses random seed 42, a YAML configuration file, a stratified split, and saved preprocessing artifacts.

The full laboratory workflow can be executed from the repository root with:

`python lab04/run_all.py`

The processed dataset content and labels were hashed using SHA256.

**SHA256:**

`ca1f09e80399eda47c02d31335490ab08ea9fbba57105e9bb38b2c26d6ab0378`

This hash can be compared between runs to detect changes in processed data.

## 11. Remaining Limitations

The 50-row data-dictionary audit is not yet manually verified. Additionally, some configuration parameters are documented in YAML but remain hard-coded in individual scripts.

The recorded hash demonstrates the current processed dataset state; repeat-run identity should be checked separately.
