# Lab 4: Data Pipeline and Quality

## 1. Problem Definition

The objective of this laboratory is to develop a reproducible and leakage-free data processing pipeline for the UCI Adult dataset.

The classification problem is to predict whether an individual's annual income exceeds $50,000 using 14 numerical and categorical input features.

The target variable is `class`, containing two categories: `<=50K` and `>50K`.

Success is evaluated using accuracy and F1 score. Accuracy measures overall prediction correctness, while F1 score accounts for the balance between precision and recall for the higher-income class.

The primary engineering constraints are reproducibility, transparent data validation, and prevention of data leakage. All fitted preprocessing operations must learn their parameters exclusively from training data.

The resulting model is intended for educational experimentation, not automated decisions affecting individuals.

## 2. Dataset Ingestion

The UCI Adult dataset was retrieved using:

`fetch_openml(name="adult", version=2, as_frame=True)`

The dataset contains 48,842 records and 15 columns, including 14 input features and one target.

The original dataset was saved as `data/adult_raw.csv` without intentionally modifying its values during ingestion.

## 3. Data Validation

Validation covered column presence, data types, numerical ranges, missing values, duplicates, and target labels.

| Validation Check | Result |
|---|---|
| Missing columns | 0 |
| Unexpected columns | 0 |
| Type violations | 0 |
| Range violations | 0 |
| Invalid labels | 0 |
| Exact duplicate rows | 52 |

Missing values were identified in `workclass` (2,799), `occupation` (2,809), and `native-country` (857).

No rows were silently removed during validation.

## 4. Leakage-Free Processing

The dataset was divided using a stratified 70/30 train/test split with random seed 42.

The split produced 34,189 training rows and 14,653 test rows.

After splitting, 24 exact duplicate rows were removed from training, leaving 34,165 training records.

Numerical missing values were imputed using training medians; categorical missing values were imputed using training modes.

Numerical outliers were clipped using the training set's 1st and 99th percentiles.

Numerical features were standardized and categorical features were one-hot encoded.

Fitted preprocessing parameters were saved using Joblib.

The test partition was not used to fit preprocessing transformations.

## 5. Feature Engineering and Model Evaluation

Two derived features were introduced:

- `capital_net = capital-gain - capital-loss`
- `hours_per_age = hours-per-week / (age - 16)`

A Logistic Regression model was evaluated with and without these features.

| Experiment | Accuracy | F1 Score |
|---|---:|---:|
| Baseline | 0.853955 | 0.660102 |
| Engineered features | 0.857777 | 0.669626 |

The engineered features improved accuracy by approximately 0.38 percentage points and increased F1 score by approximately 0.0095.

## 6. Label Quality Audit

An audit identified five groups of identical input features associated with conflicting income labels, involving ten records.

A reproducible random sample of 50 rows was checked using automated numerical plausibility and label-validity rules.

All 50 sampled records passed the implemented automated checks.

A full manual comparison against the dataset dictionary remains outstanding; therefore, these results should not be interpreted as a completed manual audit.

## 7. Hashing and Reproducibility

The processed training and test feature matrices and labels were hashed using SHA256.

The recorded processed dataset hash is:

`ca1f09e80399eda47c02d31335490ab08ea9fbba57105e9bb38b2c26d6ab0378`

The final processed representation contains 107 feature columns.

A YAML configuration documents dataset information, random seed, preprocessing decisions, and evaluation metrics.

The workflow is executable from the repository root using:

`python lab04/run_all.py`

The complete workflow successfully executed, including ingestion, validation, preprocessing, model training, label audit, and dataset hashing.

## 8. Limitations

The dataset contains historical demographic attributes that may introduce fairness and representativeness concerns.

Five conflicting-label groups were detected but were not automatically corrected.

The 50-row audit was automated, not a completed manual data-dictionary comparison.

Some parameters remain hard-coded in the implementation rather than being loaded directly from YAML.

The model's feature engineering and preprocessing stages are reproducible within the implemented workflow, but portability across environments has not been independently verified.

## 9. Conclusions

1. A leakage-free processing workflow was implemented by splitting the dataset before fitting preprocessing transformations.

2. Schema, range, missing-value, duplicate, and label-quality checks identified important characteristics of the dataset.

3. Feature engineering produced a measurable improvement in Logistic Regression accuracy and F1 score.

4. Dataset hashing and the one-command execution script support reproducibility and traceability.

5. The experiment demonstrates the importance of data validation, transparent preprocessing, and responsible documentation in machine learning systems.