# Diabetes Prediction — Machine Learning Project

## Introduction

This project applies supervised machine learning techniques to predict whether a patient is likely to develop diabetes based on clinical variables. It was developed as part of a weekly Machine Learning project, combining previously acquired knowledge with new techniques such as feature engineering, class rebalancing and hyperparameter optimisation.

The dataset used is the **Pima Indians Diabetes Dataset** (768 patients, Pima tribe), a widely used benchmark in binary medical classification.

---

## Objective

Build and evaluate a binary classification model capable of predicting diabetes diagnosis (`1 = diabetic`, `0 = non-diabetic`) from patient clinical data, with a focus on maximising **recall for the diabetic class** — since failing to detect a diabetic patient (false negative) has serious medical consequences.

---

## Dataset

| Property | Value |
|---|---|
| Source | Pima Indians Diabetes Dataset (UCI ML Repository) |
| Total records | 768 patients |
| Features | 6 (after preprocessing) |
| Target variable | `outcome` (0 = non-diabetic, 1 = diabetic) |
| Class distribution | ~64% non-diabetic / ~36% diabetic |

### Features used

| Feature | Description |
|---|---|
| `pregnancies` | Number of pregnancies |
| `glucose` | Fasting blood glucose level |
| `bloodpressure` | Diastolic blood pressure |
| `bmi` | Body mass index |
| `diabetespedigreefunction` | Hereditary diabetes risk score |
| `age` | Age in years |

> `skinthickness` and `insulin` were removed due to a high proportion of zero values.

---

## Preprocessing

- **Zero value imputation**: glucose, blood pressure and BMI zeros replaced by the median per class (`outcome = 0` and `outcome = 1`)
- **Train/test split**: 80% train / 20% test — `random_state=0`
- **Scaling**: `MinMaxScaler` applied inside the pipeline (range [0, 1]) — only for distance-based models
- **Rebalancing**: `RandomOverSampler` applied **after the split and only on the training set** to avoid data leakage

---

## Models trained

### Individual models

| Model | Key configuration | Scaling | Rebalancing |
|---|---|---|---|
| KNN | GridSearch k=1–29 | ✓ | ✓ |
| Decision Tree | GridSearch max_depth=1–4 | ✓ | ✓ |
| Logistic Regression | Default parameters | ✓ | ✓ |

### Ensemble models

| Model | Configuration | Rebalancing |
|---|---|---|
| Bagging | 100 trees, max_depth=4 | ✓ |
| Random Forest | 100 trees, max_depth=4 | ✓ |
| AdaBoost | 100 estimators, max_depth=1 | ✓ |
| Gradient Boosting | 100 estimators, max_depth=1 | ✓ |
| Gradient Boosting (tuned) | GridSearch: n_estimators, learning_rate, max_depth | ✓ |

All models trained with `random_state=0` for reproducibility.

---

## Pipeline

All models were trained using `ImbPipeline` from `imbalanced-learn`, ensuring the correct order of transformations:

```python
pipe = ImbPipeline([
    ('scaler', MinMaxScaler()),       # only for KNN and Logistic Regression
    ('over', RandomOverSampler(random_state=0)),
    ('model', model)
])
```

Hyperparameter search was performed using `GridSearchCV` with `cv=5` for KNN, Decision Tree and Gradient Boosting.

---

## Results

| Model | Train acc | Test acc | Overfitting | Recall diabetic | F1 |
|---|---|---|---|---|---|
| KNN baseline | 85.0% | 74.0% | slight | 53.2% | 0.686 |
| KNN + oversampling | 75.9% | 77.3% | none | 76.6% | 0.749 |
| KNN + scaler + over | 76.5% | 78.6% | none | 74.5% | 0.759 |
| Logistic Regression | 75.4% | 76.0% | none | 72.3% | 0.733 |
| Decision Tree | 76.1% | 75.3% | none | 57.4% | 0.706 |
| Bagging | 81.1% | 81.8% | none | 83.0% | 0.799 |
| **Random Forest** | **80.6%** | **82.5%** | **none** | **83.0%** | **0.805** |
| AdaBoost | 77.5% | 80.5% | none | 78.7% | 0.782 |
| Gradient Boosting | 79.0% | 79.9% | none | 80.9% | 0.778 |
| Gradient Boosting tuned | 88.3% | 79.2% | slight | 80.9% | 0.772 |

> ★ Recall on the diabetic class is the most critical metric in this medical context.

---

## Best model

**Random Forest** — 100 trees, max_depth=4, random_state=0

- Accuracy: **82.5%**
- Recall (diabetic): **83.0%**
- F1-score: **0.805**
- No signs of overfitting (train 80.6% ≈ test 82.5%)

Random Forest achieved the best overall balance between all metrics, with strong recall on the positive class and no overfitting — making it the most suitable model for clinical deployment.

---

## Key findings

- **Rebalancing is critical**: KNN without oversampling only detected 53% of diabetic patients. Adding `RandomOverSampler` raised this to 77%.
- **Scaling matters for KNN**: adding `MinMaxScaler` on top of oversampling improved all metrics.
- **Ensemble models outperform individual models** significantly, especially in recall on the positive class.
- **GridSearch can induce overfitting**: Gradient Boosting tuned showed a 9pp gap between train and test accuracy after extensive hyperparameter search.
- **Recall ≠ accuracy**: a model with high accuracy can still miss many diabetic patients. Always check per-class recall.

---

## Evaluation metrics

| Metric | Formula | What it measures |
|---|---|---|
| Accuracy | (TP+TN) / total | Overall correct predictions |
| Precision | TP / (TP+FP) | Of those predicted diabetic, how many actually were? |
| Recall ★ | TP / (TP+FN) | Of all actual diabetics, how many did the model detect? |
| F1-score | 2·(P·R)/(P+R) | Harmonic mean of precision and recall |

---

## Validation

- `GridSearchCV` with `cv=5` for hyperparameter search
- `cross_val_score` with `cv=10` for final model stability evaluation

```
Random Forest — cross_val_score (cv=10)
Mean:  0.731
Std:   0.049
```

---

## Project structure

```
├── ML_copy.ipynb       # Main notebook
├── Diabetes.csv        # Dataset
└── README.md           # This file
```

---

## Libraries used

```python
pandas, numpy, matplotlib, seaborn
scikit-learn (sklearn)
imbalanced-learn (imblearn)
```

---

## Presentacion link 

https://canva.link/v0rbri1ukdn7hua


---