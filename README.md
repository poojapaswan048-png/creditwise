# CreditLens

CreditLens is an end-to-end credit-default risk modeling project built on Kaggle's [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/) dataset. It turns applicant, bureau, and previous-application data into calibrated probability-of-default scores and decision bands.

This README records the model results and decision configuration from the completed evaluation run.

## Evaluation summary

- **Best model:** Stacking
- **Training rows:** 215,257
- **Test rows:** 46,127
- **Decision-band cost ratio:** 5.0
- **Decision bands:** `low = 0.188`, `high = 0.191`

## Model comparison

| Model | ROC AUC | Gini | KS | ECE calibrated | ECE uncalibrated | AUC uncalibrated |
|---|---:|---:|---:|---:|---:|---:|
| **Stacking** | **0.7432** | **0.4865** | **0.3677** | 0.0022 | 0.0041 | 0.7436 |
| LightGBM | 0.7429 | 0.4857 | 0.3682 | 0.0017 | 0.3309 | 0.7433 |
| XGBoost | 0.7428 | 0.4856 | 0.3660 | 0.0019 | 0.3418 | 0.7430 |
| CatBoost | 0.7414 | 0.4829 | 0.3645 | 0.0010 | 0.3428 | 0.7416 |
| Random Forest | 0.7350 | 0.4701 | 0.3545 | 0.0026 | 0.2767 | 0.7353 |
| Logistic Regression | 0.7276 | 0.4553 | 0.3401 | 0.0016 | 0.3534 | 0.7283 |

## Key interpretation

The stacking model provides the strongest overall ranking performance, with a ROC AUC of **0.7432**, Gini of **0.4865**, and KS of **0.3677**.

Calibration substantially improves the reliability of predicted probabilities. For example, logistic regression's ECE falls from **0.3534** uncalibrated to **0.0016** calibrated, while LightGBM's falls from **0.3309** to **0.0017**. AUC changes only slightly after calibration, so calibration improves probability quality rather than ranking ability.

The decision bands are based on a cost ratio of **5.0**, meaning the operating thresholds are selected using the relative cost of classification errors rather than a fixed 0.5 threshold:

```text
low: 0.188
high: 0.191
cost_ratio: 5.0
```

## Feature engineering

The project builds model-ready features by:

1. Creating application-level financial and demographic features.
2. Aggregating bureau history for each applicant.
3. Aggregating previous-application history for each applicant.
4. Joining the aggregates into a single modeling table.

The served model uses a consistent 15-feature contract:

```text
ext_source_1, ext_source_2, ext_source_3, credit_to_income,
annuity_to_income, age, emp_years, region_rating, cnt_children,
bureau_dpd, bureau_active, bureau_debt, prev_approval,
prev_refused, prev_count
```

Preprocessing is kept inside the model pipelines so transformations are fitted as part of model training.

## Local quickstart

```bash
make install        # install backend and development dependencies
make data           # download the Kaggle CSVs
make train          # build features, train, calibrate, and save models
make test           # run the test suite
make lint           # run ruff
make serve          # start the local FastAPI app at http://localhost:8000
```

The Kaggle data is not redistributed. To use `make data`, accept the competition rules and provide Kaggle credentials for the Kaggle CLI.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/predict` | POST | Return a calibrated PD, risk band, and decision |
| `/explain` | POST | Return per-feature model attributions |
| `/batch_predict` | POST | Score a CSV and summarize its predictions |
| `/models` | GET | Return model metrics |
| `/health` | GET | Check application health and loaded models |

Required batch columns are `amt_income`, `amt_credit`, `amt_annuity`, `age`, `emp_years`, `region_rating`, `cnt_children`, `ext_source_1`, `ext_source_2`, `ext_source_3`, `bureau_active`, `bureau_dpd`, `bureau_debt`, `prev_approval`, `prev_refused`, and `prev_count`.

Generate a sample batch with:

```bash
python scripts/make_sample_batch.py
```

## Notebooks

| Notebook | Focus |
|---|---|
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Exploratory data analysis |
| [`02_features.ipynb`](notebooks/02_features.ipynb) | Feature engineering |
| [`03_modeling.ipynb`](notebooks/03_modeling.ipynb) | Model comparison and tuning |
| [`04_evaluation.ipynb`](notebooks/04_evaluation.ipynb) | Calibration and evaluation |
| [`05_fairness.ipynb`](notebooks/05_fairness.ipynb) | Fairness analysis |
| [`06_monitoring.ipynb`](notebooks/06_monitoring.ipynb) | Drift monitoring |
| [`exp_pca.ipynb`](notebooks/exp_pca.ipynb) | PCA experiment |

## Project layout

```text
backend/        Python package, API, model pipeline, and tests
frontend/       Browser interface
notebooks/      Analysis and modeling notebooks
scripts/        Data, fixture, tuning, and sample-batch helpers
data/           Raw and processed data locations
models/         Trained model artifacts
```

## Limitations

- These results are based on the stated training/test split and should not be generalized without further validation.
- The reported metrics describe ranking and calibration performance; they do not by themselves establish lending-policy suitability.
- The Kaggle dataset is historical competition data and is not a substitute for production validation.

## Stack

Python · pandas · scikit-learn · XGBoost · LightGBM · CatBoost · FastAPI · uvicorn · pydantic · React · Plotly · pytest · ruff · MLflow
