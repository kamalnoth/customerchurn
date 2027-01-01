# Telecom Customer Churn Prediction

End-to-end classification project using the UCI Iranian Churn dataset (3,150 customers). It includes a reproducible training pipeline, leakage review, model comparison, evaluation, feature importance, inference example, and a video presentation script.

## Quick start

1. Install Python 3.10+ and run `python -m pip install -r requirements.txt`.
2. Run `python churn_project.py`. The script uses the bundled UCI CSV (or downloads it if missing), then writes reports, charts, and the fitted model under `outputs/`.


## What the project does

- Uses pandas DataFrames and CSV tables for data quality, summary statistics, comparisons, metrics, confusion matrix, feature importance, and predictions.
- Excludes the customer identifier if present. The published CSV currently has no ID column.
- Excludes `Status` and `Customer Value` from the primary model. Status is measured close to the outcome and can act as a proxy for the end-of-period state; Customer Value is calculated with an undocumented formula and may encode outcome-related behavior. Both are discussed as leakage risks. A real deployment should validate their availability at the intended prediction date.
- Uses a stratified train/test split and a preprocessing pipeline with median imputation and scaling.
- Compares Logistic Regression, class-weighted Random Forest, and class-weighted HistGradientBoosting. Selects by validation average precision, with threshold chosen on validation data to maximize F1.
- Reports precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, and missed-churn cases on the held-out test set in CSV files.
- Saves the final pipeline in `outputs/churn_model.joblib` and a test-set prediction sample for demonstration.

## Completed run

With random seed 42, Hist Gradient Boosting was selected by validation PR-AUC. On the 630-row held-out test split it achieved precision 0.826, recall 0.960, F1 0.888, ROC-AUC 0.993, and PR-AUC 0.964. It identified 95 of 99 churners and missed 4 at the validation-selected threshold (about 0.194). These are benchmark split results and should not be presented as guaranteed performance on new business data. See `outputs/test_metrics.csv` and `outputs/classification_report.csv`.

## Dataset and limitations

Source: [UCI Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset). The dataset has a 12-month observation window and the churn label is recorded at its end. The project uses a random holdout from this historical benchmark, not a time-based or external validation set. Metrics therefore describe this split only and are not a guarantee of operational performance. The dataset's public schema contains `Age` in addition to the fields listed in the assignment. `Age` is retained as a feature; `Customer ID`, when present, is removed.

## Requirements

See `requirements.txt`. No API key is needed. Internet access is needed only for the first dataset download; alternatively, manually place the UCI CSV at `data/iranian_churn.csv`.


