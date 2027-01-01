"""Reproducible Iranian telecom churn analysis and model training."""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Optional local dependency folder is useful in locked-down teaching machines.
if (ROOT / "_deps").exists():
    sys.path.insert(0, str(ROOT / "_deps"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    precision_recall_curve, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR, OUT_DIR = ROOT / "data", ROOT / "outputs"
DATA_PATH = DATA_DIR / "iranian_churn.csv"
DATA_URL = "https://archive.ics.uci.edu/static/public/563/data.csv"
TARGET = "Churn"
LEAKAGE_RISK = ["Status", "Customer Value"]
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        print("Downloading the public UCI dataset...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    df.columns = [" ".join(str(c).strip().split()) for c in df.columns]
    # Normalize target name and possible ID spelling without changing other labels.
    return df


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    df = load_data()
    if TARGET not in df:
        raise ValueError(f"Expected target column {TARGET!r}; found {df.columns.tolist()}")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    id_cols = [c for c in df.columns if c.lower().replace(" ", "") in {"customerid", "id"}]
    df = df.drop(columns=id_cols)
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Churn target must be encoded as 0/1")

    overview = {
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "target": TARGET, "churn_count": int(df[TARGET].sum()),
        "churn_rate": float(df[TARGET].mean()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().items()},
        "excluded_identifier_columns": id_cols,
        "excluded_leakage_risk_columns": [c for c in LEAKAGE_RISK if c in df.columns],
        "feature_columns": [c for c in df.columns if c not in [TARGET, *LEAKAGE_RISK]],
        "note": "Duplicates are reported but retained: identical observed profiles may belong to distinct customers and no customer ID is supplied."
    }
    quality_rows = [
        {"check": "rows", "item": "dataset", "value": overview["rows"]},
        {"check": "columns", "item": "dataset", "value": overview["columns"]},
        {"check": "target", "item": TARGET, "value": TARGET},
        {"check": "churn_count", "item": TARGET, "value": overview["churn_count"]},
        {"check": "churn_rate", "item": TARGET, "value": overview["churn_rate"]},
        {"check": "duplicate_rows", "item": "dataset", "value": overview["duplicate_rows"]},
        {"check": "excluded_identifier", "item": ", ".join(id_cols) or "none", "value": "excluded"},
        {"check": "excluded_leakage_risk", "item": ", ".join(overview["excluded_leakage_risk_columns"]) or "none", "value": "excluded"},
        {"check": "note", "item": "duplicate handling", "value": overview["note"]},
    ]
    quality_rows.extend({"check": "missing_values", "item": name, "value": count}
                        for name, count in overview["missing_by_column"].items())
    quality_rows.extend({"check": "feature", "item": name, "value": "included"}
                        for name in overview["feature_columns"])
    pd.DataFrame(quality_rows).to_csv(OUT_DIR / "data_quality.csv", index=False)
    df.describe(include="all").T.to_csv(OUT_DIR / "summary_statistics.csv")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET, ax=ax)
    ax.set(title="Churn class balance", xlabel="Churn (1 = yes)", ylabel="Customers")
    fig.tight_layout(); fig.savefig(OUT_DIR / "target_balance.png", dpi=160); plt.close(fig)

    features = [c for c in df.columns if c not in [TARGET, *LEAKAGE_RISK]]
    X, y = df[features].copy(), df[TARGET]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=.20, random_state=RANDOM_STATE, stratify=y)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_trainval, y_trainval, test_size=.25, random_state=RANDOM_STATE, stratify=y_trainval)
    # Every column is numeric in the UCI source; imputation is fit only on training data.
    prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=350, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=180, learning_rate=.08,
            l2_regularization=1.0, random_state=RANDOM_STATE),
    }
    records, fitted = [], {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_valid)[:, 1]
        precision, recall, thresholds = precision_recall_curve(y_valid, prob)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        best = int(np.nanargmax(f1))
        threshold = float(thresholds[best]) if len(thresholds) else .5
        records.append({"model": name, "validation_pr_auc": average_precision_score(y_valid, prob),
                        "validation_roc_auc": roc_auc_score(y_valid, prob),
                        "validation_f1_at_selected_threshold": float(f1[best]), "threshold": threshold})
        fitted[name] = (pipe, threshold)
    comparison = pd.DataFrame(records).sort_values("validation_pr_auc", ascending=False)
    comparison.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    winner = str(comparison.iloc[0]["model"])
    threshold = float(comparison.iloc[0]["threshold"])

    # Refit chosen family on train+validation only, then evaluate exactly once on test.
    final = Pipeline([("preprocess", prep), ("model", models[winner])])
    final.fit(X_trainval, y_trainval)
    prob = final.predict_proba(X_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    metrics = {
        "selected_model": winner, "decision_threshold": threshold,
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "pr_auc_average_precision": float(average_precision_score(y_test, prob)),
        "confusion_matrix_labels": ["actual_non_churn", "actual_churn"],
        "confusion_matrix": cm.tolist(),
        "test_rows": int(len(y_test)), "missed_churn_false_negatives": int(cm[1, 0]),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
    }
    pd.DataFrame([
        {"metric": "selected_model", "value": winner},
        {"metric": "decision_threshold", "value": threshold},
        {"metric": "precision", "value": metrics["precision"]},
        {"metric": "recall", "value": metrics["recall"]},
        {"metric": "f1", "value": metrics["f1"]},
        {"metric": "roc_auc", "value": metrics["roc_auc"]},
        {"metric": "pr_auc_average_precision", "value": metrics["pr_auc_average_precision"]},
        {"metric": "test_rows", "value": metrics["test_rows"]},
        {"metric": "missed_churn_false_negatives", "value": metrics["missed_churn_false_negatives"]},
    ]).to_csv(OUT_DIR / "test_metrics.csv", index=False)
    pd.DataFrame(metrics["classification_report"]).T.rename_axis("class").to_csv(
        OUT_DIR / "classification_report.csv")
    pd.DataFrame(metrics["confusion_matrix"], index=["actual_non_churn", "actual_churn"],
                 columns=["predicted_non_churn", "predicted_churn"]).rename_axis("actual").to_csv(
        OUT_DIR / "confusion_matrix.csv")
    sample = X_test.copy()
    sample.insert(0, "actual_churn", y_test)
    sample["churn_probability"] = prob
    sample["predicted_churn"] = pred
    sample.to_csv(OUT_DIR / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"], ax=ax)
    ax.set(title="Held-out test confusion matrix", xlabel="Predicted", ylabel="Actual")
    fig.tight_layout(); fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=160); plt.close(fig)
    fpr, tpr, _ = roc_curve(y_test, prob)
    pr, rc, _ = precision_recall_curve(y_test, prob)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}"); axes[0].plot([0,1],[0,1],"--",color="gray"); axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate"); axes[0].legend()
    axes[1].plot(rc, pr, label=f"AP = {metrics['pr_auc_average_precision']:.3f}"); axes[1].axhline(y.mean(), linestyle="--", color="gray", label="prevalence baseline"); axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision"); axes[1].legend()
    fig.tight_layout(); fig.savefig(OUT_DIR / "evaluation_curves.png", dpi=160); plt.close(fig)

    # Permutation importance evaluated on held-out data; higher is stronger PR-AUC loss.
    pi = permutation_importance(final, X_test, y_test, scoring="average_precision",
        n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"feature": features, "importance_mean": pi.importances_mean,
                        "importance_std": pi.importances_std}).sort_values("importance_mean", ascending=False)
    imp.to_csv(OUT_DIR / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5)); sns.barplot(data=imp.head(12), x="importance_mean", y="feature", ax=ax)
    ax.set(title="Permutation importance on held-out test set", xlabel="Decrease in average precision", ylabel="Feature")
    fig.tight_layout(); fig.savefig(OUT_DIR / "feature_importance.png", dpi=160); plt.close(fig)
    joblib.dump({"pipeline": final, "threshold": threshold, "features": features,
                 "excluded_leakage_risk_columns": LEAKAGE_RISK}, OUT_DIR / "churn_model.joblib")
    print(f"Finished. Selected: {winner}; test PR-AUC={metrics['pr_auc_average_precision']:.3f}; recall={metrics['recall']:.3f}")
    print(f"Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
