"""
Combined Disease Classification — Model Training & Evaluation Pipeline
======================================================================
Trains and benchmarks classifiers on the unified disease dataset
(built by scripts/build_combined_dataset.py):
  1. LightGBM (with balanced sample weights)
  2. XGBoost (with balanced sample weights)
  3. Random Forest (with balanced class weights)
  4. Support Vector Machine (RBF kernel + StandardScaler)
  5. Logistic Regression (L2 + StandardScaler)

Tasks:
  - Multi-Class Disease Classification (Healthy, COPD, Asthma, Pneumonia,
    Respiratory Infection, Bronchiectasis, Other)
  - Binary Disease Classification (Healthy vs Diseased)

Outputs:
  - reports/disease_benchmark_results.csv
  - reports/figures/fig14_disease_benchmark_comparison.png
  - reports/figures/fig15_disease_confusion_matrices.png
  - models/disease_best_multiclass.joblib
  - models/disease_best_binary.joblib
  - models/disease_scaler.joblib
"""

import os
import time
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def get_models(n_classes, seed=42):
    """Instantiate all 5 classifiers."""
    models = {
        "LightGBM": LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "SVM (RBF)": SVC(
            C=10.0,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=seed,
        ),
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
    }
    return models


def evaluate_task(X, y, label_names, task_name, n_splits=5, seed=42):
    """Run Stratified CV + 80/20 held-out test evaluation for all models."""
    print(f"\n{'=' * 70}")
    print(f"  TASK: {task_name}")
    print(f"  Samples: {len(y)} | Classes: {len(label_names)} -> {label_names}")
    print(f"{'=' * 70}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    n_classes = len(label_names)
    models = get_models(n_classes, seed=seed)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    results = []
    best_model = None
    best_score = -1.0
    best_name = None
    best_cm = None

    for name, clf in models.items():
        t0 = time.time()
        use_scaled = name in {"SVM (RBF)", "Logistic Regression"}
        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test

        # 5-Fold Stratified CV
        cv_accs, cv_bal_accs, cv_f1s = [], [], []
        for tr_idx, va_idx in skf.split(X_tr, y_train):
            X_f_tr, X_f_va = X_tr[tr_idx], X_tr[va_idx]
            y_f_tr, y_f_va = y_train[tr_idx], y_train[va_idx]

            sw = compute_sample_weight("balanced", y_f_tr)
            if name == "XGBoost":
                clf.fit(X_f_tr, y_f_tr, sample_weight=sw)
            else:
                clf.fit(X_f_tr, y_f_tr)

            preds = clf.predict(X_f_va)
            cv_accs.append(accuracy_score(y_f_va, preds))
            cv_bal_accs.append(balanced_accuracy_score(y_f_va, preds))
            cv_f1s.append(f1_score(y_f_va, preds, average="macro", zero_division=0))

        # Fit on full training split & evaluate on held-out test set
        sw_full = compute_sample_weight("balanced", y_train)
        if name == "XGBoost":
            clf.fit(X_tr, y_train, sample_weight=sw_full)
        else:
            clf.fit(X_tr, y_train)

        test_preds = clf.predict(X_te)
        test_acc = accuracy_score(y_test, test_preds)
        test_bal_acc = balanced_accuracy_score(y_test, test_preds)
        test_f1 = f1_score(y_test, test_preds, average="macro", zero_division=0)
        cm = confusion_matrix(y_test, test_preds)
        elapsed = time.time() - t0

        print(
            f"  {name:20s} | CV BalAcc: {np.mean(cv_bal_accs)*100:5.2f}% | "
            f"Test Acc: {test_acc*100:5.2f}% | Test BalAcc: {test_bal_acc*100:5.2f}% | "
            f"Macro F1: {test_f1*100:5.2f}% | {elapsed:4.1f}s"
        )

        results.append({
            "task": task_name,
            "model": name,
            "cv_accuracy": float(np.mean(cv_accs)),
            "cv_balanced_accuracy": float(np.mean(cv_bal_accs)),
            "cv_macro_f1": float(np.mean(cv_f1s)),
            "test_accuracy": float(test_acc),
            "test_balanced_accuracy": float(test_bal_acc),
            "test_macro_f1": float(test_f1),
            "train_time_sec": float(elapsed),
        })

        if test_bal_acc > best_score:
            best_score = test_bal_acc
            best_model = clf
            best_name = name
            best_cm = cm
            best_preds = test_preds

    print(f"\n  Best Model ({task_name}): {best_name} (Test Balanced Acc: {best_score*100:.2f}%)")
    print("\n  Classification Report (Best Model):")
    print(classification_report(y_test, best_preds, target_names=label_names, zero_division=0))

    return pd.DataFrame(results), best_model, best_name, best_cm, scaler


def plot_results(results_df, cm_multi, multi_names, best_multi_name, cm_bin, bin_names, best_bin_name):
    """Save benchmark comparison & confusion matrix figures."""
    # Figure 14: Benchmark Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, task in zip(axes, results_df["task"].unique()):
        sub = results_df[results_df["task"] == task].melt(
            id_vars="model",
            value_vars=["test_accuracy", "test_balanced_accuracy", "test_macro_f1"],
            var_name="Metric",
            value_name="Score",
        )
        sub["Score"] *= 100.0
        sub["Metric"] = sub["Metric"].map({
            "test_accuracy": "Accuracy (%)",
            "test_balanced_accuracy": "Balanced Acc (%)",
            "test_macro_f1": "Macro F1 (%)",
        })
        sns.barplot(data=sub, x="model", y="Score", hue="Metric", ax=ax, palette="viridis")
        ax.set_title(task, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", rotation=20)
        ax.legend(fontsize=9)

    plt.tight_layout()
    fig14 = os.path.join(FIGURES_DIR, "fig14_disease_benchmark_comparison.png")
    plt.savefig(fig14, dpi=300)
    plt.close()
    print(f"Saved: {fig14}")

    # Figure 15: Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, cm, names, title in [
        (axes[0], cm_multi, multi_names, f"Multi-Class Confusion Matrix ({best_multi_name})"),
        (axes[1], cm_bin, bin_names, f"Binary Confusion Matrix ({best_bin_name})"),
    ]:
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=names,
            yticklabels=names,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    fig15 = os.path.join(FIGURES_DIR, "fig15_disease_confusion_matrices.png")
    plt.savefig(fig15, dpi=300)
    plt.close()
    print(f"Saved: {fig15}")


def main():
    parser = argparse.ArgumentParser(description="Train Disease Classification Models on Combined Dataset")
    parser.add_argument("--features", type=str,
                        default=os.path.join(PROCESSED_DIR, "combined_disease_features.csv"))
    parser.add_argument("--labels", type=str,
                        default=os.path.join(PROCESSED_DIR, "combined_disease_labels.csv"))
    parser.add_argument("--min_samples", type=int, default=15,
                        help="Minimum samples required for a disease class to be included in multi-class CV")
    parser.add_argument("--cv_folds", type=int, default=5)
    args = parser.parse_args()

    X_df = pd.read_csv(args.features).fillna(0.0)
    y_df = pd.read_csv(args.labels)

    # Filter classes with fewer than min_samples for multi-class stability
    counts = y_df["disease_name"].value_counts()
    valid_classes = counts[counts >= args.min_samples].index.tolist()
    dropped = counts[counts < args.min_samples]
    if len(dropped) > 0:
        print(f"[INFO] Dropping classes with < {args.min_samples} samples for multi-class: {dropped.to_dict()}")

    mask = y_df["disease_name"].isin(valid_classes)
    X_multi = X_df[mask].values.astype(np.float32)
    le = LabelEncoder()
    y_multi = le.fit_transform(y_df.loc[mask, "disease_name"].values)
    multi_names = list(le.classes_)

    res_multi, best_multi, best_multi_name, cm_multi, scaler_multi = evaluate_task(
        X_multi, y_multi, multi_names, "Multi-Class Disease Classification", n_splits=args.cv_folds
    )

    # Binary: Healthy (0) vs Diseased (1)
    X_bin = X_df.values.astype(np.float32)
    y_bin = (y_df["disease_label"].values != 0).astype(int)
    bin_names = ["Healthy", "Diseased"]

    res_bin, best_bin, best_bin_name, cm_bin, scaler_bin = evaluate_task(
        X_bin, y_bin, bin_names, "Binary Disease Classification (Healthy vs Diseased)", n_splits=args.cv_folds
    )

    # Save results & models
    all_res = pd.concat([res_multi, res_bin], ignore_index=True)
    res_path = os.path.join(REPORTS_DIR, "disease_benchmark_results.csv")
    all_res.to_csv(res_path, index=False)
    print(f"\nSaved benchmark results: {res_path}")

    joblib.dump(best_multi, os.path.join(MODELS_DIR, "disease_best_multiclass.joblib"))
    joblib.dump(best_bin, os.path.join(MODELS_DIR, "disease_best_binary.joblib"))
    joblib.dump(scaler_multi, os.path.join(MODELS_DIR, "disease_scaler.joblib"))
    print(f"Saved best models to: {MODELS_DIR}")

    plot_results(all_res, cm_multi, multi_names, best_multi_name, cm_bin, bin_names, best_bin_name)


if __name__ == "__main__":
    main()
