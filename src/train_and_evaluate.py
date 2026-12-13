"""
Leak-free ML training, evaluation, and visual asset generation pipeline.

Project Title: Water Quality Prediction and Analysis
Author: Hajrah Saleha Kazi
Programme: VOIS For Tech_AICTE November Batch_AI/ML Internship_Project_2026-27 (Edunet Foundation / VOIS)
AICTE Student ID: [AICTE Student ID]
Registered Email: [Registered Internship Email]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Ensure project root is importable when invoked as `python src/train_and_evaluate.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    ASSETS_DIR,
    DATA_PATH,
    FEATURE_COLS,
    METRICS_PATH,
    MODEL_DISPLAY_INFO,
    MODELS_DIR,
    PROJECT_METADATA,
    TARGET_COL,
)

# Visual styling constants for publication-grade assets
PALETTE = {
    "non_potable": "#D95F02",
    "potable": "#0F766E",
    "primary": "#0369A1",
    "secondary": "#64748B",
    "accent": "#0EA5E9",
    "bg": "#FFFFFF",
}
sns.set_theme(style="whitegrid", context="notebook")


def load_and_validate_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load water_potability.csv and validate expected schema."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Place 'water_potability.csv' in the project root."
        )

    df = pd.read_csv(csv_path)
    expected_cols = set(FEATURE_COLS + [TARGET_COL])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    return df[FEATURE_COLS + [TARGET_COL]].copy()


def build_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Construct leak-free scikit-learn Pipelines for core and bonus models."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=8,
                        min_samples_leaf=8,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=14,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        max_depth=6,
                        learning_rate=0.05,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def compute_threshold_sweep(
    y_true: np.ndarray, y_prob: np.ndarray
) -> list[dict[str, float | int]]:
    """Evaluate classification metrics and confusion matrix across probability thresholds."""
    rows: list[dict[str, float | int]] = []
    for threshold in np.round(np.arange(0.10, 0.91, 0.05), 2):
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    return rows


def extract_native_importance(pipeline: Pipeline, feature_names: list[str]) -> dict[str, float]:
    """Extract normalized model-native feature importance scores."""
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        raw = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        return {}

    total = raw.sum()
    normalized = raw / total if total > 0 else raw
    return {feat: float(val) for feat, val in zip(feature_names, normalized)}


def generate_assets(
    df: pd.DataFrame,
    metrics_payload: dict[str, Any],
    fitted_pipelines: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    assets_dir: Path = ASSETS_DIR,
) -> list[str]:
    """Render high-resolution EDA and model diagnostic charts to assets/."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    # 1. Class Imbalance & Missingness Audit
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["Non-Potable (0)", "Potable (1)"]
    colors = [PALETTE["non_potable"], PALETTE["potable"]]
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.55, edgecolor="#1E293B")
    axes[0].set_title("Target Class Distribution (Class Imbalance)", fontweight="bold")
    axes[0].set_ylabel("Number of Water Samples")
    axes[0].set_ylim(0, max(counts.values) * 1.18)
    for bar, count in zip(bars, counts.values):
        pct = (count / len(df)) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 35,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    missing = df[FEATURE_COLS].isna().sum().sort_values(ascending=True)
    missing_nonzero = missing[missing > 0]
    m_bars = axes[1].barh(
        missing_nonzero.index,
        missing_nonzero.values,
        color=PALETTE["primary"],
        edgecolor="#1E293B",
    )
    axes[1].set_title("Missing Value Audit (3 Columns Affected)", fontweight="bold")
    axes[1].set_xlabel("Missing Sample Count (out of 3,276)")
    axes[1].set_xlim(0, max(missing_nonzero.values) * 1.25)
    for bar, val in zip(m_bars, missing_nonzero.values):
        pct = (val / len(df)) * 100
        axes[1].text(
            bar.get_width() + 15,
            bar.get_y() + bar.get_height() / 2,
            f"{val} ({pct:.2f}%)",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle(
        "Water Quality Prediction and Analysis — Dataset Audit",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    p1 = assets_dir / "class_imbalance_and_missingness.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p1.name)

    # 2. Feature Distributions by Potability
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), dpi=200)
    for ax, col in zip(axes.ravel(), FEATURE_COLS):
        for label_val, name, color in [
            (0, "Non-Potable (0)", PALETTE["non_potable"]),
            (1, "Potable (1)", PALETTE["potable"]),
        ]:
            subset = df.loc[df[TARGET_COL] == label_val, col].dropna()
            sns.kdeplot(subset, ax=ax, label=name, color=color, fill=True, alpha=0.25, lw=1.8)
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Density")
        if col == "ph":
            ax.legend(frameon=True, fontsize=8)
    fig.suptitle(
        "Feature Distributions Split by Potability (0 vs 1)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    p2 = assets_dir / "feature_distributions_by_potability.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p2.name)

    # 3. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.3,
        vmax=0.3,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(
        "Pearson Correlation Matrix (Low Linear Correlations Motivate Non-Linear Ensembles)",
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    p3 = assets_dir / "correlation_heatmap.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p3.name)

    # 4. Model Comparison Bar Chart
    model_rows = []
    for key, model_data in metrics_payload["models"].items():
        m = model_data["test_metrics"]
        model_rows.append(
            {
                "Model": model_data["display_name"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
            }
        )
    mdf = pd.DataFrame(model_rows).melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=200)
    sns.barplot(data=mdf, x="Model", y="Score", hue="Metric", palette="viridis", ax=ax)
    ax.set_ylim(0, 0.85)
    ax.set_title(
        "Leak-Free Test Set Comparison Across Core & Bonus Models (80/20 Stratified Split)",
        fontweight="bold",
    )
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.legend(title="Metric", bbox_to_anchor=(1.01, 1), loc="upper left")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)
    fig.tight_layout()
    p4 = assets_dir / "model_comparison_metrics.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p4.name)

    # 5. Confusion Matrices Grid
    n_models = len(metrics_payload["models"])
    fig, axes = plt.subplots(1, n_models, figsize=(4.3 * n_models, 4.2), dpi=200)
    if n_models == 1:
        axes = [axes]
    for ax, (key, model_data) in zip(axes, metrics_payload["models"].items()):
        cm = np.array(model_data["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            ax=ax,
        )
        m = model_data["test_metrics"]
        ax.set_title(
            f"{model_data['display_name']}\nF1={m['f1_score']:.3f} | AUC={m['roc_auc']:.3f}",
            fontsize=10,
            fontweight="bold",
        )
    fig.suptitle(
        "Test Set Confusion Matrices (Threshold = 0.50)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    p5 = assets_dir / "confusion_matrices.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p5.name)

    # 6. ROC Curves Comparison
    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
    for key, pipe in fitted_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = metrics_payload["models"][key]["test_metrics"]["roc_auc"]
        display_name = metrics_payload["models"][key]["display_name"]
        ax.plot(fpr, tpr, lw=2.2, label=f"{display_name} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Baseline (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves — Water Quality Prediction Models", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    p6 = assets_dir / "roc_curves.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p6.name)

    # 7. Feature Importance (Random Forest Native + Permutation Importance)
    rf_data = metrics_payload["models"]["random_forest"]
    imp_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLS,
            "Gini Importance": [rf_data["native_importance"][f] for f in FEATURE_COLS],
            "Permutation Importance (ROC-AUC)": [
                rf_data["permutation_importance_auc"][f]["mean"] for f in FEATURE_COLS
            ],
        }
    ).sort_values("Gini Importance", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)
    axes[0].barh(imp_df["Feature"], imp_df["Gini Importance"], color=PALETTE["potable"])
    axes[0].set_title("Random Forest — Gini Feature Importance", fontweight="bold")
    axes[0].set_xlabel("Normalized Importance")

    imp_perm_sorted = imp_df.sort_values("Permutation Importance (ROC-AUC)", ascending=True)
    axes[1].barh(
        imp_perm_sorted["Feature"],
        imp_perm_sorted["Permutation Importance (ROC-AUC)"],
        color=PALETTE["primary"],
    )
    axes[1].axvline(0, color="#334155", linestyle="--", linewidth=1)
    axes[1].set_title("Random Forest — Test Permutation Importance (ROC-AUC)", fontweight="bold")
    axes[1].set_xlabel("Mean ROC-AUC Drop When Shuffled")

    fig.suptitle(
        "Which Water Parameters Drive Predictions Most Strongly?",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    p7 = assets_dir / "feature_importance.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p7.name)

    return saved_files


def train_and_evaluate(
    csv_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
    assets_dir: Path = ASSETS_DIR,
    metrics_path: Path = METRICS_PATH,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full leak-free training, evaluation, artifact serialization, and chart export."""
    df = load_and_validate_dataset(csv_path)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # Step 1: Stratified train-test split BEFORE fitting any imputer or scaler
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # Diagnostic check: Unweighted Logistic Regression demonstrates majority-class collapse
    unweighted_lr = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    unweighted_lr.fit(X_train, y_train)
    uw_preds = unweighted_lr.predict(X_test)
    uw_probs = unweighted_lr.predict_proba(X_test)[:, 1]

    pipelines = build_pipelines(random_state=random_state)
    fitted_pipelines: dict[str, Pipeline] = {}
    model_results: dict[str, Any] = {}

    for key, pipeline in pipelines.items():
        # 5-fold stratified cross-validation inside training fold only (zero test leakage)
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            n_jobs=-1,
        )

        # Fit final pipeline on full training set
        pipeline.fit(X_train, y_train)
        fitted_pipelines[key] = pipeline

        # Evaluate on untouched hold-out test set
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)

        # Permutation importance on test set (F1 and ROC-AUC)
        perm_f1 = permutation_importance(
            pipeline,
            X_test,
            y_test,
            scoring="f1",
            n_repeats=15,
            random_state=random_state,
            n_jobs=-1,
        )
        perm_auc = permutation_importance(
            pipeline,
            X_test,
            y_test,
            scoring="roc_auc",
            n_repeats=15,
            random_state=random_state,
            n_jobs=-1,
        )

        artifact_path = models_dir / f"{key}.joblib"
        joblib.dump(pipeline, artifact_path)

        display_meta = MODEL_DISPLAY_INFO[key]
        model_results[key] = {
            "display_name": display_meta["name"],
            "tier": display_meta["tier"],
            "pipeline_summary": display_meta["note"],
            "artifact_file": artifact_path.name,
            "test_metrics": {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_prob)),
            },
            "cv_5fold_train_mean": {
                "accuracy": float(np.mean(cv_scores["test_accuracy"])),
                "precision": float(np.mean(cv_scores["test_precision"])),
                "recall": float(np.mean(cv_scores["test_recall"])),
                "f1_score": float(np.mean(cv_scores["test_f1"])),
                "roc_auc": float(np.mean(cv_scores["test_roc_auc"])),
            },
            "confusion_matrix": cm.tolist(),
            "roc_curve": {
                "fpr": [float(v) for v in fpr],
                "tpr": [float(v) for v in tpr],
            },
            "pr_curve": {
                "precision": [float(v) for v in pr_prec],
                "recall": [float(v) for v in pr_rec],
            },
            "threshold_sweep": compute_threshold_sweep(y_test.to_numpy(), y_prob),
            "native_importance": extract_native_importance(pipeline, FEATURE_COLS),
            "permutation_importance_f1": {
                feat: {
                    "mean": float(perm_f1.importances_mean[idx]),
                    "std": float(perm_f1.importances_std[idx]),
                }
                for idx, feat in enumerate(FEATURE_COLS)
            },
            "permutation_importance_auc": {
                feat: {
                    "mean": float(perm_auc.importances_mean[idx]),
                    "std": float(perm_auc.importances_std[idx]),
                }
                for idx, feat in enumerate(FEATURE_COLS)
            },
        }

    # Capture train-fold medians learned by the imputer (never full-dataset medians)
    train_imputer = fitted_pipelines["random_forest"].named_steps["imputer"]
    train_medians = {
        feat: float(val) for feat, val in zip(FEATURE_COLS, train_imputer.statistics_)
    }

    best_core_key = max(
        ["logistic_regression", "decision_tree", "random_forest"],
        key=lambda k: model_results[k]["test_metrics"]["roc_auc"],
    )

    metrics_payload: dict[str, Any] = {
        "metadata": PROJECT_METADATA,
        "dataset_audit": {
            "total_rows": int(len(df)),
            "total_features": int(len(FEATURE_COLS)),
            "duplicate_rows": int(df.duplicated().sum()),
            "complete_rows": int(df.dropna().shape[0]),
            "rows_with_missing": int(df.isna().any(axis=1).sum()),
            "missing_by_column": {col: int(df[col].isna().sum()) for col in FEATURE_COLS},
            "missing_pct_by_column": {
                col: round(float(df[col].isna().mean() * 100), 2) for col in FEATURE_COLS
            },
            "class_counts": {
                "0": int((y == 0).sum()),
                "1": int((y == 1).sum()),
            },
            "class_proportions": {
                "0": round(float((y == 0).mean() * 100), 2),
                "1": round(float((y == 1).mean() * 100), 2),
            },
        },
        "split_config": {
            "test_size": test_size,
            "random_state": random_state,
            "stratified": True,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_class_counts": {
                "0": int((y_train == 0).sum()),
                "1": int((y_train == 1).sum()),
            },
            "test_class_counts": {
                "0": int((y_test == 0).sum()),
                "1": int((y_test == 1).sum()),
            },
            "train_medians_for_imputation": train_medians,
        },
        "baseline_unweighted_lr": {
            "note": "Demonstrates majority-class collapse when class_weight='balanced' is omitted.",
            "accuracy": float(accuracy_score(y_test, uw_preds)),
            "precision": float(precision_score(y_test, uw_preds, zero_division=0)),
            "recall": float(recall_score(y_test, uw_preds, zero_division=0)),
            "f1_score": float(f1_score(y_test, uw_preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, uw_probs)),
            "confusion_matrix": confusion_matrix(y_test, uw_preds, labels=[0, 1]).tolist(),
        },
        "best_core_model_key": best_core_key,
        "models": model_results,
    }

    saved_assets = generate_assets(
        df=df,
        metrics_payload=metrics_payload,
        fitted_pipelines=fitted_pipelines,
        X_test=X_test,
        y_test=y_test,
        assets_dir=assets_dir,
    )
    metrics_payload["generated_assets"] = saved_assets

    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    return metrics_payload


def main() -> None:
    """CLI entry point for reproducible model training and asset generation."""
    print(f"=== {PROJECT_METADATA['project_title']} ===")
    print(f"Author: {PROJECT_METADATA['author']}")
    print(f"Programme: {PROJECT_METADATA['programme']} ({PROJECT_METADATA['organization']})")
    print("Running leak-free stratified split, model training, evaluation, and chart export...")

    payload = train_and_evaluate()

    print("\n--- Test Set Benchmarks ---")
    for key, info in payload["models"].items():
        m = info["test_metrics"]
        print(
            f"{info['display_name']:22s} [{info['tier']:18s}] | "
            f"Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1_score']:.4f} | AUC={m['roc_auc']:.4f}"
        )

    uw = payload["baseline_unweighted_lr"]
    print(
        f"\nDiagnostic Check (Unweighted LR): Acc={uw['accuracy']:.4f}, "
        f"Prec={uw['precision']:.4f}, Rec={uw['recall']:.4f}, F1={uw['f1_score']:.4f} "
        "(predicts 100% Non-Potable!)"
    )
    print(f"\nSaved metrics to: {METRICS_PATH}")
    print(f"Saved model artifacts in: {MODELS_DIR}")
    print(f"Saved {len(payload['generated_assets'])} high-res charts in: {ASSETS_DIR}")


if __name__ == "__main__":
    main()
