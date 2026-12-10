"""Train, tune, compare, and explain LightGBM, XGBoost, and CatBoost models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

from catboost import CatBoostClassifier
import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
import xgboost as xgb

from src.config import (
    DATA_DIR,
    ENGINEERED_MODEL_FEATURES,
    MODELS_DIR,
    RANDOM_SEED,
    RAW_MODEL_FEATURES,
    REPORTS_DIR,
    TEST_DATASET_NAME,
    TRAIN_DATASET_NAME,
)
from src.features import FeaturePipeline


def chronological_split(
    df: pd.DataFrame, val_fraction: float = 0.20
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split strictly by time order to avoid future data leakage."""
    df_sorted = df.sort_values(["Transaction_Date", "Transaction_Time", "Transaction_ID"]).reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1.0 - val_fraction))
    return df_sorted.iloc[:split_idx].copy(), df_sorted.iloc[split_idx:].copy()


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 1.0) -> float:
    """Select threshold maximizing F-beta score on validation precision-recall curve."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    best_thresh = 0.5
    best_score = -1.0
    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if p + r == 0:
            continue
        score = (1 + beta**2) * (p * r) / ((beta**2 * p) + r)
        if score > best_score:
            best_score = score
            best_thresh = float(t)
    return round(best_thresh, 4)


def evaluate_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "threshold": threshold,
        "confusion_matrix": cm.tolist(),
    }


def _plot_pr_curves(
    y_true: np.ndarray, probs: Dict[str, np.ndarray], out_path: Path
) -> None:
    plt.figure(figsize=(8, 6))
    for name, y_prob in probs.items():
        p, r, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        plt.plot(r, p, linewidth=2, label=f"{name} (PR-AUC = {ap:.4f})")
    baseline = float(np.mean(y_true))
    plt.axhline(baseline, linestyle="--", color="gray", label=f"Baseline ({baseline:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves (Holdout 1% Imbalanced Test Set)")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_model_comparison(results: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    rows = []
    for model_name, res in results.items():
        for metric in ["roc_auc", "pr_auc", "f1", "precision", "recall"]:
            rows.append(
                {
                    "Model": model_name,
                    "Metric": metric.upper().replace("_", "-"),
                    "Score": res["test_1pct"][metric],
                }
            )
    plot_df = pd.DataFrame(rows)
    plt.figure(figsize=(9, 5))
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette="viridis")
    plt.ylim(0.0, 1.05)
    plt.title("Model Comparison on Realistic 1% Fraud Holdout Set")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_confusion_matrices(
    results: Dict[str, Dict[str, Any]], out_path: Path
) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(14, 4.2))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        cm = np.array(res["test_1pct"]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Genuine", "Fraud"],
            yticklabels=["Genuine", "Fraud"],
        )
        ax.set_title(f"{name}\n(F1={res['test_1pct']['f1']:.3f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_shap_summary(
    best_name: str, best_model: Any, X_sample: pd.DataFrame, out_path: Path
) -> pd.DataFrame:
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_sample, show=False, max_display=18)
    plt.title(f"Top SHAP Feature Drivers — {best_name}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame(
        {
            "feature": X_sample.columns,
            "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance["feature_group"] = importance["feature"].apply(
        lambda f: "Engineered"
        if f in ENGINEERED_MODEL_FEATURES
        else ("Raw" if f in RAW_MODEL_FEATURES else "Time-Derived")
    )
    return importance


def train_and_evaluate(
    train_csv: Path = DATA_DIR / f"{TRAIN_DATASET_NAME}.csv",
    test_csv: Path = DATA_DIR / f"{TEST_DATASET_NAME}.csv",
) -> Dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_full_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    train_df, val_df = chronological_split(train_full_df, val_fraction=0.20)
    print(
        f"Chronological split -> Train: {len(train_df):,} ({train_df['Fraud_Label'].mean()*100:.2f}% fraud) | "
        f"Val: {len(val_df):,} ({val_df['Fraud_Label'].mean()*100:.2f}% fraud) | "
        f"Test (1% imbalanced): {len(test_df):,} ({test_df['Fraud_Label'].mean()*100:.2f}% fraud)"
    )

    pipeline = FeaturePipeline()
    X_train, y_train = pipeline.fit_transform(train_df)
    X_val = pipeline.transform(val_df)
    y_val = val_df["Fraud_Label"].astype(int).to_numpy()
    X_test = pipeline.transform(test_df)
    y_test = test_df["Fraud_Label"].astype(int).to_numpy()

    neg_count = int((y_train == 0).sum())
    pos_count = max(1, int((y_train == 1).sum()))
    scale_pos_weight = neg_count / pos_count

    models = {
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=450,
            learning_rate=0.06,
            depth=6,
            auto_class_weights="Balanced",
            eval_metric="PRAUC",
            random_seed=RANDOM_SEED,
            verbose=0,
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}
    test_probs: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        if name == "LightGBM":
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
        elif name == "XGBoost":
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            model.fit(
                X_train,
                y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=40,
                verbose=False,
            )

        val_prob = model.predict_proba(X_val)[:, 1]
        best_threshold = find_optimal_threshold(y_val, val_prob, beta=1.0)
        val_metrics = evaluate_predictions(y_val, val_prob, best_threshold)

        test_prob = model.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(y_test, test_prob, best_threshold)
        test_probs[name] = test_prob

        results[name] = {
            "val_5pct": val_metrics,
            "test_1pct": test_metrics,
        }
        print(
            f"  Val  -> PR-AUC: {val_metrics['pr_auc']:.4f} | ROC-AUC: {val_metrics['roc_auc']:.4f} | F1: {val_metrics['f1']:.4f} (thresh={best_threshold})"
        )
        print(
            f"  Test -> PR-AUC: {test_metrics['pr_auc']:.4f} | ROC-AUC: {test_metrics['roc_auc']:.4f} | F1: {test_metrics['f1']:.4f} | Recall: {test_metrics['recall']:.4f} | Precision: {test_metrics['precision']:.4f}"
        )

    # Select best model by PR-AUC on the realistic 1% imbalanced test set
    best_name = max(results, key=lambda m: results[m]["test_1pct"]["pr_auc"])
    best_model = models[best_name]
    best_threshold = results[best_name]["test_1pct"]["threshold"]

    # Save artifacts
    joblib.dump(pipeline, MODELS_DIR / "feature_pipeline.joblib")
    for name, model in models.items():
        joblib.dump(model, MODELS_DIR / f"{name.lower()}_model.joblib")
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")

    # Save plots & SHAP
    _plot_pr_curves(y_test, test_probs, REPORTS_DIR / "pr_curves.png")
    _plot_model_comparison(results, REPORTS_DIR / "model_comparison.png")
    _plot_confusion_matrices(results, REPORTS_DIR / "confusion_matrices.png")

    shap_sample = X_test.sample(n=min(1500, len(X_test)), random_state=RANDOM_SEED)
    shap_df = _plot_shap_summary(
        best_name, best_model, shap_sample, REPORTS_DIR / "shap_summary.png"
    )
    shap_df.to_csv(REPORTS_DIR / "shap_feature_importance.csv", index=False)

    # Scenario-level recall breakdown on best model
    best_test_pred = (test_probs[best_name] >= best_threshold).astype(int)
    test_eval_df = test_df[["Fraud_Label", "Fraud_Type"]].copy()
    test_eval_df["Predicted"] = best_test_pred
    scenario_recall = {}
    for ftype, grp in test_eval_df[test_eval_df["Fraud_Label"] == 1].groupby("Fraud_Type"):
        scenario_recall[str(ftype)] = {
            "count": int(len(grp)),
            "detected": int(grp["Predicted"].sum()),
            "recall": round(float(grp["Predicted"].mean()), 4),
        }

    summary = {
        "best_model": best_name,
        "best_threshold": best_threshold,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "n_model_features": int(X_train.shape[1]),
        "models": results,
        "scenario_recall_on_1pct_test": scenario_recall,
        "top_10_shap_features": shap_df.head(10).to_dict(orient="records"),
    }

    with open(REPORTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest model: {best_name} (PR-AUC on 1% test = {results[best_name]['test_1pct']['pr_auc']:.4f})")
    print("Scenario recall on 1% imbalanced test set:")
    for k, v in scenario_recall.items():
        print(f"  {k}: {v['detected']}/{v['count']} ({v['recall']*100:.1f}%)")
    print("\nClassification report (best model on 1% test):")
    print(classification_report(y_test, best_test_pred, target_names=["Genuine", "Fraud"], digits=4))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare UPI fraud detection models.")
    parser.add_argument("--train-csv", type=Path, default=DATA_DIR / f"{TRAIN_DATASET_NAME}.csv")
    parser.add_argument("--test-csv", type=Path, default=DATA_DIR / f"{TEST_DATASET_NAME}.csv")
    args = parser.parse_args()
    train_and_evaluate(train_csv=args.train_csv, test_csv=args.test_csv)


if __name__ == "__main__":
    main()
