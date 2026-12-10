"""Review 2 Core Data Science Pipeline: EDA, Cleansing, Transformation, Scaling, Feature Selection & PCA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, chi2, f_classif, mutual_info_classif
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    DATA_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SKEWED_NUMERIC_COLUMNS,
    TEST_DATASET_NAME,
    TRAIN_DATASET_NAME,
)
from src.features import BASE_NUMERIC_FEATURES, FeaturePipeline, clean_raw_dataframe
from src.train import chronological_split, find_optimal_threshold


def run_eda(df: pd.DataFrame, reports_dir: Path = REPORTS_DIR) -> Dict[str, Any]:
    """Generate univariate profiling, bivariate fraud rates, and multivariate anomaly charts."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Univariate distribution profiling
    uni_rows = []
    for col in BASE_NUMERIC_FEATURES:
        s = pd.to_numeric(df[col], errors="coerce")
        q25 = float(s.quantile(0.25))
        q75 = float(s.quantile(0.75))
        uni_rows.append(
            {
                "feature": col,
                "count": int(s.notna().sum()),
                "missing": int(s.isna().sum()),
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "min": round(float(s.min()), 4),
                "q25": round(q25, 4),
                "median": round(float(s.median()), 4),
                "q75": round(q75, 4),
                "max": round(float(s.max()), 4),
                "iqr": round(q75 - q25, 4),
                "skewness": round(float(s.skew()), 4),
                "kurtosis": round(float(s.kurtosis()), 4),
            }
        )
    uni_df = pd.DataFrame(uni_rows)
    uni_df.to_csv(reports_dir / "eda_univariate_stats.csv", index=False)

    # 2. Bivariate fraud rate profiling across risk indicators & categories
    baseline_rate = float(df["Fraud_Label"].mean())
    bivariate_cols = [
        "Transaction_Type",
        "Device_Type",
        "Authentication_Method",
        "Is_New_Device",
        "Is_New_Location",
        "Is_VPN_Used",
        "IP_Location_Mismatch",
        "Is_New_Beneficiary",
        "Unusual_Transaction_Time",
        "High_Risk_Receiver",
        "Failed_PIN_Attempts",
    ]
    bi_rows = []
    for col in bivariate_cols:
        grouped = df.groupby(col)["Fraud_Label"].agg(["count", "sum", "mean"]).reset_index()
        for _, row in grouped.iterrows():
            rate = float(row["mean"])
            bi_rows.append(
                {
                    "feature": col,
                    "category": str(row[col]),
                    "total_txns": int(row["count"]),
                    "fraud_txns": int(row["sum"]),
                    "fraud_rate_pct": round(rate * 100.0, 2),
                    "lift_vs_baseline": round(rate / max(baseline_rate, 1e-6), 2),
                }
            )
    bi_df = pd.DataFrame(bi_rows).sort_values(["feature", "fraud_rate_pct"], ascending=[True, False])
    bi_df.to_csv(reports_dir / "eda_bivariate_fraud_rates.csv", index=False)

    # 3. Multivariate correlation heatmap
    corr_cols = [
        "Transaction_Amount",
        "Failed_PIN_Attempts",
        "Is_New_Device",
        "Is_New_Location",
        "IP_Location_Mismatch",
        "Is_New_Beneficiary",
        "Amount_Deviation",
        "Transaction_Velocity",
        "Distance_From_Previous_Transaction",
        "Receiver_Unique_Senders",
        "High_Risk_Receiver",
        "Unusual_Transaction_Time",
        "Fraud_Label",
    ]
    corr_mat = df[corr_cols].corr()
    plt.figure(figsize=(11, 8.5))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.4)
    plt.title("Multivariate Correlation Heatmap (Numeric Features vs. Fraud_Label)")
    plt.tight_layout()
    plt.savefig(reports_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close()

    # 4. Anomaly pattern plots (univariate + bivariate)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sample = df.sample(n=min(6000, len(df)), random_state=RANDOM_SEED).copy()
    sample["Label"] = sample["Fraud_Label"].map({0: "Genuine", 1: "Fraud"})
    sample["Log_Amount"] = np.log1p(sample["Transaction_Amount"])

    sns.kdeplot(
        data=sample,
        x="Log_Amount",
        hue="Label",
        common_norm=False,
        fill=True,
        alpha=0.35,
        palette={"Genuine": "#0d9488", "Fraud": "#e11d48"},
        ax=axes[0],
    )
    axes[0].set_title("Log1p(Transaction Amount): Genuine vs. Fraud")
    axes[0].set_xlabel("log1p(Transaction_Amount)")

    sns.scatterplot(
        data=sample,
        x="Amount_Deviation",
        y="Transaction_Velocity",
        hue="Fraud_Type",
        alpha=0.65,
        s=28,
        ax=axes[1],
    )
    axes[1].set_title("Bivariate Anomaly Clusters: Amount Deviation vs. Velocity")
    axes[1].set_xlim(-2, min(40, float(sample["Amount_Deviation"].quantile(0.995)) + 2))
    axes[1].legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(reports_dir / "eda_anomaly_patterns.png", dpi=150)
    plt.close()

    return {
        "rows_profiled": int(len(df)),
        "baseline_fraud_rate_pct": round(baseline_rate * 100.0, 2),
        "most_skewed_feature": str(uni_df.sort_values("skewness", ascending=False).iloc[0]["feature"]),
        "max_skewness": float(uni_df["skewness"].max()),
    }


def run_cleansing_and_outlier_audit(
    df: pd.DataFrame, reports_dir: Path = REPORTS_DIR
) -> Dict[str, Any]:
    """Audit raw data cleanliness, verify imputation on dirty samples, and profile IQR outliers."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    _, raw_stats = clean_raw_dataframe(df, deduplicate=True)

    # Stress-test cleansing & imputation on injected dirty records to demonstrate robustness
    dirty_sample = df.head(200).copy()
    dirty_sample = pd.concat([dirty_sample, dirty_sample.iloc[:5]], ignore_index=True)  # 5 duplicates
    dirty_sample.loc[0, "Transaction_Amount"] = np.nan
    dirty_sample.loc[1, "Transaction_Amount"] = -250.0  # invalid negative
    dirty_sample.loc[2, "Transaction_Type"] = "  p2p "  # messy whitespace & case
    dirty_sample.loc[3, "Device_Type"] = "NA"  # placeholder null string
    dirty_sample.loc[4, "Distance_From_Previous_Transaction"] = np.nan

    cleaned_dirty, dirty_stats = clean_raw_dataframe(dirty_sample, deduplicate=True)
    pipe = FeaturePipeline()
    X_dirty, _ = pipe.fit_transform(dirty_sample)
    dirty_stats["post_imputation_nulls"] = int(X_dirty.isna().sum().sum())

    # IQR Outlier audit comparing Genuine vs. Fraud
    outlier_rows = []
    for col in BASE_NUMERIC_FEATURES:
        s = pd.to_numeric(df[col], errors="coerce")
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        is_out = (s < lower) | (s > upper)
        genuine_rate = float(is_out[df["Fraud_Label"] == 0].mean() * 100.0)
        fraud_rate = float(is_out[df["Fraud_Label"] == 1].mean() * 100.0)
        outlier_rows.append(
            {
                "feature": col,
                "iqr_lower": round(lower, 2),
                "iqr_upper": round(upper, 2),
                "overall_outlier_pct": round(float(is_out.mean() * 100.0), 2),
                "genuine_outlier_pct": round(genuine_rate, 2),
                "fraud_outlier_pct": round(fraud_rate, 2),
                "policy": (
                    "Preserved (extreme values carry fraud signal; log1p + RobustScaler used for linear/PCA)"
                    if fraud_rate > genuine_rate
                    else "Preserved (within expected behavioural spread)"
                ),
            }
        )
    out_df = pd.DataFrame(outlier_rows)
    out_df.to_csv(reports_dir / "outlier_audit.csv", index=False)

    report = {
        "raw_dataset_audit": raw_stats,
        "dirty_stress_test_audit": dirty_stats,
        "outlier_policy_summary": (
            "Outliers are intentionally NOT dropped or blindly clipped because extreme amounts, "
            "distances, and velocities are primary fraud indicators; instead, log1p and RobustScaler are applied."
        ),
    }
    with open(reports_dir / "cleansing_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def run_transformation_and_scaling_audit(
    train_df: pd.DataFrame, val_df: pd.DataFrame, reports_dir: Path = REPORTS_DIR
) -> FeaturePipeline:
    """Measure skewness reduction from log1p transforms and verify StandardScaler/RobustScaler."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    pipe = FeaturePipeline()
    X_train, _ = pipe.fit_transform(train_df)
    X_val = pipe.transform(val_df)

    # 1. Skewness before vs. after log1p transformation
    skew_rows = []
    for raw_col, log_col in SKEWED_NUMERIC_COLUMNS:
        skew_rows.append(
            {
                "raw_feature": raw_col,
                "transformed_feature": log_col,
                "raw_skewness": round(float(X_train[raw_col].skew()), 4),
                "transformed_skewness": round(float(X_train[log_col].skew()), 4),
                "raw_kurtosis": round(float(X_train[raw_col].kurtosis()), 4),
                "transformed_kurtosis": round(float(X_train[log_col].kurtosis()), 4),
            }
        )
    pd.DataFrame(skew_rows).to_csv(reports_dir / "transformation_skewness.csv", index=False)

    # 2. Scaling verification on validation data
    X_val_std = pipe.transform_scaled(val_df, method="standard")
    X_val_rob = pipe.transform_scaled(val_df, method="robust")
    scale_rows = []
    for col in ["Transaction_Amount", "Log_Transaction_Amount", "Amount_Deviation", "Distance_From_Previous_Transaction"]:
        scale_rows.append(
            {
                "feature": col,
                "unscaled_mean": round(float(X_val[col].mean()), 4),
                "unscaled_std": round(float(X_val[col].std()), 4),
                "standard_scaled_mean": round(float(X_val_std[col].mean()), 4),
                "standard_scaled_std": round(float(X_val_std[col].std()), 4),
                "robust_scaled_median": round(float(X_val_rob[col].median()), 4),
                "robust_scaled_iqr": round(
                    float(X_val_rob[col].quantile(0.75) - X_val_rob[col].quantile(0.25)), 4
                ),
            }
        )
    pd.DataFrame(scale_rows).to_csv(reports_dir / "scaling_summary.csv", index=False)
    return pipe


def run_feature_selection_and_pca(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, Any]:
    """Run statistical feature selection (MI, ANOVA F, Chi2, correlation pruning) and PCA reduction."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    pipe = FeaturePipeline()
    X_train, y_train = pipe.fit_transform(train_df)
    X_val = pipe.transform(val_df)
    y_val = val_df["Fraud_Label"].astype(int).to_numpy()
    X_test = pipe.transform(test_df)
    y_test = test_df["Fraud_Label"].astype(int).to_numpy()

    # 1. VarianceThreshold check
    vt = VarianceThreshold(threshold=0.0)
    vt.fit(X_train)
    zero_var_features = [c for c, keep in zip(X_train.columns, vt.get_support()) if not keep]

    # 2. Mutual Information (deterministic subsample for speed)
    mi_idx = np.random.default_rng(RANDOM_SEED).choice(
        len(X_train), size=min(15000, len(X_train)), replace=False
    )
    mi_scores = mutual_info_classif(
        X_train.iloc[mi_idx], y_train.iloc[mi_idx], random_state=RANDOM_SEED
    )

    # 3. ANOVA F-test & Chi-Square (MinMax non-negative for chi2)
    f_scores, f_pvals = f_classif(X_train, y_train)
    minmax = MinMaxScaler()
    X_train_mm = minmax.fit_transform(X_train)
    chi2_scores, chi2_pvals = chi2(X_train_mm, y_train)

    # 4. Multicollinearity / High-Correlation Audit (|r| > 0.90)
    corr_matrix = X_train.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_pairs = []
    redundant_drops = set()
    mi_map = dict(zip(X_train.columns, mi_scores))
    for col in upper.columns:
        matches = upper.index[upper[col] > 0.90].tolist()
        for row_feat in matches:
            r_val = float(upper.loc[row_feat, col])
            drop_candidate = col if mi_map[row_feat] >= mi_map[col] else row_feat
            redundant_drops.add(drop_candidate)
            high_corr_pairs.append(
                {
                    "feature_a": row_feat,
                    "feature_b": col,
                    "abs_pearson_r": round(r_val, 4),
                    "dropped_redundant": drop_candidate,
                }
            )
    pd.DataFrame(high_corr_pairs).to_csv(reports_dir / "high_correlation_pairs.csv", index=False)

    fs_df = pd.DataFrame(
        {
            "feature": X_train.columns,
            "mutual_info": np.round(mi_scores, 5),
            "anova_f_score": np.round(np.nan_to_num(f_scores, nan=0.0), 2),
            "anova_p_value": np.round(np.nan_to_num(f_pvals, nan=1.0), 6),
            "chi2_score": np.round(np.nan_to_num(chi2_scores, nan=0.0), 2),
            "chi2_p_value": np.round(np.nan_to_num(chi2_pvals, nan=1.0), 6),
            "redundant_corr_gt_0_90": [f in redundant_drops for f in X_train.columns],
        }
    ).sort_values("mutual_info", ascending=False)
    fs_df.to_csv(reports_dir / "feature_selection_scores.csv", index=False)

    # Plot Top 15 features by Mutual Information
    top15_mi = fs_df.head(15).iloc[::-1]
    plt.figure(figsize=(9, 6))
    colors = ["#94a3b8" if r else "#0d9488" for r in top15_mi["redundant_corr_gt_0_90"]]
    plt.barh(top15_mi["feature"], top15_mi["mutual_info"], color=colors)
    plt.xlabel("Mutual Information Score")
    plt.title("Top 15 Features by Mutual Information (Teal = Selected, Gray = Collinear > 0.90)")
    plt.tight_layout()
    plt.savefig(reports_dir / "feature_selection_ranking.png", dpi=150)
    plt.close()

    # 5. PCA Dimensionality Reduction (on StandardScaler-normalized features)
    X_train_std = pipe.transform_scaled(train_df, method="standard")
    X_val_std = pipe.transform_scaled(val_df, method="standard")
    X_test_std = pipe.transform_scaled(test_df, method="standard")

    pca_full = PCA(random_state=RANDOM_SEED)
    pca_full.fit(X_train_std)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    pca_var_df = pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, len(cum_var) + 1)],
            "component_num": list(range(1, len(cum_var) + 1)),
            "explained_variance_ratio": np.round(pca_full.explained_variance_ratio_, 5),
            "cumulative_variance": np.round(cum_var, 5),
        }
    )
    pca_var_df.to_csv(reports_dir / "pca_variance.csv", index=False)

    n_85 = int(np.searchsorted(cum_var, 0.85) + 1)
    n_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_95 = int(np.searchsorted(cum_var, 0.95) + 1)

    # Scree plot
    plt.figure(figsize=(8.5, 5))
    plt.plot(
        pca_var_df["component_num"],
        pca_var_df["cumulative_variance"] * 100,
        marker="o",
        markersize=4,
        linewidth=2,
        color="#0d9488",
        label="Cumulative Explained Variance (%)",
    )
    plt.axhline(95.0, linestyle="--", color="#e11d48", label=f"95% Variance ({n_95} components)")
    plt.axhline(85.0, linestyle=":", color="#f59e0b", label=f"85% Variance ({n_85} components)")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance (%)")
    plt.title(f"PCA Scree / Cumulative Variance ({X_train.shape[1]} -> {n_95} components for 95%)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(reports_dir / "pca_scree_plot.png", dpi=150)
    plt.close()

    # 2D & 3D PCA projection on holdout test set
    X_test_pca = pca_full.transform(X_test_std)
    pca_proj = pd.DataFrame(
        {
            "PC1": X_test_pca[:, 0],
            "PC2": X_test_pca[:, 1],
            "PC3": X_test_pca[:, 2],
            "Transaction_Amount": test_df["Transaction_Amount"].values,
            "Fraud_Label": y_test,
            "Fraud_Type": test_df["Fraud_Type"].values,
        }
    )
    # Keep all frauds + 1850 genuine for crisp visualization
    frauds_proj = pca_proj[pca_proj["Fraud_Label"] == 1]
    gen_proj = pca_proj[pca_proj["Fraud_Label"] == 0].sample(
        n=min(1850, int((pca_proj["Fraud_Label"] == 0).sum())), random_state=RANDOM_SEED
    )
    proj_sample = pd.concat([frauds_proj, gen_proj], ignore_index=True)
    proj_sample.to_csv(reports_dir / "pca_2d_sample.csv", index=False)

    plt.figure(figsize=(8.5, 6))
    sns.scatterplot(
        data=proj_sample,
        x="PC1",
        y="PC2",
        hue="Fraud_Type",
        alpha=0.72,
        s=32,
    )
    plt.title("PCA 2D Projection (1% Holdout Test Set: Genuine vs. Fraud Scenarios)")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(reports_dir / "pca_2d_projection.png", dpi=150)
    plt.close()

    # 6. Empirical Dimensionality Reduction Ablation on 1% Holdout Test Set
    non_redundant_cols: List[str] = fs_df[~fs_df["redundant_corr_gt_0_90"]]["feature"].tolist()
    top20_cols = non_redundant_cols[:20]

    neg_count = int((y_train == 0).sum())
    pos_count = max(1, int((y_train == 1).sum()))
    spw = neg_count / pos_count

    def _eval_subset(name: str, Xtr: pd.DataFrame, Xva: pd.DataFrame, Xte: pd.DataFrame) -> Dict[str, Any]:
        clf = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            scale_pos_weight=spw,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(Xtr, y_train)
        val_p = clf.predict_proba(Xva)[:, 1]
        thresh = find_optimal_threshold(y_val, val_p, beta=1.0)
        test_p = clf.predict_proba(Xte)[:, 1]
        test_pred = (test_p >= thresh).astype(int)
        return {
            "feature_set": name,
            "n_dimensions": int(Xtr.shape[1]),
            "test_pr_auc": round(float(average_precision_score(y_test, test_p)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, test_p)), 4),
            "test_f1": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
        }

    pca_cols = [f"PC{i}" for i in range(1, n_95 + 1)]
    X_train_pca_95 = pd.DataFrame(pca_full.transform(X_train_std)[:, :n_95], columns=pca_cols)
    X_val_pca_95 = pd.DataFrame(pca_full.transform(X_val_std)[:, :n_95], columns=pca_cols)
    X_test_pca_95 = pd.DataFrame(X_test_pca[:, :n_95], columns=pca_cols)

    ablation_rows = [
        _eval_subset(f"All Features ({X_train.shape[1]})", X_train, X_val, X_test),
        _eval_subset("Selected Top-20 Non-Redundant (MI + Corr Pruned)", X_train[top20_cols], X_val[top20_cols], X_test[top20_cols]),
        _eval_subset(f"PCA 95% Variance ({n_95} PCs)", X_train_pca_95, X_val_pca_95, X_test_pca_95),
    ]
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(reports_dir / "dimensionality_ablation.csv", index=False)

    summary = {
        "total_features": int(X_train.shape[1]),
        "zero_variance_features": zero_var_features,
        "high_correlation_pairs_count": len(high_corr_pairs),
        "pca_components_85pct": n_85,
        "pca_components_90pct": n_90,
        "pca_components_95pct": n_95,
        "ablation": ablation_rows,
    }
    with open(reports_dir / "review2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_all_review2_analysis(
    train_csv: Path = DATA_DIR / f"{TRAIN_DATASET_NAME}.csv",
    test_csv: Path = DATA_DIR / f"{TEST_DATASET_NAME}.csv",
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, Any]:
    """Execute full Review 2 data science workflow and persist all artifacts."""
    train_full_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    train_df, val_df = chronological_split(train_full_df, val_fraction=0.20)

    print("1/4 Running Exploratory Data Analysis (EDA)...")
    eda_summary = run_eda(train_full_df, reports_dir=reports_dir)

    print("2/4 Running Data Cleansing, Imputation & Outlier Audit...")
    cleansing_summary = run_cleansing_and_outlier_audit(train_full_df, reports_dir=reports_dir)

    print("3/4 Running Feature Transformation & Scaling Audit...")
    run_transformation_and_scaling_audit(train_df, val_df, reports_dir=reports_dir)

    print("4/4 Running Statistical Feature Selection & PCA Dimensionality Reduction...")
    fs_pca_summary = run_feature_selection_and_pca(train_df, val_df, test_df, reports_dir=reports_dir)

    print("\nReview 2 Pipeline Complete:")
    print(f"  Total Features: {fs_pca_summary['total_features']} -> Top-20 Selected & {fs_pca_summary['pca_components_95pct']} PCA components (95% variance)")
    for row in fs_pca_summary["ablation"]:
        print(f"  {row['feature_set']}: PR-AUC={row['test_pr_auc']:.4f} | ROC-AUC={row['test_roc_auc']:.4f} | F1={row['test_f1']:.4f}")

    return {
        "eda": eda_summary,
        "cleansing": cleansing_summary,
        "feature_selection_and_pca": fs_pca_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Review 2 EDA, Cleansing, Scaling, Feature Selection & PCA.")
    parser.add_argument("--train-csv", type=Path, default=DATA_DIR / f"{TRAIN_DATASET_NAME}.csv")
    parser.add_argument("--test-csv", type=Path, default=DATA_DIR / f"{TEST_DATASET_NAME}.csv")
    args = parser.parse_args()
    run_all_review2_analysis(train_csv=args.train_csv, test_csv=args.test_csv)


if __name__ == "__main__":
    main()
