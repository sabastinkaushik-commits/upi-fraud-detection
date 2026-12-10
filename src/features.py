"""Data cleansing, imputation, transformation, scaling, and leakage-prevention pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DERIVED_TIME_FEATURES,
    ENGINEERED_MODEL_FEATURES,
    EXCLUDED_COLUMNS,
    RAW_MODEL_FEATURES,
)

MODEL_FEATURES: List[str] = (
    RAW_MODEL_FEATURES + ENGINEERED_MODEL_FEATURES + DERIVED_TIME_FEATURES
)

BASE_NUMERIC_FEATURES: List[str] = [
    c for c in (RAW_MODEL_FEATURES + ENGINEERED_MODEL_FEATURES) if c not in CATEGORICAL_FEATURES
]

NON_NEGATIVE_NUMERIC_FEATURES: List[str] = [
    "Transaction_Amount",
    "Failed_PIN_Attempts",
    "Account_Age_Days",
    "Previous_Transaction_Count",
    "Average_Transaction_Amount",
    "Last_Transaction_Gap",
    "Transactions_Last_1_Hour",
    "Transactions_Last_24_Hours",
    "Distance_From_Previous_Transaction",
    "Receiver_Transaction_Count",
    "Receiver_Unique_Senders",
]

_CANONICAL_TXN_TYPES = {
    "p2p": "P2P",
    "p2m": "P2M",
    "billpay": "BillPay",
    "bill_pay": "BillPay",
    "collect": "Collect",
}

_CANONICAL_STATUSES = {
    "success": "Success",
    "failed": "Failed",
    "pending": "Pending",
}

_CANONICAL_DEVICE_TYPES = {
    "android": "Android",
    "ios": "iOS",
    "web": "Web",
}

_CANONICAL_AUTH = {
    "upi pin": "UPI PIN",
    "upi_pin": "UPI PIN",
    "biometric": "Biometric",
    "autopay": "AutoPay",
}

_NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan", "?"}


def clean_raw_dataframe(
    df: pd.DataFrame, deduplicate: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Standardize formats, flag invalid values as NaN for imputation, and optionally deduplicate."""
    out = df.copy()
    initial_rows = int(len(out))
    missing_before = int(out.isna().sum().sum())

    # 1. Strip whitespace and normalize placeholder null strings
    obj_cols = out.select_dtypes(include=["object", "string"]).columns.tolist()
    format_fixes = 0
    for col in obj_cols:
        series = out[col].astype("string").str.strip()
        lower = series.str.lower()
        is_null_tok = lower.isin(_NULL_TOKENS)
        if is_null_tok.any():
            format_fixes += int(is_null_tok.sum())
            series = series.mask(is_null_tok, pd.NA)
        out[col] = series

    # 2. Canonicalize key categorical domains
    canonical_maps = [
        ("Transaction_Type", _CANONICAL_TXN_TYPES),
        ("Transaction_Status", _CANONICAL_STATUSES),
        ("Device_Type", _CANONICAL_DEVICE_TYPES),
        ("Authentication_Method", _CANONICAL_AUTH),
    ]
    for col, mapping in canonical_maps:
        if col in out.columns:
            raw_vals = out[col].astype("string")
            mapped = raw_vals.str.lower().map(mapping)
            # Keep original stripped string if not in mapping, else canonical form
            updated = mapped.where(mapped.notna(), raw_vals)
            format_fixes += int((updated.fillna("") != raw_vals.fillna("")).sum())
            out[col] = updated

    # 3. Coerce numeric features & invalidate impossible negative values
    invalid_negatives = 0
    for col in BASE_NUMERIC_FEATURES:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            if col in NON_NEGATIVE_NUMERIC_FEATURES:
                neg_mask = out[col] < 0
                if neg_mask.any():
                    invalid_negatives += int(neg_mask.sum())
                    out.loc[neg_mask, col] = np.nan

    # 4. Deduplicate exact rows and duplicate Transaction_IDs
    exact_dups = 0
    id_dups = 0
    if deduplicate:
        before_exact = len(out)
        out = out.drop_duplicates().reset_index(drop=True)
        exact_dups = int(before_exact - len(out))
        if "Transaction_ID" in out.columns:
            before_id = len(out)
            out = out.drop_duplicates(subset=["Transaction_ID"], keep="first").reset_index(drop=True)
            id_dups = int(before_id - len(out))

    stats = {
        "initial_rows": initial_rows,
        "final_rows": int(len(out)),
        "exact_duplicates_removed": exact_dups,
        "duplicate_ids_removed": id_dups,
        "missing_cells_before_imputation": int(out.isna().sum().sum()),
        "raw_missing_cells_detected": missing_before,
        "format_standardizations": format_fixes,
        "invalid_negative_values_nulled": invalid_negatives,
    }
    return out, stats


@dataclass
class FeaturePipeline:
    """Fits imputers, encoders, and scalers on training data only and transforms safely."""

    num_imputer: SimpleImputer | None = None
    cat_imputer: SimpleImputer | None = None
    encoder: OrdinalEncoder | None = None
    robust_scaler: RobustScaler | None = None
    standard_scaler: StandardScaler | None = None
    feature_names: List[str] | None = None

    def _extract_engineered_and_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        dt = pd.to_datetime(
            out["Transaction_Date"].astype(str) + " " + out["Transaction_Time"].astype(str),
            errors="coerce",
        )
        hour = dt.dt.hour.fillna(12).astype(int)
        out["Transaction_Hour"] = hour
        out["Hour_Sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        out["Hour_Cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        out["Transaction_DayOfWeek"] = dt.dt.day_of_week.fillna(0).astype(int)
        out["Is_Weekend"] = (out["Transaction_DayOfWeek"] >= 5).astype(int)

        # Skewness-reducing mathematical log1p transforms
        amt = np.maximum(pd.to_numeric(out["Transaction_Amount"], errors="coerce").fillna(0.0), 0.0)
        dist = np.maximum(
            pd.to_numeric(out["Distance_From_Previous_Transaction"], errors="coerce").fillna(0.0),
            0.0,
        )
        gap = np.maximum(pd.to_numeric(out["Last_Transaction_Gap"], errors="coerce").fillna(0.0), 0.0)

        out["Log_Transaction_Amount"] = np.log1p(amt)
        out["Log_Distance_From_Prev"] = np.log1p(dist)
        out["Log_Last_Txn_Gap"] = np.log1p(gap)

        # Leak-free domain interaction features
        rcv_cnt = np.maximum(
            pd.to_numeric(out["Receiver_Transaction_Count"], errors="coerce").fillna(0.0), 1.0
        )
        rcv_uniq = pd.to_numeric(out["Receiver_Unique_Senders"], errors="coerce").fillna(0.0)
        out["Receiver_Unique_Ratio"] = rcv_uniq / rcv_cnt

        avg_amt = np.maximum(
            pd.to_numeric(out["Average_Transaction_Amount"], errors="coerce").fillna(1.0), 1.0
        )
        out["Amount_To_Avg_Ratio"] = amt / avg_amt

        is_new_ben = pd.to_numeric(out["Is_New_Beneficiary"], errors="coerce").fillna(0.0)
        out["New_Beneficiary_Amount_Risk"] = is_new_ben * out["Log_Transaction_Amount"]

        out["Security_Risk_Score"] = (
            pd.to_numeric(out["Is_New_Device"], errors="coerce").fillna(0.0)
            + pd.to_numeric(out["Is_New_Location"], errors="coerce").fillna(0.0)
            + pd.to_numeric(out["Is_VPN_Used"], errors="coerce").fillna(0.0)
            + pd.to_numeric(out["IP_Location_Mismatch"], errors="coerce").fillna(0.0)
            + np.minimum(pd.to_numeric(out["Failed_PIN_Attempts"], errors="coerce").fillna(0.0), 3.0)
        )
        return out

    def _assert_no_leakage(self, columns: List[str]) -> None:
        leaked = set(columns).intersection(set(EXCLUDED_COLUMNS))
        if leaked:
            raise ValueError(f"Data leakage detected! Excluded columns in features: {leaked}")

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Clean, impute, transform, encode, and fit scalers on training data only."""
        cleaned, _ = clean_raw_dataframe(df, deduplicate=True)
        self._assert_no_leakage(MODEL_FEATURES)

        # Fit imputers strictly on training base columns BEFORE deriving log/ratio features
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")

        cleaned[BASE_NUMERIC_FEATURES] = self.num_imputer.fit_transform(
            cleaned[BASE_NUMERIC_FEATURES]
        )
        cleaned[CATEGORICAL_FEATURES] = self.cat_imputer.fit_transform(
            cleaned[CATEGORICAL_FEATURES].astype(object)
        )

        enriched = self._extract_engineered_and_time_features(cleaned)
        X = enriched[MODEL_FEATURES].copy()

        self.encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        X[CATEGORICAL_FEATURES] = self.encoder.fit_transform(
            X[CATEGORICAL_FEATURES].astype(str)
        )
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

        self.feature_names = list(X.columns)

        # Fit scalers on training matrix for linear / distance / PCA workflows
        self.robust_scaler = RobustScaler()
        self.robust_scaler.fit(X)
        self.standard_scaler = StandardScaler()
        self.standard_scaler.fit(X)

        y = cleaned["Fraud_Label"].astype(int)
        return X, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean, impute, transform, and encode validation/test/inference data safely."""
        if (
            self.encoder is None
            or self.feature_names is None
            or self.num_imputer is None
            or self.cat_imputer is None
        ):
            raise RuntimeError("FeaturePipeline must be fitted before calling transform().")

        cleaned, _ = clean_raw_dataframe(df, deduplicate=False)
        self._assert_no_leakage(self.feature_names)

        cleaned[BASE_NUMERIC_FEATURES] = self.num_imputer.transform(
            cleaned[BASE_NUMERIC_FEATURES]
        )
        cleaned[CATEGORICAL_FEATURES] = self.cat_imputer.transform(
            cleaned[CATEGORICAL_FEATURES].astype(object)
        )

        enriched = self._extract_engineered_and_time_features(cleaned)
        X = enriched[self.feature_names].copy()
        X[CATEGORICAL_FEATURES] = self.encoder.transform(
            X[CATEGORICAL_FEATURES].astype(str)
        )
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)
        return X

    def transform_scaled(self, df: pd.DataFrame, method: str = "standard") -> pd.DataFrame:
        """Return scaled feature matrix using fitted StandardScaler or RobustScaler."""
        X = self.transform(df)
        if method == "robust":
            if self.robust_scaler is None:
                raise RuntimeError("RobustScaler is not fitted.")
            arr = self.robust_scaler.transform(X)
        elif method == "standard":
            if self.standard_scaler is None:
                raise RuntimeError("StandardScaler is not fitted.")
            arr = self.standard_scaler.transform(X)
        else:
            raise ValueError(f"Unsupported scaling method: {method}")
        return pd.DataFrame(arr, columns=X.columns, index=X.index)
