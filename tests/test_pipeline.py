"""Automated tests for schema integrity, leakage prevention, and model inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ALL_COLUMNS, EXCLUDED_COLUMNS, MODELS_DIR
from src.data_generator import generate_upi_dataset
from src.features import FeaturePipeline, MODEL_FEATURES, clean_raw_dataframe
from src.predict import UPIFraudPredictor


def test_dataset_schema_and_fraud_rate():
    df = generate_upi_dataset(n_transactions=2000, fraud_rate=0.05, seed=123)
    assert list(df.columns) == ALL_COLUMNS
    assert len(df.columns) == 38
    assert len(df) == 2000
    assert df["Fraud_Label"].sum() == 100
    assert not df.isna().any().any()


def test_chronological_ordering_and_zero_target_leakage():
    df = generate_upi_dataset(n_transactions=1500, fraud_rate=0.05, seed=7)
    timestamps = pd.to_datetime(df["Transaction_Date"] + " " + df["Transaction_Time"])
    assert timestamps.is_monotonic_increasing

    # First transaction for any sender must have Previous_Transaction_Count == 0
    first_txns = df.groupby("Sender_ID", sort=False).first()
    assert (first_txns["Previous_Transaction_Count"] == 0).all()
    assert (first_txns["Distance_From_Previous_Transaction"] == 0.0).all()

    # Model feature matrix must never contain identifiers or targets
    assert set(MODEL_FEATURES).isdisjoint(set(EXCLUDED_COLUMNS))

    pipe = FeaturePipeline()
    X, y = pipe.fit_transform(df)
    assert len(X) == len(y) == 1500
    assert "Fraud_Label" not in X.columns
    assert "Fraud_Type" not in X.columns
    assert "Transaction_ID" not in X.columns


def test_saved_predictor_smoke():
    if not (MODELS_DIR / "best_model.joblib").exists():
        return
    predictor = UPIFraudPredictor(threshold=0.7163)
    sample = generate_upi_dataset(n_transactions=50, fraud_rate=0.1, seed=99)
    scored = predictor.predict_df(sample)
    assert "Fraud_Probability" in scored.columns
    assert "Predicted_Fraud" in scored.columns
    assert "Risk_Tier" in scored.columns
    assert (scored["Fraud_Probability"] >= 0.0).all()
    assert (scored["Fraud_Probability"] <= 1.0).all()


def test_fastapi_endpoints():
    if not (MODELS_DIR / "best_model.joblib").exists():
        return
    from api import (
        BatchRequest,
        TransactionRequest,
        health,
        model_info,
        predict,
        predict_batch,
    )

    assert health() == {"status": "ok"}
    info = model_info()
    assert info["best_model"] in {"LightGBM", "XGBoost", "CatBoost"}

    suspicious_req = TransactionRequest(
        Transaction_ID="TXN_TEST_ATO",
        Transaction_Amount=45000.0,
        Average_Transaction_Amount=750.0,
        Is_New_Device=1,
        Is_New_Location=1,
        Is_VPN_Used=1,
        IP_Location_Mismatch=1,
        Failed_PIN_Attempts=3,
        Is_New_Beneficiary=1,
        Transactions_Last_1_Hour=6,
        Transactions_Last_24_Hours=10,
        Distance_From_Previous_Transaction=1200.0,
        High_Risk_Receiver=1,
        Receiver_Transaction_Count=12,
        Receiver_Unique_Senders=11,
    )
    res = predict(suspicious_req)
    assert res.transaction_id == "TXN_TEST_ATO"
    assert 0.0 <= res.fraud_probability <= 1.0
    assert res.is_fraud_alert == 1
    assert res.risk_tier in {"HIGH", "CRITICAL"}

    genuine_req = TransactionRequest(
        Transaction_ID="TXN_TEST_OK",
        Transaction_Time="14:30:00",
        Transaction_Amount=420.0,
        Average_Transaction_Amount=500.0,
    )
    batch_res = predict_batch(BatchRequest(transactions=[suspicious_req, genuine_req]))
    assert batch_res["count"] == 2
    assert batch_res["predictions"][1]["is_fraud_alert"] == 0


def test_cleansing_imputation_and_scaling():
    df = generate_upi_dataset(n_transactions=200, fraud_rate=0.05, seed=55)
    dirty = pd.concat([df, df.iloc[:3]], ignore_index=True)
    dirty.loc[0, "Transaction_Amount"] = np.nan
    dirty.loc[1, "Transaction_Amount"] = -150.0
    dirty.loc[2, "Transaction_Type"] = "  p2p "
    dirty.loc[3, "Device_Type"] = "NA"

    cleaned, stats = clean_raw_dataframe(dirty, deduplicate=True)
    assert stats["exact_duplicates_removed"] + stats["duplicate_ids_removed"] == 3
    assert len(cleaned) == 200
    assert cleaned.loc[2, "Transaction_Type"] == "P2P"

    pipe = FeaturePipeline()
    X, y = pipe.fit_transform(dirty)
    assert len(X) == len(y) == 200
    assert not X.isna().any().any()
    assert "Log_Transaction_Amount" in X.columns
    assert "Hour_Sin" in X.columns

    X_std = pipe.transform_scaled(dirty.iloc[:50], method="standard")
    X_rob = pipe.transform_scaled(dirty.iloc[:50], method="robust")
    assert X_std.shape == (50, len(MODEL_FEATURES))
    assert X_rob.shape == (50, len(MODEL_FEATURES))


