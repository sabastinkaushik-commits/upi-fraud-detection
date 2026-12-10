"""FastAPI inference service for real-time UPI Fraud Detection."""

from __future__ import annotations

from functools import lru_cache
import json
from typing import List, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import REPORTS_DIR
from src.predict import UPIFraudPredictor

app = FastAPI(
    title="UPI Fraud Detection API",
    description="Real-time scoring service using the trained LightGBM/XGBoost/CatBoost champion model.",
    version="1.0.0",
)


class TransactionRequest(BaseModel):
    Transaction_ID: str = "TXN_API_001"
    Transaction_Date: str = "2026-10-15"
    Transaction_Time: str = "02:15:00"
    Sender_ID: str = "SND10001"
    Receiver_ID: str = "RCV90001"
    Transaction_Amount: float = Field(..., gt=0)
    Transaction_Type: Literal["P2P", "P2M", "BillPay", "Collect"] = "P2P"
    Transaction_Status: Literal["Success", "Failed", "Pending"] = "Success"
    Sender_State: str = "Maharashtra"
    Sender_City: str = "Mumbai"
    Receiver_State: str = "Karnataka"
    Receiver_City: str = "Bengaluru"
    IP_Address: str = "103.21.44.12"
    Is_New_Location: int = Field(0, ge=0, le=1)
    IP_Location_Mismatch: int = Field(0, ge=0, le=1)
    Device_ID: str = "DEV100001"
    Device_Type: Literal["Android", "iOS", "Web"] = "Android"
    OS_Type: str = "Android 14"
    Is_New_Device: int = Field(0, ge=0, le=1)
    Is_VPN_Used: int = Field(0, ge=0, le=1)
    Authentication_Method: Literal["UPI PIN", "Biometric", "AutoPay"] = "UPI PIN"
    Failed_PIN_Attempts: int = Field(0, ge=0, le=10)
    Account_Age_Days: int = Field(365, ge=1)
    Previous_Transaction_Count: int = Field(25, ge=0)
    Average_Transaction_Amount: float = Field(1000.0, gt=0)
    Last_Transaction_Gap: float = Field(180.0, ge=0)
    Transactions_Last_1_Hour: int = Field(0, ge=0)
    Transactions_Last_24_Hours: int = Field(1, ge=0)
    Is_New_Beneficiary: int = Field(0, ge=0, le=1)
    Amount_Deviation: float | None = None
    Transaction_Velocity: float | None = None
    Distance_From_Previous_Transaction: float = Field(0.0, ge=0)
    Unusual_Transaction_Time: int | None = Field(None, ge=0, le=1)
    Receiver_Transaction_Count: int = Field(5, ge=0)
    Receiver_Unique_Senders: int = Field(2, ge=0)
    High_Risk_Receiver: int = Field(0, ge=0, le=1)


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud_alert: int
    risk_tier: str
    risk_factors: List[str]


class BatchRequest(BaseModel):
    transactions: List[TransactionRequest]


@lru_cache(maxsize=1)
def get_predictor() -> UPIFraudPredictor:
    threshold = 0.50
    metrics_path = REPORTS_DIR / "metrics_summary.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            threshold = float(json.load(f).get("best_threshold", 0.50))
    return UPIFraudPredictor(threshold=threshold)


def _enrich_defaults(payload: dict) -> dict:
    if payload.get("Amount_Deviation") is None:
        avg = max(float(payload["Average_Transaction_Amount"]), 100.0)
        payload["Amount_Deviation"] = round((float(payload["Transaction_Amount"]) - avg) / avg, 3)
    if payload.get("Transaction_Velocity") is None:
        payload["Transaction_Velocity"] = round(
            float(payload["Transactions_Last_1_Hour"]) + (float(payload["Transactions_Last_24_Hours"]) / 24.0),
            3,
        )
    if payload.get("Unusual_Transaction_Time") is None:
        hour = int(str(payload["Transaction_Time"]).split(":")[0])
        payload["Unusual_Transaction_Time"] = 1 if hour < 5 else 0
    return payload


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    metrics_path = REPORTS_DIR / "metrics_summary.json"
    if not metrics_path.exists():
        return {"status": "untrained"}
    with open(metrics_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return {
        "best_model": summary["best_model"],
        "best_threshold": summary["best_threshold"],
        "n_model_features": summary["n_model_features"],
        "holdout_1pct_metrics": summary["models"][summary["best_model"]]["test_1pct"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: TransactionRequest):
    payload = _enrich_defaults(txn.model_dump())
    result = get_predictor().score_single(payload)
    return PredictionResponse(transaction_id=payload["Transaction_ID"], **result)


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    predictor = get_predictor()
    results = []
    for item in req.transactions:
        payload = _enrich_defaults(item.model_dump())
        res = predictor.score_single(payload)
        results.append({"transaction_id": payload["Transaction_ID"], **res})
    return {"count": len(results), "predictions": results}
