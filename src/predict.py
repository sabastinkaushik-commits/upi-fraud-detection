"""Real-time and batch inference helper for UPI Fraud Detection."""

from __future__ import annotations

from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.features import FeaturePipeline


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.80:
        return "CRITICAL"
    if prob >= 0.50:
        return "HIGH"
    if prob >= 0.25:
        return "MEDIUM"
    return "LOW"


def explain_risk_factors(row: Dict[str, Any]) -> List[str]:
    """Return human-readable risk signals observed on a transaction."""
    reasons: List[str] = []
    if int(row.get("Is_New_Device", 0)) == 1:
        reasons.append("New unrecognized device")
    if int(row.get("Is_New_Location", 0)) == 1 or float(row.get("Distance_From_Previous_Transaction", 0)) > 100:
        reasons.append(
            f"Unusual location ({row.get('Distance_From_Previous_Transaction', 0):.0f} km from previous txn)"
        )
    if int(row.get("Is_VPN_Used", 0)) == 1 or int(row.get("IP_Location_Mismatch", 0)) == 1:
        reasons.append("VPN or IP-location mismatch detected")
    if int(row.get("Failed_PIN_Attempts", 0)) >= 1:
        reasons.append(f"{int(row.get('Failed_PIN_Attempts', 0))} failed PIN attempt(s)")
    if float(row.get("Amount_Deviation", 0)) >= 3.0:
        reasons.append(f"High amount deviation ({row.get('Amount_Deviation', 0):.1f}x above usual)")
    if int(row.get("Transactions_Last_1_Hour", 0)) >= 3:
        reasons.append(f"Rapid velocity ({int(row.get('Transactions_Last_1_Hour', 0))} txns in last 1h)")
    if int(row.get("High_Risk_Receiver", 0)) == 1:
        reasons.append("High-risk beneficiary fan-in detected")
    if int(row.get("Is_New_Beneficiary", 0)) == 1:
        reasons.append("First-time beneficiary")
    if int(row.get("Unusual_Transaction_Time", 0)) == 1:
        reasons.append("Late-night / unusual transaction hour")
    return reasons or ["Normal behavioural profile"]


class UPIFraudPredictor:
    """Loads saved FeaturePipeline and trained model to score UPI transactions."""

    def __init__(self, model_path=None, pipeline_path=None, threshold: float = 0.50):
        self.pipeline: FeaturePipeline = joblib.load(
            pipeline_path or (MODELS_DIR / "feature_pipeline.joblib")
        )
        self.model = joblib.load(model_path or (MODELS_DIR / "best_model.joblib"))
        self.threshold = threshold

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.pipeline.transform(df)
        probs = self.model.predict_proba(X)[:, 1]
        preds = (probs >= self.threshold).astype(int)
        out = df.copy()
        out["Fraud_Probability"] = np.round(probs, 4)
        out["Predicted_Fraud"] = preds
        out["Risk_Tier"] = [assign_risk_tier(float(p)) for p in probs]
        return out

    def score_single(self, txn: Dict[str, Any]) -> Dict[str, Any]:
        df = pd.DataFrame([txn])
        X = self.pipeline.transform(df)
        prob = float(self.model.predict_proba(X)[0, 1])
        return {
            "fraud_probability": round(prob, 4),
            "is_fraud_alert": int(prob >= self.threshold),
            "risk_tier": assign_risk_tier(prob),
            "risk_factors": explain_risk_factors(txn),
        }
