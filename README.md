# UPI Fraud Detection — End-to-End Machine Learning Project

A production-structured **UPI Fraud Detection** project built around a realistic, scenario-driven **38-column synthetic UPI transaction dataset** and evaluated with **LightGBM**, **XGBoost**, and **CatBoost** under strict zero-leakage guarantees.

## Key Design Principles
1. **Scenario-Based Chronological Simulation (`src/data_generator.py`)**:
   - **Normal Transactions**: Typical user spending, known devices, familiar beneficiaries, daytime/evening hours (with realistic noise like occasional travel or large purchases).
   - **Account Takeover**: New device, distant city, VPN/IP mismatch, failed PIN attempts, high amount deviation.
   - **Rapid Drain**: High-velocity bursts within minutes targeting multiple beneficiaries.
   - **Suspicious Beneficiary**: Mule accounts attracting high fan-in from many unique senders.
   - **Phishing / Impersonation**: Social-engineering transfers from the user's *own* device/location, often via `Collect` or `P2P` with high amount deviation.
2. **38 Columns Across 6 Categories**:
   - **Basic Transaction Details (8)**: `Transaction_ID`, `Transaction_Date`, `Transaction_Time`, `Sender_ID`, `Receiver_ID`, `Transaction_Amount`, `Transaction_Type`, `Transaction_Status`
   - **Location Details (7)**: `Sender_State`, `Sender_City`, `Receiver_State`, `Receiver_City`, `IP_Address`, `Is_New_Location`, `IP_Location_Mismatch`
   - **Device & Security (7)**: `Device_ID`, `Device_Type`, `OS_Type`, `Is_New_Device`, `Is_VPN_Used`, `Authentication_Method`, `Failed_PIN_Attempts`
   - **User Behaviour (7)**: `Account_Age_Days`, `Previous_Transaction_Count`, `Average_Transaction_Amount`, `Last_Transaction_Gap`, `Transactions_Last_1_Hour`, `Transactions_Last_24_Hours`, `Is_New_Beneficiary`
   - **Advanced Fraud Features (7)**: `Amount_Deviation`, `Transaction_Velocity`, `Distance_From_Previous_Transaction`, `Unusual_Transaction_Time`, `Receiver_Transaction_Count`, `Receiver_Unique_Senders`, `High_Risk_Receiver`
   - **Targets (2)**: `Fraud_Label`, `Fraud_Type`
3. **Zero Data Leakage (`src/features.py`, `src/train.py`)**:
   - Rolling features are computed strictly from prior transactions (`t' < t`).
   - Train/validation uses a **chronological 80/20 split** (not random shuffle).
   - Model evaluation includes a separate **15,000-row 1% fraud imbalanced holdout test set**.
   - Identifiers (`Transaction_ID`, `Sender_ID`, `Receiver_ID`, `Device_ID`, `IP_Address`) and target columns (`Fraud_Label`, `Fraud_Type`) are strictly excluded from `X`.

## Quickstart

Activate the virtual environment and run the full pipeline:

```powershell
cd C:\Users\kaushik\.gemini\antigravity\scratch\upi-fraud-detection
.\.venv\Scripts\Activate.ps1

# 1. Generate datasets (50k 5% CSV+Excel & 15k 1% holdout CSV)
python -m src.data_generator

# 2. Run Review 2 Core Data Science Pipeline (EDA, Cleansing, Scaling, MI/ANOVA/Chi2, PCA)
python -m src.data_science_pipeline

# 3. Train & compare LightGBM, XGBoost, and CatBoost + generate SHAP & evaluation plots
python -m src.train

# 4. Run unit tests
pytest -q

# 5. Launch interactive Streamlit dashboard
streamlit run app.py

# 6. Launch FastAPI real-time scoring service
uvicorn api:app --host 127.0.0.1 --port 8000
```
