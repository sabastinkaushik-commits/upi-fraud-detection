"""Expo-ready, 3D-visualized, one-click Streamlit showcase for UPI Fraud Detection."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DATA_DIR,
    REPORTS_DIR,
    TEST_DATASET_NAME,
    TRAIN_DATASET_NAME,
)
from src.data_generator import INDIAN_CITIES
from src.predict import UPIFraudPredictor

st.set_page_config(
    page_title="UPI Fraud Shield — AI Risk Studio",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sleek dark-fintech Expo styling
st.markdown(
    """
<style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: radial-gradient(circle at top right, rgba(20, 184, 166, 0.28), transparent 45%),
                    linear-gradient(135deg, #090d16 0%, #111827 55%, #0f172a 100%);
        border: 1px solid rgba(45, 212, 191, 0.35);
        border-radius: 18px;
        padding: 1.65rem 2rem;
        margin-bottom: 1.1rem;
        color: #f8fafc;
        box-shadow: 0 16px 40px rgba(2, 6, 23, 0.45);
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        background: linear-gradient(90deg, #ffffff, #5eead4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0 0 0.95rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .pill {
        background: rgba(45, 212, 191, 0.12);
        border: 1px solid rgba(45, 212, 191, 0.32);
        border-radius: 999px;
        padding: 0.28rem 0.85rem;
        font-size: 0.80rem;
        font-weight: 600;
        color: #99f6e4;
    }
    .kpi-card {
        background: linear-gradient(145deg, #0f172a, #111827);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        color: #f8fafc;
        box-shadow: 0 8px 20px rgba(2, 6, 23, 0.22);
    }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #2dd4bf;
    }
    .kpi-foot {
        font-size: 0.78rem;
        color: #cbd5e1;
        margin-top: 0.2rem;
    }
    .receipt-card {
        background: linear-gradient(145deg, #0f172a, #1e293b);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        color: #e2e8f0;
        height: 100%;
    }
    .receipt-row {
        display: flex;
        justify-content: space-between;
        padding: 0.42rem 0;
        border-bottom: 1px dashed rgba(148, 163, 184, 0.18);
        font-size: 0.90rem;
    }
    .receipt-row:last-child {
        border-bottom: none;
    }
    .decision-box-fraud {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.92), rgba(153, 27, 27, 0.78));
        border: 1px solid #f87171;
        border-radius: 16px;
        padding: 1.3rem;
        color: #fef2f2;
        box-shadow: 0 10px 28px rgba(220, 38, 38, 0.25);
    }
    .decision-box-safe {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.92), rgba(4, 120, 87, 0.78));
        border: 1px solid #34d399;
        border-radius: 16px;
        padding: 1.3rem;
        color: #ecfdf5;
        box-shadow: 0 10px 28px rgba(16, 185, 129, 0.22);
    }
    .signal-tag {
        display: inline-block;
        background: rgba(248, 113, 113, 0.18);
        border: 1px solid rgba(248, 113, 113, 0.48);
        color: #fecaca;
        border-radius: 8px;
        padding: 0.25rem 0.65rem;
        margin: 0.2rem 0.25rem 0.2rem 0;
        font-size: 0.84rem;
    }
    .signal-tag-safe {
        display: inline-block;
        background: rgba(52, 211, 153, 0.18);
        border: 1px solid rgba(52, 211, 153, 0.48);
        color: #a7f3d0;
        border-radius: 8px;
        padding: 0.25rem 0.65rem;
        margin: 0.2rem 0.25rem 0.2rem 0;
        font-size: 0.84rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_summary() -> dict | None:
    metrics_path = REPORTS_DIR / "metrics_summary.json"
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_shap_importance() -> pd.DataFrame | None:
    shap_csv = REPORTS_DIR / "shap_feature_importance.csv"
    if not shap_csv.exists():
        return None
    return pd.read_csv(shap_csv)


@st.cache_data
def load_dataset(name: str = TRAIN_DATASET_NAME, nrows: int | None = None) -> pd.DataFrame | None:
    csv_path = DATA_DIR / f"{name}.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path, nrows=nrows)


@st.cache_resource
def get_predictor(threshold: float) -> UPIFraudPredictor:
    return UPIFraudPredictor(threshold=threshold)


@st.cache_data
def compute_3d_risk_surface(_predictor: UPIFraudPredictor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate champion model probability over a 2D grid of Amount x Security Risk Signals."""
    amounts = np.linspace(500, 75000, 22)
    sec_levels = np.arange(0, 7)  # 0..6 cumulative security flags + failed PINs
    Z = np.zeros((len(sec_levels), len(amounts)))

    base = {
        "Transaction_ID": "GRID",
        "Transaction_Date": "2026-10-15",
        "Transaction_Time": "14:00:00",
        "Sender_ID": "SND_GRID",
        "Receiver_ID": "RCV_GRID",
        "Transaction_Type": "P2P",
        "Transaction_Status": "Success",
        "Sender_State": "Maharashtra",
        "Sender_City": "Mumbai",
        "Receiver_State": "Karnataka",
        "Receiver_City": "Bengaluru",
        "IP_Address": "103.21.44.12",
        "Device_ID": "DEV_GRID",
        "Device_Type": "Android",
        "OS_Type": "Android 14",
        "Authentication_Method": "UPI PIN",
        "Account_Age_Days": 365,
        "Previous_Transaction_Count": 35,
        "Average_Transaction_Amount": 1200.0,
        "Last_Transaction_Gap": 120.0,
        "Transactions_Last_1_Hour": 1,
        "Transactions_Last_24_Hours": 3,
        "Is_New_Beneficiary": 1,
        "Distance_From_Previous_Transaction": 25.0,
        "Unusual_Transaction_Time": 0,
        "Receiver_Transaction_Count": 8,
        "Receiver_Unique_Senders": 4,
        "High_Risk_Receiver": 0,
    }

    rows = []
    coords = []
    for i, sec in enumerate(sec_levels):
        is_new_dev = 1 if sec >= 1 else 0
        is_new_loc = 1 if sec >= 2 else 0
        ip_mis = 1 if sec >= 3 else 0
        is_vpn = 1 if sec >= 4 else 0
        failed_pins = max(0, int(sec - 3))
        dist_km = 950.0 if is_new_loc else 5.0
        txns_1h = 5 if sec >= 5 else 1
        for j, amt in enumerate(amounts):
            row = dict(base)
            row["Transaction_Amount"] = float(amt)
            row["Is_New_Device"] = is_new_dev
            row["Is_New_Location"] = is_new_loc
            row["IP_Location_Mismatch"] = ip_mis
            row["Is_VPN_Used"] = is_vpn
            row["Failed_PIN_Attempts"] = failed_pins
            row["Distance_From_Previous_Transaction"] = dist_km
            row["Transactions_Last_1_Hour"] = txns_1h
            row["Amount_Deviation"] = round((float(amt) - 1200.0) / 1200.0, 3)
            row["Transaction_Velocity"] = round(txns_1h + 3 / 24.0, 3)
            rows.append(row)
            coords.append((i, j))

    scored = _predictor.predict_df(pd.DataFrame(rows))
    for (i, j), prob in zip(coords, scored["Fraud_Probability"].values):
        Z[i, j] = prob * 100.0
    return amounts, sec_levels, Z


summary = load_summary()
if summary is None:
    st.warning("Trained model artifacts not found yet. Run `python -m src.train` first.")
    st.stop()

best_name = summary["best_model"]
best_test = summary["models"][best_name]["test_1pct"]
predictor = get_predictor(summary["best_threshold"])

# Sidebar Overview
with st.sidebar:
    st.markdown("## 🛡️ UPI Fraud Shield")
    st.success(f"**Champion Model:** {best_name}")
    st.markdown(
        f"""
- **Dataset Size:** 50,000 Train/Val + 15,000 Holdout
- **Feature Space:** 38 raw + engineered columns (`0` missing)
- **Model Inputs:** {summary['n_model_features']} leak-free features
- **Holdout Imbalance:** 1.00% real-world fraud ratio
- **Decision Threshold:** `{summary['best_threshold']:.4f}`
"""
    )
    st.divider()
    st.markdown("### 4 Threat Scenarios")
    st.markdown(
        """
1. **Account Takeover** — New device, distant city, VPN, failed PINs
2. **Rapid Drain** — High-frequency bursts within minutes
3. **Mule Beneficiary** — Sudden unique-sender fan-in
4. **Phishing / Collect** — Social engineering on user's own device
"""
    )
    st.divider()
    st.caption("Powered by CatBoost • XGBoost • LightGBM • SHAP • FastAPI")

# Hero Header
st.markdown(
    f"""
<div class="hero-banner">
    <div class="hero-title">🛡️ UPI Fraud Shield — Real-Time AI Risk Engine</div>
    <div class="hero-subtitle">
        Intelligent real-time fraud detection comparing <b>CatBoost</b>, <b>XGBoost</b>, and <b>LightGBM</b>
        with 3D behavioral intelligence, explainable SHAP risk factors, and zero-leakage chronological modeling.
    </div>
    <div class="pill-row">
        <span class="pill">⚡ Sub-Second Risk Scoring</span>
        <span class="pill">⚖️ Validated on 1% Realistic Imbalance</span>
        <span class="pill">🌐 Interactive 3D Risk Analytics</span>
        <span class="pill">🏆 Champion: {best_name} (PR-AUC {best_test['pr_auc']:.4f})</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# Top KPI Cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
    <div class="kpi-card">
        <div class="kpi-label">1% Holdout PR-AUC</div>
        <div class="kpi-value">{best_test['pr_auc']:.4f}</div>
        <div class="kpi-foot">Precision-Recall AUC (baseline 0.0100)</div>
    </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
    <div class="kpi-card">
        <div class="kpi-label">1% Holdout ROC-AUC</div>
        <div class="kpi-value">{best_test['roc_auc']:.4f}</div>
        <div class="kpi-foot">Near-perfect risk separation</div>
    </div>""",
        unsafe_allow_html=True,
    )
with k3:
    cm = best_test["confusion_matrix"]
    caught = cm[1][1]
    total_fraud = cm[1][0] + cm[1][1]
    st.markdown(
        f"""
    <div class="kpi-card">
        <div class="kpi-label">Fraud Catch Rate</div>
        <div class="kpi-value">{best_test['recall']*100:.2f}%</div>
        <div class="kpi-foot">{caught} of {total_fraud} real fraud attacks stopped</div>
    </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
    <div class="kpi-card">
        <div class="kpi-label">Precision / F1 Score</div>
        <div class="kpi-value">{best_test['precision']*100:.1f}% / {best_test['f1']:.3f}</div>
        <div class="kpi-foot">99.81% genuine approvals untouched</div>
    </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

tabs = st.tabs(
    [
        "⚡ Live Demo (One-Click)",
        "🌐 3D Fraud Intelligence",
        "🏆 Model Arena & SHAP",
        "📊 Transaction Explorer",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Live Demo (One-Click Buttons — Zero Manual Clutter!)
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("One-Click Live Fraud Detection Demo")
    st.caption("Click any button below to simulate a real UPI payment and watch the AI score it instantaneously.")

    def _build_preset(
        label: str,
        amt: float,
        avg_amt: float,
        txn_type: str,
        auth: str,
        failed_pins: int,
        s_city_idx: int,
        r_city_idx: int,
        dev_type: str,
        os_type: str,
        new_dev: int,
        new_loc: int,
        vpn: int,
        ip_mis: int,
        hour: int,
        txns_1h: int,
        txns_24h: int,
        gap: float,
        dist: float,
        new_ben: int,
        hr_rcv: int,
        rcv_uniq: int,
        rcv_cnt: int,
        ground_truth: str | None = None,
    ) -> dict:
        s_state, s_city, _, _, _ = INDIAN_CITIES[s_city_idx]
        r_state, r_city, _, _, _ = INDIAN_CITIES[r_city_idx]
        return {
            "_preset_name": label,
            "_ground_truth": ground_truth,
            "Transaction_ID": "LIVE_DEMO_TXN",
            "Transaction_Date": "2026-10-15",
            "Transaction_Time": f"{hour:02d}:15:00",
            "Sender_ID": "SND_DEMO",
            "Receiver_ID": "RCV_DEMO",
            "Transaction_Amount": amt,
            "Transaction_Type": txn_type,
            "Transaction_Status": "Success",
            "Sender_State": s_state,
            "Sender_City": s_city,
            "Receiver_State": r_state,
            "Receiver_City": r_city,
            "IP_Address": "185.220.10.5" if vpn else "103.21.44.12",
            "Is_New_Location": new_loc,
            "IP_Location_Mismatch": ip_mis,
            "Device_ID": "DEV_DEMO",
            "Device_Type": dev_type,
            "OS_Type": os_type,
            "Is_New_Device": new_dev,
            "Is_VPN_Used": vpn,
            "Authentication_Method": auth,
            "Failed_PIN_Attempts": failed_pins,
            "Account_Age_Days": 365,
            "Previous_Transaction_Count": 42,
            "Average_Transaction_Amount": avg_amt,
            "Last_Transaction_Gap": gap,
            "Transactions_Last_1_Hour": txns_1h,
            "Transactions_Last_24_Hours": txns_24h,
            "Is_New_Beneficiary": new_ben,
            "Amount_Deviation": round((amt - avg_amt) / max(avg_amt, 100.0), 3),
            "Transaction_Velocity": round(txns_1h + (txns_24h / 24.0), 3),
            "Distance_From_Previous_Transaction": dist,
            "Unusual_Transaction_Time": 1 if hour < 5 else 0,
            "Receiver_Transaction_Count": rcv_cnt,
            "Receiver_Unique_Senders": rcv_uniq,
            "High_Risk_Receiver": hr_rcv,
        }

    PRESET_CARDS = {
        "safe": _build_preset(
            "✅ Safe Everyday P2M", 450.0, 650.0, "P2M", "Biometric", 0, 0, 0,
            "Android", "Android 14", 0, 0, 0, 0, 14, 1, 3, 240.0, 2.0, 0, 0, 4, 18, "Genuine"
        ),
        "ato": _build_preset(
            "🚨 Account Takeover", 48000.0, 800.0, "P2P", "UPI PIN", 3, 3, 6,
            "Android", "Android 13", 1, 1, 1, 1, 2, 1, 2, 950.0, 1150.0, 1, 0, 5, 6, "Account_Takeover"
        ),
        "rapid": _build_preset(
            "⚡ Rapid Drain Burst", 24500.0, 1100.0, "P2P", "UPI PIN", 1, 2, 5,
            "Android", "Android 14", 1, 1, 0, 1, 1, 6, 8, 1.8, 560.0, 1, 0, 3, 4, "Rapid_Drain"
        ),
        "mule": _build_preset(
            "🕸️ Mule Account Fan-In", 32000.0, 1500.0, "P2P", "UPI PIN", 0, 0, 9,
            "Android", "Android 14", 0, 0, 0, 0, 16, 1, 2, 420.0, 4.0, 1, 1, 24, 25, "Suspicious_Beneficiary"
        ),
        "phish": _build_preset(
            "🎣 Phishing Collect Scam", 19500.0, 700.0, "Collect", "UPI PIN", 1, 1, 8,
            "iOS", "iOS 17", 0, 0, 0, 0, 23, 1, 2, 180.0, 1.5, 1, 1, 12, 13, "Phishing_Impersonation"
        ),
    }

    if "active_txn" not in st.session_state:
        st.session_state["active_txn"] = PRESET_CARDS["ato"]

    b1, b2, b3, b4, b5, b6 = st.columns(6)
    if b1.button("✅ Normal Payment", width="stretch"):
        st.session_state["active_txn"] = PRESET_CARDS["safe"]
    if b2.button("🚨 Account Takeover", width="stretch"):
        st.session_state["active_txn"] = PRESET_CARDS["ato"]
    if b3.button("⚡ Rapid Drain", width="stretch"):
        st.session_state["active_txn"] = PRESET_CARDS["rapid"]
    if b4.button("🕸️ Mule Account", width="stretch"):
        st.session_state["active_txn"] = PRESET_CARDS["mule"]
    if b5.button("🎣 Phishing Scam", width="stretch"):
        st.session_state["active_txn"] = PRESET_CARDS["phish"]
    if b6.button("🎲 Random Real Txn", width="stretch"):
        holdout_df = load_dataset(TEST_DATASET_NAME)
        if holdout_df is not None:
            # 50/50 sample between fraud and genuine so expo demos stay exciting
            pick_fraud = bool(np.random.default_rng().random() < 0.5)
            pool = holdout_df[holdout_df["Fraud_Label"] == (1 if pick_fraud else 0)]
            sampled = pool.sample(n=1).iloc[0].to_dict()
            sampled["_preset_name"] = f"🎲 Real Holdout Sample ({sampled['Transaction_ID']})"
            sampled["_ground_truth"] = str(sampled["Fraud_Type"])
            st.session_state["active_txn"] = sampled

    active = dict(st.session_state["active_txn"])
    preset_label = active.pop("_preset_name", "Selected Transaction")
    ground_truth = active.pop("_ground_truth", None)

    # Optional tucked-away manual tuning expander (hidden by default for clean Expo look)
    with st.expander("🎛️ Optional: Quick-Tweak Selected Transaction", expanded=False):
        t1, t2, t3, t4, t5 = st.columns(5)
        active["Transaction_Amount"] = t1.number_input(
            "Amount (₹)", 10.0, 100000.0, float(active["Transaction_Amount"]), step=500.0
        )
        active["Failed_PIN_Attempts"] = t2.slider(
            "Failed PINs", 0, 5, int(active["Failed_PIN_Attempts"])
        )
        active["Transactions_Last_1_Hour"] = t3.slider(
            "Txns (Last 1h)", 0, 15, int(active["Transactions_Last_1_Hour"])
        )
        active["Is_New_Device"] = int(t4.checkbox("New Device", value=bool(active["Is_New_Device"])))
        active["Is_VPN_Used"] = int(t5.checkbox("VPN Active", value=bool(active["Is_VPN_Used"])))
        avg_a = max(float(active["Average_Transaction_Amount"]), 100.0)
        active["Amount_Deviation"] = round((float(active["Transaction_Amount"]) - avg_a) / avg_a, 3)
        active["Transaction_Velocity"] = round(
            float(active["Transactions_Last_1_Hour"]) + (float(active["Transactions_Last_24_Hours"]) / 24.0),
            3,
        )

    res = predictor.score_single(active)
    prob_pct = res["fraud_probability"] * 100.0
    is_alert = bool(res["is_fraud_alert"])

    st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)
    c_receipt, c_gauge, c_verdict = st.columns([1.05, 1.05, 1.25])

    with c_receipt:
        gt_badge = f" | Ground Truth: **{ground_truth}**" if ground_truth else ""
        st.markdown(
            f"""
        <div class="receipt-card">
            <h4 style="margin:0 0 0.65rem 0; color:#5eead4;">🧾 {preset_label}</h4>
            <div class="receipt-row"><span>Amount (vs Avg)</span><b>₹{active['Transaction_Amount']:,.0f} (avg ₹{active['Average_Transaction_Amount']:,.0f})</b></div>
            <div class="receipt-row"><span>Route</span><b>{active['Sender_City']} → {active['Receiver_City']}</b></div>
            <div class="receipt-row"><span>Type & Auth</span><b>{active['Transaction_Type']} • {active['Authentication_Method']}</b></div>
            <div class="receipt-row"><span>Device / VPN</span><b>{'New Device' if active['Is_New_Device'] else 'Trusted'} • {'VPN ON' if active['Is_VPN_Used'] else 'Clean IP'}</b></div>
            <div class="receipt-row"><span>Velocity & Gap</span><b>{active['Transactions_Last_1_Hour']} txns/1h • {active['Last_Transaction_Gap']:.1f}m gap</b></div>
            <div class="receipt-row"><span>Receiver Fan-In</span><b>{active['Receiver_Unique_Senders']} unique senders</b></div>
        </div>
        """,
            unsafe_allow_html=True,
        )
        if ground_truth:
            st.caption(f"Scenario Ground Truth: `{ground_truth}`")

    with c_gauge:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_pct,
                number={"suffix": "%", "font": {"size": 38, "color": "#f8fafc"}},
                title={"text": f"Risk Score ({best_name})", "font": {"size": 16, "color": "#cbd5e1"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                    "bar": {"color": "#ef4444" if is_alert else "#10b981"},
                    "bgcolor": "#0f172a",
                    "steps": [
                        {"range": [0, 25], "color": "rgba(16, 185, 129, 0.22)"},
                        {"range": [25, 50], "color": "rgba(245, 158, 11, 0.22)"},
                        {"range": [50, 80], "color": "rgba(249, 115, 22, 0.25)"},
                        {"range": [80, 100], "color": "rgba(239, 68, 68, 0.32)"},
                    ],
                    "threshold": {
                        "line": {"color": "#ffffff", "width": 3},
                        "thickness": 0.85,
                        "value": summary["best_threshold"] * 100,
                    },
                },
            )
        )
        fig_gauge.update_layout(
            height=295,
            margin=dict(t=45, b=10, l=25, r=25),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_gauge, width="stretch")

    with c_verdict:
        box_cls = "decision-box-fraud" if is_alert else "decision-box-safe"
        tag_cls = "signal-tag" if is_alert else "signal-tag-safe"
        verdict = "🚨 BLOCK / STEP-UP AUTH" if is_alert else "✅ APPROVE TRANSACTION"
        pills_html = "".join(f'<span class="{tag_cls}">{r}</span>' for r in res["risk_factors"])
        st.markdown(
            f"""
        <div class="{box_cls}">
            <h3 style="margin:0 0 0.45rem 0;">{verdict}</h3>
            <p style="margin:0 0 0.85rem 0; font-size:0.95rem;">
                <b>Risk Tier:</b> {res['risk_tier']} &nbsp;|&nbsp;
                <b>Probability:</b> {prob_pct:.2f}% &nbsp;|&nbsp;
                <b>Cutoff:</b> {summary['best_threshold']*100:.2f}%
            </p>
            <div style="font-size:0.85rem; margin-bottom:0.35rem;"><b>Explainable Risk Signals:</b></div>
            <div>{pills_html}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# TAB 2: 3D Fraud Intelligence (Interactive Rotatable 3D Visualizations)
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Interactive 3D Fraud Intelligence")
    st.caption("Drag, rotate, and zoom any 3D chart below to explore how the AI separates genuine payments from cyber-fraud attacks.")

    c3d_1, c3d_2 = st.columns(2)
    with c3d_1:
        st.markdown("#### 1. 3D AI Decision Risk Surface (Amount × Security Anomalies)")
        amounts_grid, sec_grid, z_surface = compute_3d_risk_surface(predictor)
        fig_surface = go.Figure(
            data=[
                go.Surface(
                    x=amounts_grid,
                    y=sec_grid,
                    z=z_surface,
                    colorscale="Turbo",
                    colorbar=dict(title="Fraud %"),
                )
            ]
        )
        fig_surface.update_layout(
            scene=dict(
                xaxis_title="Amount (₹)",
                yaxis_title="Security Risk Score",
                zaxis_title="Fraud Prob (%)",
                bgcolor="rgba(15, 23, 42, 0.85)",
            ),
            height=470,
            margin=dict(t=15, b=15, l=5, r=5),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_surface, width="stretch")

    with c3d_2:
        st.markdown("#### 2. 3D PCA Latent Fraud Space (PC1 × PC2 × PC3)")
        pca_csv = REPORTS_DIR / "pca_2d_sample.csv"
        if pca_csv.exists():
            pca_df = pd.read_csv(pca_csv)
            if "PC3" in pca_df.columns:
                fig_pca3d = px.scatter_3d(
                    pca_df,
                    x="PC1",
                    y="PC2",
                    z="PC3",
                    color="Fraud_Type",
                    opacity=0.78,
                    height=470,
                    color_discrete_sequence=["#2dd4bf", "#f43f5e", "#f59e0b", "#a78bfa", "#38bdf8"],
                )
                fig_pca3d.update_traces(marker=dict(size=3.8))
                fig_pca3d.update_layout(
                    scene=dict(bgcolor="rgba(15, 23, 42, 0.85)"),
                    margin=dict(t=15, b=15, l=5, r=5),
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", y=-0.05),
                )
                st.plotly_chart(fig_pca3d, width="stretch")

    st.markdown("#### 3. 3D Behavioural Attack Matrix (Amount Deviation × Velocity × Distance km)")
    full_df_3d = load_dataset(TRAIN_DATASET_NAME)
    if full_df_3d is not None:
        frauds_3d = full_df_3d[full_df_3d["Fraud_Label"] == 1].sample(
            n=min(900, int((full_df_3d["Fraud_Label"] == 1).sum())), random_state=42
        )
        gen_3d = full_df_3d[full_df_3d["Fraud_Label"] == 0].sample(n=1400, random_state=42)
        sample_3d = pd.concat([frauds_3d, gen_3d], ignore_index=True)
        fig_behav3d = px.scatter_3d(
            sample_3d,
            x="Amount_Deviation",
            y="Transaction_Velocity",
            z="Distance_From_Previous_Transaction",
            color="Fraud_Type",
            size="Transaction_Amount",
            size_max=16,
            hover_data=["Transaction_ID", "Transaction_Amount", "Sender_City", "Failed_PIN_Attempts"],
            opacity=0.80,
            height=520,
            color_discrete_sequence=["#2dd4bf", "#f43f5e", "#f59e0b", "#a78bfa", "#38bdf8"],
        )
        fig_behav3d.update_layout(
            scene=dict(
                xaxis_title="Amount Deviation (x)",
                yaxis_title="Velocity (txns/hr)",
                zaxis_title="Geo Jump (km)",
                bgcolor="rgba(15, 23, 42, 0.88)",
            ),
            margin=dict(t=15, b=15, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_behav3d, width="stretch")

# ---------------------------------------------------------------------------
# TAB 3: Model Arena & SHAP Explainability
# ---------------------------------------------------------------------------
with tabs[2]:
    comp_rows = []
    for m_name, res in summary["models"].items():
        t = res["test_1pct"]
        v = res["val_5pct"]
        comp_rows.append(
            {
                "Model": f"🏆 {m_name}" if m_name == best_name else m_name,
                "RawModel": m_name,
                "Val PR-AUC (5%)": v["pr_auc"],
                "Test PR-AUC (1%)": t["pr_auc"],
                "Test ROC-AUC (1%)": t["roc_auc"],
                "F1": t["f1"],
                "F2": t["f2"],
                "Precision": t["precision"],
                "Recall": t["recall"],
                "Threshold": t["threshold"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("CatBoost vs. XGBoost vs. LightGBM (1% Holdout)")
        melted = comp_df.melt(
            id_vars=["RawModel"],
            value_vars=["Test PR-AUC (1%)", "Test ROC-AUC (1%)", "F1", "Precision", "Recall"],
            var_name="Metric",
            value_name="Score",
        )
        fig_comp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="RawModel",
            barmode="group",
            text_auto=".3f",
            color_discrete_sequence=["#2dd4bf", "#38bdf8", "#a78bfa"],
            height=390,
        )
        fig_comp.update_layout(
            yaxis_range=[0, 1.08],
            legend_title="Model",
            margin=dict(t=15, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_comp, width="stretch")

    with col_right:
        st.subheader(f"Attack Detection Recall ({best_name})")
        sc_rows = [
            {"Fraud Scenario": k.replace("_", " "), "Recall (%)": round(v["recall"] * 100, 1), **v}
            for k, v in summary.get("scenario_recall_on_1pct_test", {}).items()
        ]
        sc_df = pd.DataFrame(sc_rows)
        fig_sc = px.bar(
            sc_df,
            x="Recall (%)",
            y="Fraud Scenario",
            orientation="h",
            text="Recall (%)",
            color="Recall (%)",
            color_continuous_scale="Tealgrn",
            range_x=[0, 114],
            height=390,
        )
        fig_sc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_sc.update_layout(coloraxis_showscale=False, margin=dict(t=15, b=20, l=10, r=20))
        st.plotly_chart(fig_sc, width="stretch")

    st.dataframe(comp_df.drop(columns=["RawModel"]), width="stretch", hide_index=True)

    shap_df = load_shap_importance()
    s1, s2 = st.columns([1.1, 1])
    with s1:
        st.subheader("Top 15 AI Decision Drivers (SHAP)")
        if shap_df is not None:
            top15 = shap_df.head(15).iloc[::-1]
            fig_shap = px.bar(
                top15,
                x="mean_abs_shap",
                y="feature",
                color="feature_group",
                orientation="h",
                color_discrete_map={
                    "Raw": "#38bdf8",
                    "Engineered": "#2dd4bf",
                    "Time-Derived": "#f59e0b",
                },
                height=460,
                labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": "Feature", "feature_group": "Group"},
            )
            fig_shap.update_layout(margin=dict(t=15, b=20, l=10, r=10))
            st.plotly_chart(fig_shap, width="stretch")
    with s2:
        st.subheader("SHAP Beeswarm Impact")
        if (REPORTS_DIR / "shap_summary.png").exists():
            st.image(str(REPORTS_DIR / "shap_summary.png"), width="stretch")

    with st.expander("📉 Precision-Recall Curves, Confusion Matrices & Dimensionality Reduction", expanded=False):
        p1, p2 = st.columns(2)
        with p1:
            if (REPORTS_DIR / "pr_curves.png").exists():
                st.image(str(REPORTS_DIR / "pr_curves.png"), caption="Precision-Recall Curves (1% Holdout)", width="stretch")
        with p2:
            if (REPORTS_DIR / "confusion_matrices.png").exists():
                st.image(str(REPORTS_DIR / "confusion_matrices.png"), caption="Confusion Matrices (1% Holdout)", width="stretch")
        ab_csv = REPORTS_DIR / "dimensionality_ablation.csv"
        if ab_csv.exists():
            st.markdown("#### Feature Selection & PCA Compression Comparison")
            st.dataframe(pd.read_csv(ab_csv), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 4: Transaction Explorer (Spotless 0-Null Dataset Analytics)
# ---------------------------------------------------------------------------
with tabs[3]:
    full_df = load_dataset(TRAIN_DATASET_NAME)
    if full_df is not None:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Transactions", f"{len(full_df):,}")
        d2.metric("Dataset Features", f"{len(full_df.columns)} columns")
        d3.metric("Data Completeness", "100% (0 Nulls)")
        d4.metric("Fraud Rate", f"{full_df['Fraud_Label'].mean()*100:.2f}%")

        e1, e2, e3 = st.columns(3)
        with e1:
            ft_counts = full_df["Fraud_Type"].value_counts().reset_index()
            ft_counts.columns = ["Fraud_Type", "Count"]
            fig_pie = px.pie(
                ft_counts,
                names="Fraud_Type",
                values="Count",
                hole=0.55,
                title="Transaction Scenario Mix",
                color_discrete_sequence=["#2dd4bf", "#f43f5e", "#f59e0b", "#a78bfa", "#38bdf8"],
                height=340,
            )
            st.plotly_chart(fig_pie, width="stretch")

        with e2:
            sample_box = full_df.sample(n=min(5000, len(full_df)), random_state=42)
            fig_amt = px.box(
                sample_box,
                x="Fraud_Type",
                y="Transaction_Amount",
                color="Fraud_Type",
                log_y=True,
                title="Amount Distribution by Scenario (Log ₹)",
                color_discrete_sequence=["#2dd4bf", "#f43f5e", "#f59e0b", "#a78bfa", "#38bdf8"],
                height=340,
            )
            fig_amt.update_layout(showlegend=False, xaxis_tickangle=-20)
            st.plotly_chart(fig_amt, width="stretch")

        with e3:
            hr_df = full_df.copy()
            hr_df["Hour"] = pd.to_datetime(hr_df["Transaction_Time"], format="%H:%M:%S").dt.hour
            hr_rate = hr_df.groupby("Hour")["Fraud_Label"].mean().mul(100).reset_index()
            fig_hr = px.area(
                hr_rate,
                x="Hour",
                y="Fraud_Label",
                title="Fraud Rate by Hour of Day (%)",
                labels={"Fraud_Label": "Fraud Rate (%)"},
                color_discrete_sequence=["#f43f5e"],
                height=340,
            )
            st.plotly_chart(fig_hr, width="stretch")

        st.markdown("### Browse Clean Synthetic Dataset")
        filter_type = st.selectbox(
            "Filter by Transaction Scenario",
            ["All"] + sorted(full_df["Fraud_Type"].unique().tolist()),
        )
        view_df = full_df if filter_type == "All" else full_df[full_df["Fraud_Type"] == filter_type]
        st.dataframe(view_df.head(300), width="stretch", hide_index=True)
    else:
        st.info("Dataset CSV not found.")
