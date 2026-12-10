"""Scenario-based, chronologically simulated synthetic UPI transaction generator.

Produces a 38-column dataset across 6 categories (Basic, Location, Device & Security,
User Behaviour, Advanced Fraud Features, and Target Variables) with strict prevention
of future data leakage and target leakage.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ALL_COLUMNS,
    DATA_DIR,
    DEFAULT_FRAUD_RATE,
    DEFAULT_N_TRANSACTIONS,
    DEFAULT_TEST_FRAUD_RATE,
    DEFAULT_TEST_TRANSACTIONS,
    RANDOM_SEED,
    TEST_DATASET_NAME,
    TEST_RANDOM_SEED,
    TRAIN_DATASET_NAME,
)

# Real Indian cities with (State, City, Lat, Lon, IP_Prefix)
INDIAN_CITIES: List[Tuple[str, str, float, float, str]] = [
    ("Maharashtra", "Mumbai", 19.0760, 72.8777, "103.21"),
    ("Maharashtra", "Pune", 18.5204, 73.8567, "103.24"),
    ("Karnataka", "Bengaluru", 12.9716, 77.5946, "106.51"),
    ("Delhi", "New Delhi", 28.6139, 77.2090, "117.19"),
    ("Tamil Nadu", "Chennai", 13.0827, 80.2707, "122.16"),
    ("Telangana", "Hyderabad", 17.3850, 78.4867, "183.82"),
    ("West Bengal", "Kolkata", 22.5726, 88.3639, "115.24"),
    ("Gujarat", "Ahmedabad", 23.0225, 72.5714, "110.22"),
    ("Rajasthan", "Jaipur", 26.9124, 75.7873, "157.34"),
    ("Uttar Pradesh", "Lucknow", 26.8467, 80.9462, "103.88"),
    ("Kerala", "Kochi", 9.9312, 76.2673, "117.21"),
    ("Haryana", "Gurugram", 28.4595, 77.0266, "122.17"),
    ("Punjab", "Chandigarh", 30.7333, 76.7794, "103.75"),
    ("Madhya Pradesh", "Indore", 22.7196, 75.8577, "106.20"),
    ("Bihar", "Patna", 25.5941, 85.1376, "157.41"),
    ("Odisha", "Bhubaneswar", 20.2961, 85.8245, "117.24"),
]

TRANSACTION_TYPES = ["P2P", "P2M", "BillPay", "Collect"]
DEVICE_OS_PAIRS = [
    ("Android", "Android 14", 0.50),
    ("Android", "Android 13", 0.22),
    ("iOS", "iOS 17", 0.16),
    ("iOS", "iOS 18", 0.08),
    ("Web", "Windows 11", 0.04),
]
AUTH_METHODS = ["UPI PIN", "Biometric", "AutoPay"]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometres between two coordinates."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


@dataclass
class SenderProfile:
    sender_id: str
    home_city_idx: int
    primary_device_id: str
    primary_device_type: str
    primary_os_type: str
    account_created_at: datetime
    usual_amount_log_mean: float
    usual_amount_log_sigma: float
    trusted_receivers: List[str]
    # Rolling chronological state (strictly < current timestamp)
    prev_count: int = 0
    running_amount_sum: float = 0.0
    last_txn_time: datetime | None = None
    last_lat: float | None = None
    last_lon: float | None = None
    recent_24h_times: deque = field(default_factory=deque)
    seen_devices: set = field(default_factory=set)
    seen_cities: set = field(default_factory=set)
    seen_receivers: set = field(default_factory=set)


@dataclass
class ReceiverProfile:
    receiver_id: str
    city_idx: int
    is_mule_profile: bool = False
    # Rolling chronological state (strictly < current timestamp)
    txn_count: int = 0
    unique_senders: set = field(default_factory=set)
    recent_24h_senders: deque = field(default_factory=deque)  # (timestamp, sender_id)


def _sample_normal_hour(rng: np.random.Generator) -> Tuple[int, int, int]:
    """Sample realistic daytime/evening UPI transaction time (07:00 - 23:45)."""
    hour_probs = np.array(
        [
            0.005, 0.003, 0.002, 0.002, 0.003, 0.008,
            0.020, 0.040, 0.060, 0.070, 0.075, 0.075,
            0.075, 0.070, 0.065, 0.065, 0.070, 0.080,
            0.085, 0.080, 0.060, 0.035, 0.015, 0.007,
        ]
    )
    hour_probs /= hour_probs.sum()
    hour = int(rng.choice(24, p=hour_probs))
    minute = int(rng.integers(0, 60))
    second = int(rng.integers(0, 60))
    return hour, minute, second


def _sample_unusual_hour(rng: np.random.Generator) -> Tuple[int, int, int]:
    """Sample suspicious late-night / early-morning time (00:00 - 04:59 or 23:00)."""
    hours = [0, 1, 2, 3, 4, 23]
    probs = [0.22, 0.24, 0.22, 0.16, 0.10, 0.06]
    hour = int(rng.choice(hours, p=probs))
    return hour, int(rng.integers(0, 60)), int(rng.integers(0, 60))


def _make_ip(ip_prefix: str, rng: np.random.Generator, is_vpn: bool) -> str:
    if is_vpn:
        vpn_prefix = rng.choice(["45.83", "185.220", "194.165", "91.132"])
        return f"{vpn_prefix}.{int(rng.integers(1, 255))}.{int(rng.integers(1, 255))}"
    return f"{ip_prefix}.{int(rng.integers(1, 255))}.{int(rng.integers(1, 255))}"


def generate_upi_dataset(
    n_transactions: int = DEFAULT_N_TRANSACTIONS,
    fraud_rate: float = DEFAULT_FRAUD_RATE,
    seed: int = RANDOM_SEED,
    start_date: str = "2026-07-01",
    span_days: int = 90,
) -> pd.DataFrame:
    """Generate a realistic, leak-free synthetic UPI transaction dataset."""
    rng = np.random.default_rng(seed)
    base_dt = datetime.strptime(start_date, "%Y-%m-%d")

    n_senders = max(400, n_transactions // 20)
    n_regular_receivers = max(600, n_transactions // 14)
    n_mule_receivers = max(15, n_transactions // 1000)

    # Create receivers
    receivers: Dict[str, ReceiverProfile] = {}
    regular_receiver_ids: List[str] = []
    mule_receiver_ids: List[str] = []

    for i in range(n_regular_receivers):
        rid = f"RCV{10000 + i}"
        receivers[rid] = ReceiverProfile(
            receiver_id=rid,
            city_idx=int(rng.integers(0, len(INDIAN_CITIES))),
            is_mule_profile=False,
        )
        regular_receiver_ids.append(rid)

    for i in range(n_mule_receivers):
        rid = f"RCV{90000 + i}"
        receivers[rid] = ReceiverProfile(
            receiver_id=rid,
            city_idx=int(rng.integers(0, len(INDIAN_CITIES))),
            is_mule_profile=True,
        )
        mule_receiver_ids.append(rid)

    # Create senders
    senders: Dict[str, SenderProfile] = {}
    sender_ids: List[str] = []
    device_probs = [p[2] for p in DEVICE_OS_PAIRS]

    for i in range(n_senders):
        sid = f"SND{10000 + i}"
        dev_idx = int(rng.choice(len(DEVICE_OS_PAIRS), p=device_probs))
        dev_type, os_type, _ = DEVICE_OS_PAIRS[dev_idx]
        created_days_ago = int(rng.integers(30, 1400))
        trusted = list(
            rng.choice(regular_receiver_ids, size=int(rng.integers(3, 8)), replace=False)
        )
        profile = SenderProfile(
            sender_id=sid,
            home_city_idx=int(rng.integers(0, len(INDIAN_CITIES))),
            primary_device_id=f"DEV{100000 + i}",
            primary_device_type=dev_type,
            primary_os_type=os_type,
            account_created_at=base_dt - timedelta(days=created_days_ago),
            usual_amount_log_mean=float(rng.uniform(5.7, 7.6)),  # ~₹300 - ₹2000 median
            usual_amount_log_sigma=float(rng.uniform(0.45, 0.85)),
            trusted_receivers=trusted,
        )
        profile.seen_devices.add(profile.primary_device_id)
        profile.seen_cities.add(INDIAN_CITIES[profile.home_city_idx][1])
        senders[sid] = profile
        sender_ids.append(sid)

    # Plan transactions on a chronological timeline
    n_fraud = int(round(n_transactions * fraud_rate))
    n_genuine = n_transactions - n_fraud

    # Planned events: (timestamp, sender_id, scenario_label)
    # scenario_label: "Genuine", "Account_Takeover", "Rapid_Drain", "Suspicious_Beneficiary", "Phishing_Impersonation"
    planned_events: List[Tuple[datetime, str, str]] = []

    # 1. Genuine transactions spread across 90 days
    for _ in range(n_genuine):
        day_offset = int(rng.integers(0, span_days))
        hour, minute, second = _sample_normal_hour(rng)
        ts = base_dt + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)
        sid = sender_ids[int(rng.integers(0, n_senders))]
        planned_events.append((ts, sid, "Genuine"))

    # 2. Fraud scenarios
    n_ato = int(round(n_fraud * 0.30))
    n_rapid = int(round(n_fraud * 0.25))
    n_mule = int(round(n_fraud * 0.25))
    n_phish = n_fraud - n_ato - n_rapid - n_mule

    # Account Takeover events
    for _ in range(n_ato):
        day_offset = int(rng.integers(5, span_days))
        if rng.random() < 0.65:
            hour, minute, second = _sample_unusual_hour(rng)
        else:
            hour, minute, second = _sample_normal_hour(rng)
        ts = base_dt + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)
        sid = sender_ids[int(rng.integers(0, n_senders))]
        planned_events.append((ts, sid, "Account_Takeover"))

    # Rapid Drain bursts (clusters of 3-5 txns within 2-12 minutes for a victim)
    rapid_added = 0
    while rapid_added < n_rapid:
        burst_size = min(int(rng.integers(3, 6)), n_rapid - rapid_added)
        day_offset = int(rng.integers(5, span_days))
        hour, minute, second = (
            _sample_unusual_hour(rng) if rng.random() < 0.55 else _sample_normal_hour(rng)
        )
        burst_start = base_dt + timedelta(
            days=day_offset, hours=hour, minutes=minute, seconds=second
        )
        sid = sender_ids[int(rng.integers(0, n_senders))]
        for b in range(burst_size):
            ts = burst_start + timedelta(seconds=int(b * rng.integers(35, 180)))
            planned_events.append((ts, sid, "Rapid_Drain"))
            rapid_added += 1

    # Suspicious Beneficiary / Mule attacks (concentrated over active windows)
    for _ in range(n_mule):
        day_offset = int(rng.integers(7, span_days))
        hour, minute, second = _sample_normal_hour(rng)
        ts = base_dt + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)
        sid = sender_ids[int(rng.integers(0, n_senders))]
        planned_events.append((ts, sid, "Suspicious_Beneficiary"))

    # Phishing / Social Engineering Impersonation
    for _ in range(n_phish):
        day_offset = int(rng.integers(3, span_days))
        hour, minute, second = (
            _sample_unusual_hour(rng) if rng.random() < 0.35 else _sample_normal_hour(rng)
        )
        ts = base_dt + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)
        sid = sender_ids[int(rng.integers(0, n_senders))]
        planned_events.append((ts, sid, "Phishing_Impersonation"))

    # Sort strictly chronologically so every rolling feature uses ONLY past events (< ts)
    planned_events.sort(key=lambda x: x[0])

    # Track rapid burst target device/city per sender-day so rapid bursts share coherent context
    rapid_burst_context: Dict[Tuple[str, int], Tuple[str, str, str, int]] = {}

    rows: List[dict] = []
    for idx, (ts, sid, scenario) in enumerate(planned_events, start=1):
        sender = senders[sid]
        txn_id = f"TXN{idx:07d}"

        # Prune sender's 24h deque strictly before current ts
        cutoff_24h = ts - timedelta(hours=24)
        cutoff_1h = ts - timedelta(hours=1)
        while sender.recent_24h_times and sender.recent_24h_times[0] < cutoff_24h:
            sender.recent_24h_times.popleft()

        # Historical behaviour features computed strictly BEFORE current transaction
        prev_txn_count = sender.prev_count
        avg_txn_amount = (
            round(sender.running_amount_sum / prev_txn_count, 2)
            if prev_txn_count > 0
            else round(math.exp(sender.usual_amount_log_mean), 2)
        )
        last_txn_gap_min = (
            round((ts - sender.last_txn_time).total_seconds() / 60.0, 2)
            if sender.last_txn_time is not None
            else 1440.0 * 7  # 7 days default on cold start
        )
        txns_last_24h = len(sender.recent_24h_times)
        txns_last_1h = sum(1 for t in sender.recent_24h_times if t >= cutoff_1h)
        account_age_days = max(1, (ts - sender.account_created_at).days)

        # Determine transaction attributes by scenario (with realistic overlap/noise)
        is_fraud = 0 if scenario == "Genuine" else 1

        if scenario == "Genuine":
            # Occasional realistic anomalies in genuine traffic (travel, big rent/shopping, new friend)
            traveling = rng.random() < 0.04
            new_device_evt = rng.random() < 0.02
            use_vpn = rng.random() < 0.015
            ip_mismatch = 1 if (use_vpn or (traveling and rng.random() < 0.25)) else 0

            city_idx = (
                int(rng.integers(0, len(INDIAN_CITIES)))
                if traveling
                else sender.home_city_idx
            )
            if new_device_evt:
                dev_idx = int(rng.choice(len(DEVICE_OS_PAIRS), p=device_probs))
                dev_type, os_type, _ = DEVICE_OS_PAIRS[dev_idx]
                dev_id = f"DEV{int(rng.integers(800000, 999999))}"
            else:
                dev_id = sender.primary_device_id
                dev_type = sender.primary_device_type
                os_type = sender.primary_os_type

            # 78% trusted receiver, 22% new or random receiver (very rare accidental mule interaction)
            if rng.random() < 0.78:
                rid = str(rng.choice(sender.trusted_receivers))
            elif rng.random() < 0.005:
                rid = str(rng.choice(mule_receiver_ids))
            else:
                rid = str(rng.choice(regular_receiver_ids))

            # Log-normal realistic amount, occasional large genuine purchase
            amt = float(
                np.exp(
                    rng.normal(sender.usual_amount_log_mean, sender.usual_amount_log_sigma)
                )
            )
            if rng.random() < 0.025:
                amt *= float(rng.uniform(4.0, 10.0))
            amt = round(float(np.clip(amt, 10.0, 95000.0)), 2)

            txn_type = str(rng.choice(TRANSACTION_TYPES, p=[0.48, 0.36, 0.11, 0.05]))
            txn_status = str(rng.choice(["Success", "Failed", "Pending"], p=[0.95, 0.035, 0.015]))
            auth_method = str(rng.choice(AUTH_METHODS, p=[0.62, 0.33, 0.05]))
            failed_pins = int(rng.choice([0, 1, 2], p=[0.94, 0.05, 0.01]))

        elif scenario == "Account_Takeover":
            new_device_evt = rng.random() < 0.88
            far_location = rng.random() < 0.82
            use_vpn = 1 if rng.random() < 0.55 else 0
            ip_mismatch = 1 if (use_vpn or far_location or rng.random() < 0.4) else 0

            if far_location:
                other_cities = [c for c in range(len(INDIAN_CITIES)) if c != sender.home_city_idx]
                city_idx = int(rng.choice(other_cities))
            else:
                city_idx = sender.home_city_idx

            if new_device_evt:
                dev_idx = int(rng.choice(len(DEVICE_OS_PAIRS), p=device_probs))
                dev_type, os_type, _ = DEVICE_OS_PAIRS[dev_idx]
                dev_id = f"DEV{int(rng.integers(500000, 799999))}"
            else:
                dev_id = sender.primary_device_id
                dev_type = sender.primary_device_type
                os_type = sender.primary_os_type

            rid = str(
                rng.choice(mule_receiver_ids)
                if rng.random() < 0.40
                else rng.choice(regular_receiver_ids)
            )
            amt = round(
                float(
                    np.clip(
                        avg_txn_amount * rng.uniform(6.0, 28.0) + rng.uniform(5000, 35000),
                        8000.0,
                        100000.0,
                    )
                ),
                2,
            )
            txn_type = str(rng.choice(TRANSACTION_TYPES, p=[0.70, 0.18, 0.02, 0.10]))
            txn_status = str(rng.choice(["Success", "Failed", "Pending"], p=[0.84, 0.12, 0.04]))
            auth_method = str(rng.choice(["UPI PIN", "Biometric"], p=[0.88, 0.12]))
            failed_pins = int(rng.choice([0, 1, 2, 3, 4], p=[0.18, 0.25, 0.30, 0.18, 0.09]))

        elif scenario == "Rapid_Drain":
            burst_key = (sid, ts.timetuple().tm_yday)
            if burst_key not in rapid_burst_context:
                b_city = (
                    int(rng.integers(0, len(INDIAN_CITIES)))
                    if rng.random() < 0.65
                    else sender.home_city_idx
                )
                if rng.random() < 0.70:
                    dev_idx = int(rng.choice(len(DEVICE_OS_PAIRS), p=device_probs))
                    b_dt, b_os, _ = DEVICE_OS_PAIRS[dev_idx]
                    b_dev = f"DEV{int(rng.integers(500000, 799999))}"
                else:
                    b_dev = sender.primary_device_id
                    b_dt = sender.primary_device_type
                    b_os = sender.primary_os_type
                rapid_burst_context[burst_key] = (b_dev, b_dt, b_os, b_city)

            dev_id, dev_type, os_type, city_idx = rapid_burst_context[burst_key]
            use_vpn = 1 if rng.random() < 0.35 else 0
            ip_mismatch = 1 if (use_vpn or city_idx != sender.home_city_idx) else 0
            rid = str(
                rng.choice(mule_receiver_ids)
                if rng.random() < 0.35
                else rng.choice(regular_receiver_ids)
            )
            amt = round(float(rng.uniform(4500.0, 48000.0)), 2)
            txn_type = str(rng.choice(["P2P", "P2M"], p=[0.78, 0.22]))
            txn_status = str(rng.choice(["Success", "Failed", "Pending"], p=[0.88, 0.08, 0.04]))
            auth_method = str(rng.choice(["UPI PIN", "Biometric"], p=[0.82, 0.18]))
            failed_pins = int(rng.choice([0, 1, 2], p=[0.60, 0.25, 0.15]))

        elif scenario == "Suspicious_Beneficiary":
            city_idx = (
                sender.home_city_idx
                if rng.random() < 0.75
                else int(rng.integers(0, len(INDIAN_CITIES)))
            )
            if rng.random() < 0.35:
                dev_idx = int(rng.choice(len(DEVICE_OS_PAIRS), p=device_probs))
                dev_type, os_type, _ = DEVICE_OS_PAIRS[dev_idx]
                dev_id = f"DEV{int(rng.integers(500000, 799999))}"
            else:
                dev_id = sender.primary_device_id
                dev_type = sender.primary_device_type
                os_type = sender.primary_os_type
            use_vpn = 1 if rng.random() < 0.25 else 0
            ip_mismatch = 1 if (use_vpn or rng.random() < 0.30) else 0
            rid = str(rng.choice(mule_receiver_ids))
            amt = round(float(rng.uniform(3500.0, 65000.0)), 2)
            txn_type = str(rng.choice(["P2P", "Collect", "P2M"], p=[0.62, 0.24, 0.14]))
            txn_status = str(rng.choice(["Success", "Failed", "Pending"], p=[0.90, 0.07, 0.03]))
            auth_method = str(rng.choice(["UPI PIN", "Biometric"], p=[0.72, 0.28]))
            failed_pins = int(rng.choice([0, 1, 2], p=[0.70, 0.20, 0.10]))

        else:  # Phishing_Impersonation (often victim's own device & city!)
            city_idx = (
                sender.home_city_idx
                if rng.random() < 0.85
                else int(rng.integers(0, len(INDIAN_CITIES)))
            )
            dev_id = sender.primary_device_id
            dev_type = sender.primary_device_type
            os_type = sender.primary_os_type
            use_vpn = 1 if rng.random() < 0.12 else 0
            ip_mismatch = 1 if (use_vpn or rng.random() < 0.20) else 0
            rid = str(
                rng.choice(mule_receiver_ids)
                if rng.random() < 0.50
                else rng.choice(regular_receiver_ids)
            )
            amt = round(
                float(
                    np.clip(
                        avg_txn_amount * rng.uniform(4.5, 18.0) + rng.uniform(2000, 20000),
                        2500.0,
                        90000.0,
                    )
                ),
                2,
            )
            txn_type = str(rng.choice(["Collect", "P2P", "P2M"], p=[0.48, 0.42, 0.10]))
            txn_status = str(rng.choice(["Success", "Failed", "Pending"], p=[0.91, 0.06, 0.03]))
            auth_method = str(rng.choice(["UPI PIN", "Biometric"], p=[0.78, 0.22]))
            failed_pins = int(rng.choice([0, 1, 2], p=[0.62, 0.28, 0.10]))

        sender_state, sender_city, s_lat_base, s_lon_base, ip_prefix = INDIAN_CITIES[city_idx]
        s_lat = s_lat_base + float(rng.normal(0.0, 0.03))
        s_lon = s_lon_base + float(rng.normal(0.0, 0.03))

        receiver = receivers[rid]
        receiver_state, receiver_city, _, _, _ = INDIAN_CITIES[receiver.city_idx]
        ip_address = _make_ip(ip_prefix, rng, bool(use_vpn))

        # Strict leak-free flags & engineered features computed from PRIOR state only
        is_new_location = 0 if sender_city in sender.seen_cities else 1
        is_new_device = 0 if dev_id in sender.seen_devices else 1
        is_new_beneficiary = 0 if rid in sender.seen_receivers else 1

        if prev_txn_count > 0:
            amount_deviation = round((amt - avg_txn_amount) / max(avg_txn_amount, 100.0), 3)
        else:
            amount_deviation = 0.0

        # Velocity = recent hourly intensity combining 1h burst and 24h baseline
        txn_velocity = round(txns_last_1h + (txns_last_24h / 24.0), 3)

        if sender.last_lat is not None and sender.last_lon is not None:
            dist_km = round(haversine_km(sender.last_lat, sender.last_lon, s_lat, s_lon), 2)
        else:
            dist_km = 0.0

        unusual_time = 1 if ts.hour < 5 else 0

        # Receiver historical stats strictly BEFORE current transaction
        while (
            receiver.recent_24h_senders
            and receiver.recent_24h_senders[0][0] < cutoff_24h
        ):
            receiver.recent_24h_senders.popleft()

        rcv_txn_count = receiver.txn_count
        rcv_unique_senders = len(receiver.unique_senders)
        rcv_24h_unique = len({s for _, s in receiver.recent_24h_senders})
        rcv_unique_ratio = rcv_unique_senders / max(rcv_txn_count, 1)
        # High_Risk_Receiver derived purely from prior observable receiver fan-in (no target leakage)
        high_risk_receiver = (
            1
            if (rcv_24h_unique >= 2 or (rcv_unique_senders >= 4 and rcv_unique_ratio >= 0.85))
            else 0
        )

        rows.append(
            {
                # A. Basic transaction details (8)
                "Transaction_ID": txn_id,
                "Transaction_Date": ts.strftime("%Y-%m-%d"),
                "Transaction_Time": ts.strftime("%H:%M:%S"),
                "Sender_ID": sid,
                "Receiver_ID": rid,
                "Transaction_Amount": amt,
                "Transaction_Type": txn_type,
                "Transaction_Status": txn_status,
                # B. Location details (7)
                "Sender_State": sender_state,
                "Sender_City": sender_city,
                "Receiver_State": receiver_state,
                "Receiver_City": receiver_city,
                "IP_Address": ip_address,
                "Is_New_Location": is_new_location,
                "IP_Location_Mismatch": ip_mismatch,
                # C. Device & security details (7)
                "Device_ID": dev_id,
                "Device_Type": dev_type,
                "OS_Type": os_type,
                "Is_New_Device": is_new_device,
                "Is_VPN_Used": int(use_vpn),
                "Authentication_Method": auth_method,
                "Failed_PIN_Attempts": failed_pins,
                # D. User behaviour details (7)
                "Account_Age_Days": account_age_days,
                "Previous_Transaction_Count": prev_txn_count,
                "Average_Transaction_Amount": avg_txn_amount,
                "Last_Transaction_Gap": last_txn_gap_min,
                "Transactions_Last_1_Hour": txns_last_1h,
                "Transactions_Last_24_Hours": txns_last_24h,
                "Is_New_Beneficiary": is_new_beneficiary,
                # E. Advanced fraud detection parameters (7)
                "Amount_Deviation": amount_deviation,
                "Transaction_Velocity": txn_velocity,
                "Distance_From_Previous_Transaction": dist_km,
                "Unusual_Transaction_Time": unusual_time,
                "Receiver_Transaction_Count": rcv_txn_count,
                "Receiver_Unique_Senders": rcv_unique_senders,
                "High_Risk_Receiver": high_risk_receiver,
                # F. Target variables (2)
                "Fraud_Label": is_fraud,
                "Fraud_Type": scenario,
            }
        )

        # Update rolling state AFTER generating current row (chronological integrity)
        sender.prev_count += 1
        sender.running_amount_sum += amt
        sender.last_txn_time = ts
        sender.last_lat = s_lat
        sender.last_lon = s_lon
        sender.recent_24h_times.append(ts)
        sender.seen_devices.add(dev_id)
        sender.seen_cities.add(sender_city)
        sender.seen_receivers.add(rid)

        receiver.txn_count += 1
        receiver.unique_senders.add(sid)
        receiver.recent_24h_senders.append((ts, sid))

    df = pd.DataFrame(rows, columns=ALL_COLUMNS)
    return df


def save_dataset(
    df: pd.DataFrame,
    output_dir: Path,
    base_name: str,
    save_excel: bool = True,
) -> Tuple[Path, Path | None]:
    """Save dataset to CSV and optionally Excel (.xlsx)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{base_name}.csv"
    df.to_csv(csv_path, index=False)

    xlsx_path = None
    if save_excel:
        xlsx_path = output_dir / f"{base_name}.xlsx"
        df.to_excel(xlsx_path, index=False, engine="openpyxl")

    return csv_path, xlsx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic UPI fraud datasets.")
    parser.add_argument("--n", type=int, default=DEFAULT_N_TRANSACTIONS, help="Main dataset size")
    parser.add_argument("--fraud-rate", type=float, default=DEFAULT_FRAUD_RATE, help="Main fraud ratio")
    parser.add_argument("--test-n", type=int, default=DEFAULT_TEST_TRANSACTIONS, help="Imbalanced test size")
    parser.add_argument("--test-fraud-rate", type=float, default=DEFAULT_TEST_FRAUD_RATE, help="Imbalanced test fraud ratio")
    parser.add_argument("--no-excel", action="store_true", help="Skip generating .xlsx file")
    args = parser.parse_args()

    print(f"Generating main dataset ({args.n:,} txns, {args.fraud_rate*100:.1f}% fraud)...")
    train_df = generate_upi_dataset(
        n_transactions=args.n,
        fraud_rate=args.fraud_rate,
        seed=RANDOM_SEED,
    )
    csv_path, xlsx_path = save_dataset(
        train_df, DATA_DIR, TRAIN_DATASET_NAME, save_excel=not args.no_excel
    )
    print(f"Saved main CSV: {csv_path}")
    if xlsx_path:
        print(f"Saved main Excel: {xlsx_path}")

    print(f"Generating realistic imbalanced holdout test dataset ({args.test_n:,} txns, {args.test_fraud_rate*100:.1f}% fraud)...")
    test_df = generate_upi_dataset(
        n_transactions=args.test_n,
        fraud_rate=args.test_fraud_rate,
        seed=TEST_RANDOM_SEED,
        start_date="2026-10-01",
        span_days=45,
    )
    test_csv, _ = save_dataset(test_df, DATA_DIR, TEST_DATASET_NAME, save_excel=False)
    print(f"Saved holdout CSV: {test_csv}")
    print("\nFraud distribution (main):")
    print(train_df["Fraud_Type"].value_counts())


if __name__ == "__main__":
    main()
