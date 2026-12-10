"""Configuration, paths, and feature schema definitions for UPI Fraud Detection."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Default dataset configurations
TRAIN_DATASET_NAME = "upi_transactions_50k_5pct"
TEST_DATASET_NAME = "upi_transactions_test_15k_1pct"

DEFAULT_N_TRANSACTIONS = 50_000
DEFAULT_FRAUD_RATE = 0.05
DEFAULT_TEST_TRANSACTIONS = 15_000
DEFAULT_TEST_FRAUD_RATE = 0.01

RANDOM_SEED = 42
TEST_RANDOM_SEED = 2026

# Column groups (38 columns total)
BASIC_COLUMNS = [
    "Transaction_ID",
    "Transaction_Date",
    "Transaction_Time",
    "Sender_ID",
    "Receiver_ID",
    "Transaction_Amount",
    "Transaction_Type",
    "Transaction_Status",
]

LOCATION_COLUMNS = [
    "Sender_State",
    "Sender_City",
    "Receiver_State",
    "Receiver_City",
    "IP_Address",
    "Is_New_Location",
    "IP_Location_Mismatch",
]

DEVICE_SECURITY_COLUMNS = [
    "Device_ID",
    "Device_Type",
    "OS_Type",
    "Is_New_Device",
    "Is_VPN_Used",
    "Authentication_Method",
    "Failed_PIN_Attempts",
]

USER_BEHAVIOUR_COLUMNS = [
    "Account_Age_Days",
    "Previous_Transaction_Count",
    "Average_Transaction_Amount",
    "Last_Transaction_Gap",
    "Transactions_Last_1_Hour",
    "Transactions_Last_24_Hours",
    "Is_New_Beneficiary",
]

ADVANCED_FRAUD_COLUMNS = [
    "Amount_Deviation",
    "Transaction_Velocity",
    "Distance_From_Previous_Transaction",
    "Unusual_Transaction_Time",
    "Receiver_Transaction_Count",
    "Receiver_Unique_Senders",
    "High_Risk_Receiver",
]

TARGET_COLUMNS = [
    "Fraud_Label",
    "Fraud_Type",
]

ALL_COLUMNS = (
    BASIC_COLUMNS
    + LOCATION_COLUMNS
    + DEVICE_SECURITY_COLUMNS
    + USER_BEHAVIOUR_COLUMNS
    + ADVANCED_FRAUD_COLUMNS
    + TARGET_COLUMNS
)

# Original (raw) vs Engineered features (for transparent ML reporting & leakage audit)
RAW_MODEL_FEATURES = [
    "Transaction_Amount",
    "Transaction_Type",
    "Transaction_Status",
    "Sender_State",
    "Sender_City",
    "Receiver_State",
    "Receiver_City",
    "Is_New_Location",
    "IP_Location_Mismatch",
    "Device_Type",
    "OS_Type",
    "Is_New_Device",
    "Is_VPN_Used",
    "Authentication_Method",
    "Failed_PIN_Attempts",
    "Account_Age_Days",
]

ENGINEERED_MODEL_FEATURES = [
    "Previous_Transaction_Count",
    "Average_Transaction_Amount",
    "Last_Transaction_Gap",
    "Transactions_Last_1_Hour",
    "Transactions_Last_24_Hours",
    "Is_New_Beneficiary",
    "Amount_Deviation",
    "Transaction_Velocity",
    "Distance_From_Previous_Transaction",
    "Unusual_Transaction_Time",
    "Receiver_Transaction_Count",
    "Receiver_Unique_Senders",
    "High_Risk_Receiver",
]

# Additional time-derived, cyclical, log-transformed & interaction features (non-target inputs only)
DERIVED_TIME_FEATURES = [
    "Transaction_Hour",
    "Hour_Sin",
    "Hour_Cos",
    "Transaction_DayOfWeek",
    "Is_Weekend",
    "Log_Transaction_Amount",
    "Log_Distance_From_Prev",
    "Log_Last_Txn_Gap",
    "Receiver_Unique_Ratio",
    "Amount_To_Avg_Ratio",
    "New_Beneficiary_Amount_Risk",
    "Security_Risk_Score",
]

SKEWED_NUMERIC_COLUMNS = [
    ("Transaction_Amount", "Log_Transaction_Amount"),
    ("Distance_From_Previous_Transaction", "Log_Distance_From_Prev"),
    ("Last_Transaction_Gap", "Log_Last_Txn_Gap"),
]

# Identifiers & raw timestamp strings excluded from model inputs
EXCLUDED_COLUMNS = [
    "Transaction_ID",
    "Transaction_Date",
    "Transaction_Time",
    "Sender_ID",
    "Receiver_ID",
    "Device_ID",
    "IP_Address",
    "Fraud_Label",
    "Fraud_Type",
]

CATEGORICAL_FEATURES = [
    "Transaction_Type",
    "Transaction_Status",
    "Sender_State",
    "Sender_City",
    "Receiver_State",
    "Receiver_City",
    "Device_Type",
    "OS_Type",
    "Authentication_Method",
]
