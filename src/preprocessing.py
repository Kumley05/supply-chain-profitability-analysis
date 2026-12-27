"""Shared data loading and model feature definitions."""

from pathlib import Path

import pandas as pd

from src.country_names import COUNTRY_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SANITIZED_DATA_PATH = PROJECT_ROOT / "dataset" / "APL_Logistics_sanitized.csv.gz"
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "APL_Logistics.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_evaluation.json"
COMPARISON_REPORT_PATH = PROJECT_ROOT / "reports" / "model_comparison.json"
LATE_MODEL_PATH = PROJECT_ROOT / "models" / "late_delivery_model.pkl"
LATE_REPORT_PATH = PROJECT_ROOT / "reports" / "late_delivery_evaluation.json"

PROFIT_COLUMN = "Order Profit Per Order"
STATUS_COLUMN = "Order Status"
COMPLETE_STATUS = "COMPLETE"
LATE_COLUMN = "Late_delivery_risk"
COUNTRY_COLUMN = "Order Country"

NUMERIC_FEATURES = [
    "Sales",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Order Item Quantity",
]
CATEGORICAL_FEATURES = [
    "Category Name",
    "Product Name",
    "Customer Segment",
    "Market",
    "Order Region",
    "Shipping Mode",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# "Type" is the payment type. Actual shipping days and delivery status are left
# out on purpose: they are only known after delivery.
LATE_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES + ["Type"]
LATE_FEATURE_COLUMNS = NUMERIC_FEATURES + LATE_CATEGORICAL_FEATURES

SAFE_DATA_COLUMNS = [
    "Customer Key",
    STATUS_COLUMN,
    "Sales",
    "Order Item Total",
    PROFIT_COLUMN,
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Order Item Quantity",
    "Category Name",
    "Product Name",
    "Customer Segment",
    "Market",
    "Order Region",
    "Shipping Mode",
    "Type",
    LATE_COLUMN,
    COUNTRY_COLUMN,
]


def load_dataset(path: str | Path = SANITIZED_DATA_PATH) -> pd.DataFrame:
    """Load only the project-approved, non-location data columns."""
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Sanitized dataset not found at {data_path}. "
            "Run `python -m src.sanitize_dataset` first."
        )

    frame = pd.read_csv(
        data_path,
        encoding="utf-8",
        usecols=SAFE_DATA_COLUMNS,
    )
    frame = frame[SAFE_DATA_COLUMNS]
    frame[COUNTRY_COLUMN] = frame[COUNTRY_COLUMN].replace(COUNTRY_NAMES)
    for column in [
        "Sales",
        "Order Item Total",
        PROFIT_COLUMN,
        "Order Item Discount",
        "Order Item Discount Rate",
        "Order Item Product Price",
        "Order Item Quantity",
        LATE_COLUMN,
    ]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    required = [
        "Customer Key",
        STATUS_COLUMN,
        "Sales",
        "Order Item Total",
        PROFIT_COLUMN,
        "Order Item Discount Rate",
        LATE_COLUMN,
    ]
    return frame.dropna(subset=required).reset_index(drop=True)
