"""Shared data loading and model feature definitions."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SANITIZED_DATA_PATH = PROJECT_ROOT / "dataset" / "APL_Logistics_sanitized.csv.gz"
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "APL_Logistics.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_evaluation.json"

PROFIT_COLUMN = "Order Profit Per Order"
STATUS_COLUMN = "Order Status"
COMPLETE_STATUS = "COMPLETE"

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
    for column in [
        "Sales",
        "Order Item Total",
        PROFIT_COLUMN,
        "Order Item Discount",
        "Order Item Discount Rate",
        "Order Item Product Price",
        "Order Item Quantity",
    ]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    required = [
        "Customer Key",
        STATUS_COLUMN,
        "Sales",
        "Order Item Total",
        PROFIT_COLUMN,
        "Order Item Discount Rate",
    ]
    return frame.dropna(subset=required).reset_index(drop=True)
