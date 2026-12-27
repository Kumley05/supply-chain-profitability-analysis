"""Create a shareable copy without direct customer identifiers or exact locations."""

import uuid
from pathlib import Path

import pandas as pd

from src.preprocessing import RAW_DATA_PATH, SANITIZED_DATA_PATH

RAW_COLUMNS = [
    "Customer Id",
    "Order Status",
    "Sales",
    "Order Item Total",
    "Order Profit Per Order",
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
    "Late_delivery_risk",
    "Order Country",
]


def sanitize_dataset(
    input_path: str | Path = RAW_DATA_PATH,
    output_path: str | Path = SANITIZED_DATA_PATH,
) -> Path:
    """Write approved fields and replace source customer IDs with random keys."""
    source = Path(input_path)
    destination = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Source dataset not found: {source}")

    frame = pd.read_csv(source, encoding="latin-1", usecols=RAW_COLUMNS)
    customer_keys = {
        customer_id: str(uuid.uuid4())
        for customer_id in frame["Customer Id"].dropna().unique()
    }
    frame.insert(
        0,
        "Customer Key",
        frame["Customer Id"].map(customer_keys),
    )
    frame = frame.drop(columns=["Customer Id"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False, encoding="utf-8", compression="gzip")
    return destination


if __name__ == "__main__":
    output_path = sanitize_dataset()
    print(f"Sanitized {output_path.stat().st_size:,} bytes to {output_path}")
