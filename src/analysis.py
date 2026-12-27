"""Business metrics for customer value, product performance, and discounts."""

import pandas as pd

from src.preprocessing import PROFIT_COLUMN

NET_SALES_COLUMN = "Order Item Total"
DISCOUNT_COLUMN = "Order Item Discount"
DISCOUNT_RATE_COLUMN = "Order Item Discount Rate"


def calculate_kpis(frame: pd.DataFrame) -> dict[str, float | int]:
    """Summarize order-line value and profitability for the selected records."""
    if frame.empty:
        return {
            "order_lines": 0,
            "customers": 0,
            "net_sales": 0.0,
            "profit": 0.0,
            "discount": 0.0,
            "profit_margin": 0.0,
            "loss_line_rate": 0.0,
        }

    net_sales = float(frame[NET_SALES_COLUMN].sum())
    profit = float(frame[PROFIT_COLUMN].sum())
    return {
        "order_lines": int(len(frame)),
        "customers": int(frame["Customer Key"].nunique()),
        "net_sales": net_sales,
        "profit": profit,
        "discount": float(frame[DISCOUNT_COLUMN].sum()),
        "profit_margin": profit / net_sales if net_sales else 0.0,
        "loss_line_rate": float(frame[PROFIT_COLUMN].lt(0).mean()),
    }


def customer_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Rank pseudonymous customer profiles by cumulative contribution."""
    summary = (
        frame.groupby(["Customer Key", "Customer Segment"], dropna=False)
        .agg(
            order_lines=(PROFIT_COLUMN, "size"),
            net_sales=(NET_SALES_COLUMN, "sum"),
            profit=(PROFIT_COLUMN, "sum"),
            discounts=(DISCOUNT_COLUMN, "sum"),
            mean_discount_rate=(DISCOUNT_RATE_COLUMN, "mean"),
        )
        .reset_index()
    )
    summary["profit_margin"] = summary["profit"].div(
        summary["net_sales"].where(summary["net_sales"].ne(0))
    ).fillna(0.0)
    return summary.sort_values("profit", ascending=False, ignore_index=True)


def product_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate profitability and discount exposure by product."""
    summary = (
        frame.groupby(["Product Name", "Category Name"], dropna=False)
        .agg(
            order_lines=(PROFIT_COLUMN, "size"),
            net_sales=(NET_SALES_COLUMN, "sum"),
            profit=(PROFIT_COLUMN, "sum"),
            discounts=(DISCOUNT_COLUMN, "sum"),
            mean_discount_rate=(DISCOUNT_RATE_COLUMN, "mean"),
        )
        .reset_index()
    )
    summary["profit_margin"] = summary["profit"].div(
        summary["net_sales"].where(summary["net_sales"].ne(0))
    ).fillna(0.0)
    return summary.sort_values("profit", ascending=False, ignore_index=True)


def discount_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare sales and loss-line rates across discount-rate bands."""
    band_edges = [-0.001, 0.05, 0.10, 0.15, 0.20, 0.250001]
    band_labels = ["0-5%", "5-10%", "10-15%", "15-20%", "20-25%"]
    bands = pd.cut(
        frame[DISCOUNT_RATE_COLUMN],
        bins=band_edges,
        labels=band_labels,
        include_lowest=True,
        right=True,
    )
    grouped = frame.assign(discount_band=bands).groupby(
        "discount_band", observed=False
    )
    summary = grouped.agg(
        order_lines=(PROFIT_COLUMN, "size"),
        net_sales=(NET_SALES_COLUMN, "sum"),
        profit=(PROFIT_COLUMN, "sum"),
        discounts=(DISCOUNT_COLUMN, "sum"),
        mean_profit=(PROFIT_COLUMN, "mean"),
    ).reset_index()
    loss_rates = grouped[PROFIT_COLUMN].apply(lambda values: values.lt(0).mean())
    summary["loss_line_rate"] = loss_rates.to_numpy()
    summary["profit_margin"] = summary["profit"].div(
        summary["net_sales"].where(summary["net_sales"].ne(0))
    ).fillna(0.0)
    return summary
