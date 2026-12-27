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


def group_summary(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Compare sales, profit, margin, and loss rate across one grouping column."""
    summary = (
        frame.assign(is_loss=frame[PROFIT_COLUMN].lt(0))
        .groupby(column)
        .agg(
            order_lines=(PROFIT_COLUMN, "size"),
            net_sales=(NET_SALES_COLUMN, "sum"),
            profit=(PROFIT_COLUMN, "sum"),
            loss_line_rate=("is_loss", "mean"),
        )
        .reset_index()
    )
    summary["profit_margin"] = summary["profit"].div(
        summary["net_sales"].where(summary["net_sales"].ne(0))
    ).fillna(0.0)
    return summary.sort_values("profit", ascending=False, ignore_index=True)


def brief_kpis(frame: pd.DataFrame) -> dict[str, float | None]:
    """Compute the internship brief's additional KPIs.

    Customer Value Index is average profit per customer. Category Margin is the
    simple average of category margins. Discount Impact Ratio is the share of the
    undiscounted margin that is missing on discounted lines; it is None when the
    selection lacks either group or undiscounted lines made no profit.
    """
    margins = discount_comparison(frame).set_index("group")["profit_margin"]
    full, reduced = margins.get("No discount"), margins.get("Discounted")
    comparable = full is not None and reduced is not None and full > 0
    return {
        "customer_value_index": float(
            frame[PROFIT_COLUMN].sum() / frame["Customer Key"].nunique()
        ),
        "category_margin": float(
            group_summary(frame, "Category Name")["profit_margin"].mean()
        ),
        "discount_impact_ratio": float((full - reduced) / full) if comparable else None,
    }


def discount_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare order lines sold with and without a discount."""
    labels = frame[DISCOUNT_RATE_COLUMN].gt(0).map(
        {True: "Discounted", False: "No discount"}
    )
    return group_summary(frame.assign(group=labels), "group")


def customer_tiers(customers: pd.DataFrame) -> pd.DataFrame:
    """Label customers High (top 20% by profit), Medium, or Low (no profit)."""
    rank = customers["profit"].rank(method="first", ascending=False)
    tiers = pd.Series("Medium", index=customers.index)
    tiers[rank <= len(customers) * 0.2] = "High"
    tiers[customers["profit"] <= 0] = "Low"
    return customers.assign(value_tier=tiers)


def tier_summary(customers: pd.DataFrame) -> pd.DataFrame:
    """Total customers, sales, and profit for each value tier."""
    summary = (
        customer_tiers(customers)
        .groupby("value_tier")
        .agg(
            customers=("Customer Key", "size"),
            net_sales=("net_sales", "sum"),
            profit=("profit", "sum"),
        )
        .reindex(["High", "Medium", "Low"])
        .dropna()
        .reset_index()
    )
    summary["profit_margin"] = summary["profit"] / summary["net_sales"]
    return summary


def high_sales_low_margin(summary: pd.DataFrame, overall_margin: float) -> pd.DataFrame:
    """Keep the top quarter by sales whose margin is below the overall margin."""
    large = summary["net_sales"].ge(summary["net_sales"].quantile(0.75))
    weak = summary["profit_margin"].lt(overall_margin)
    return summary.loc[large & weak].sort_values("profit_margin", ignore_index=True)


def category_market_margins(frame: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Margin by category and market for the categories with the most sales."""
    largest = frame.groupby("Category Name")[NET_SALES_COLUMN].sum().nlargest(top).index
    grouped = (
        frame.loc[frame["Category Name"].isin(largest)]
        .groupby(["Category Name", "Market"])[[PROFIT_COLUMN, NET_SALES_COLUMN]]
        .sum()
    )
    margins = grouped[PROFIT_COLUMN].div(grouped[NET_SALES_COLUMN]).unstack()
    return margins.reindex(largest)


def order_value_margins(frame: pd.DataFrame) -> pd.DataFrame:
    """Margin across fixed order-line value ranges."""
    ranges = pd.cut(
        frame[NET_SALES_COLUMN],
        bins=[0, 50, 100, 150, 200, 300, 400, float("inf")],
        labels=["Under $50", "$50-100", "$100-150", "$150-200", "$200-300", "$300-400", "$400+"],
    )
    summary = group_summary(frame.assign(value_range=ranges.astype(str)), "value_range")
    order = [str(label) for label in ranges.cat.categories]
    return summary.set_index("value_range").reindex(order).dropna().reset_index()


def what_if_discount_cap(
    frame: pd.DataFrame, maximum_rate: float, lost_sales: float = 0.0
) -> dict[str, float | int | None]:
    """Estimate profit if discounts were capped.

    Costs and quantities stay fixed, so each dollar of discount removed becomes
    profit. lost_sales is the share of affected lines lost to the higher price.
    break_even_loss is the lost share at which the cap stops paying off.
    """
    affected = frame[DISCOUNT_RATE_COLUMN].gt(maximum_rate + 1e-9)
    lines = frame.loc[affected]
    recovered = float(
        (lines[DISCOUNT_COLUMN] - lines["Sales"] * maximum_rate).sum()
    )
    before = float(frame[PROFIT_COLUMN].sum())
    capped_profit = float(lines[PROFIT_COLUMN].sum()) + recovered
    capped_sales = float(lines[NET_SALES_COLUMN].sum()) + recovered
    other = frame.loc[~affected]
    profit = float(other[PROFIT_COLUMN].sum()) + capped_profit * (1 - lost_sales)
    sales = float(other[NET_SALES_COLUMN].sum()) + capped_sales * (1 - lost_sales)
    return {
        "affected_lines": int(affected.sum()),
        "profit_before": before,
        "profit_after": profit,
        "margin_after": profit / sales if sales else 0.0,
        "break_even_loss": (
            min(recovered / capped_profit, 1.0) if capped_profit > 0 else None
        ),
    }


def validation_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Count the records that fail each financial check."""
    gap = (frame["Sales"] - frame[DISCOUNT_COLUMN] - frame[NET_SALES_COLUMN]).abs()
    checks = {
        "Missing values in the fields used": frame.isna().any(axis=1),
        "Zero or negative sales": frame["Sales"].le(0) | frame[NET_SALES_COLUMN].le(0),
        "Sales minus discount does not equal net sales": gap.gt(0.02),
        "Profit larger than net sales": frame[PROFIT_COLUMN].gt(
            frame[NET_SALES_COLUMN] + 0.02
        ),
        "Zero profit (kept: break-even lines are valid)": frame[PROFIT_COLUMN].eq(0),
    }
    return pd.DataFrame(
        [{"check": name, "records": int(mask.sum())} for name, mask in checks.items()]
    )


def key_findings(frame: pd.DataFrame) -> dict[str, float | int]:
    """Collect the headline numbers behind the findings page."""
    line_profit = frame[PROFIT_COLUMN]
    products = product_summary(frame)
    customers = frame.groupby("Customer Key")[PROFIT_COLUMN].sum()
    segments = group_summary(frame, "Customer Segment")["profit_margin"]
    markets = group_summary(frame, "Market")["profit_margin"]
    return {
        "gains": float(line_profit[line_profit.gt(0)].sum()),
        "losses": float(-line_profit[line_profit.lt(0)].sum()),
        "products": int(len(products)),
        "top_products_profit": float(products["profit"].head(8).sum()),
        "losing_products": int(products["profit"].lt(0).sum()),
        "losing_product_lines": int(
            products.loc[products["profit"].lt(0), "order_lines"].sum()
        ),
        "losing_customer_share": float(customers.lt(0).mean()),
        "segment_margin_min": float(segments.min()),
        "segment_margin_max": float(segments.max()),
        "market_margin_min": float(markets.min()),
        "market_margin_max": float(markets.max()),
    }
