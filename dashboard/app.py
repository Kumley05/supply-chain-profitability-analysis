"""Streamlit dashboard for customer and product profitability analytics."""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (  # noqa: E402
    calculate_kpis,
    customer_summary,
    discount_summary,
    product_summary,
)
from src.preprocessing import REPORT_PATH, SANITIZED_DATA_PATH, load_dataset  # noqa: E402

st.set_page_config(
    page_title="Supply Chain Profitability",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def get_data(path: str) -> pd.DataFrame:
    return load_dataset(path)


def money(value: float) -> str:
    return f"${value:,.0f}"


st.title("Customer, Product & Profitability Performance")
st.caption(
    "Commercial intelligence for order-line value, profit contribution, "
    "and discount exposure."
)

try:
    data = get_data(str(SANITIZED_DATA_PATH))
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Unable to load the sanitized dataset: {exc}")
    st.stop()

with st.sidebar:
    st.header("Analysis filters")
    statuses = sorted(data["Order Status"].dropna().unique().tolist())
    selected_statuses = st.multiselect(
        "Order status",
        statuses,
        default=["COMPLETE"] if "COMPLETE" in statuses else statuses,
    )
    segments = sorted(data["Customer Segment"].dropna().unique().tolist())
    selected_segments = st.multiselect(
        "Customer segment", segments, default=segments
    )

filtered = data.loc[
    data["Order Status"].isin(selected_statuses)
    & data["Customer Segment"].isin(selected_segments)
].copy()
kpis = calculate_kpis(filtered)

if filtered.empty:
    st.info("Select at least one order status and customer segment.")
    st.stop()

metric_columns = st.columns(5)
metric_columns[0].metric("Order lines", f"{kpis['order_lines']:,}")
metric_columns[1].metric("Pseudonymous customers", f"{kpis['customers']:,}")
metric_columns[2].metric("Net sales", money(kpis["net_sales"]))
metric_columns[3].metric("Profit", money(kpis["profit"]))
metric_columns[4].metric("Profit margin", f"{kpis['profit_margin']:.1%}")
st.caption(
    f"Discounts: {money(kpis['discount'])} · "
    f"Loss-making order lines: {kpis['loss_line_rate']:.1%}. "
    "Order-line counts are used because the supplied file has no order ID."
)

customer_tab, product_tab, discount_tab, model_tab = st.tabs(
    ["Customer value", "Product profitability", "Discount impact", "ML diagnostic"]
)

with customer_tab:
    st.subheader("Customer contribution")
    customers = customer_summary(filtered)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.bar(
                customers.head(15).sort_values("profit"),
                x="profit",
                y="Customer Key",
                color="Customer Segment",
                orientation="h",
                title="Top customer profiles by total profit",
                labels={"profit": "Profit ($)", "Customer Key": "Pseudonymous key"},
            ),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            px.scatter(
                customers,
                x="net_sales",
                y="profit",
                size="order_lines",
                color="Customer Segment",
                hover_data=["profit_margin", "mean_discount_rate"],
                title="Customer sales vs. profit",
                labels={"net_sales": "Net sales ($)", "profit": "Profit ($)"},
            ),
            width="stretch",
        )
    st.dataframe(
        customers.head(100).style.format(
            {
                "net_sales": "${:,.2f}",
                "profit": "${:,.2f}",
                "discounts": "${:,.2f}",
                "mean_discount_rate": "{:.1%}",
                "profit_margin": "{:.1%}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Customer keys are random pseudonyms used only to group transaction lines; "
        "they are not model features or source customer IDs."
    )

with product_tab:
    st.subheader("Product and category performance")
    products = product_summary(filtered)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.bar(
                products.head(15).sort_values("profit"),
                x="profit",
                y="Product Name",
                color="Category Name",
                orientation="h",
                title="Top products by total profit",
                labels={"profit": "Profit ($)"},
            ),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            px.scatter(
                products,
                x="net_sales",
                y="profit",
                size="order_lines",
                color="Category Name",
                hover_data=["profit_margin", "mean_discount_rate"],
                title="Product sales vs. profit",
                labels={"net_sales": "Net sales ($)", "profit": "Profit ($)"},
            ),
            width="stretch",
        )
    st.dataframe(
        products.head(100).style.format(
            {
                "net_sales": "${:,.2f}",
                "profit": "${:,.2f}",
                "discounts": "${:,.2f}",
                "mean_discount_rate": "{:.1%}",
                "profit_margin": "{:.1%}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

with discount_tab:
    st.subheader("Discount exposure and margin erosion")
    discount_bands = discount_summary(filtered)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.bar(
                discount_bands,
                x="discount_band",
                y="profit",
                color="loss_line_rate",
                title="Profit by discount-rate band",
                labels={
                    "discount_band": "Discount rate",
                    "profit": "Profit ($)",
                    "loss_line_rate": "Loss-line rate",
                },
                color_continuous_scale="RdYlGn_r",
            ),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            px.line(
                discount_bands,
                x="discount_band",
                y="loss_line_rate",
                markers=True,
                title="Share of loss-making lines by discount band",
                labels={
                    "discount_band": "Discount rate",
                    "loss_line_rate": "Loss-line rate",
                },
            ),
            width="stretch",
        )
    st.dataframe(
        discount_bands.style.format(
            {
                "net_sales": "${:,.2f}",
                "profit": "${:,.2f}",
                "discounts": "${:,.2f}",
                "mean_profit": "${:,.2f}",
                "loss_line_rate": "{:.1%}",
                "profit_margin": "{:.1%}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.warning(
        "Discount-band comparisons are descriptive, not causal. "
        "They do not establish that discounts caused a profit change."
    )

with model_tab:
    st.subheader("Loss-risk model diagnostic")
    st.write(
        "A class-weighted, L2-regularized logistic regression was tested for "
        "negative-profit completed order lines. The held-out split keeps each "
        "pseudonymous customer in only one partition."
    )
    if not REPORT_PATH.is_file():
        st.error(
            f"Model evaluation report not found at {REPORT_PATH}. "
            "Run `python -m src.train_model` first."
        )
        st.stop()
    metrics = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    metric_columns = st.columns(4)
    metric_columns[0].metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
    metric_columns[1].metric(
        "Average precision", f"{metrics['average_precision']:.3f}"
    )
    metric_columns[2].metric(
        "Test-set loss rate", f"{metrics['test_loss_rate']:.1%}"
    )
    metric_columns[3].metric("Test lines", f"{metrics['test_rows']:,}")
    st.json(metrics)
    average_precision_lift = (
        metrics["average_precision"] / metrics["test_loss_rate"]
        if metrics["test_loss_rate"]
        else 0.0
    )
    if metrics["roc_auc"] < 0.55 and average_precision_lift < 1.1:
        st.warning(
            "This grouped holdout is near no-skill "
            f"(average-precision lift: {average_precision_lift:.2f}x). "
            "Do not use model scores for pricing or operational decisions."
        )
    else:
        st.info(
            "This is an educational baseline only. Validate on future periods "
            "and against business costs before considering any operational use."
        )

st.divider()
st.caption(
    "Source file: supplied APL_Logistics.csv (180,519 order lines). "
    "Results are descriptive analyses of the supplied dataset; source, "
    "representativeness, and data-use rights should be verified before decisions."
)