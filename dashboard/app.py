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
    brief_kpis,
    calculate_kpis,
    category_market_margins,
    customer_summary,
    customer_tiers,
    discount_comparison,
    discount_summary,
    group_summary,
    high_sales_low_margin,
    key_findings,
    order_value_margins,
    product_summary,
    tier_summary,
    validation_summary,
    what_if_discount_cap,
)
from src.preprocessing import (  # noqa: E402
    COMPARISON_REPORT_PATH,
    LATE_COLUMN,
    LATE_REPORT_PATH,
    REPORT_PATH,
    SANITIZED_DATA_PATH,
    load_dataset,
)

st.set_page_config(
    page_title="Supply Chain Profitability",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def get_data(path: str) -> pd.DataFrame:
    return load_dataset(path)


def money(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.0f}"


TABLE_FORMATS = {
    "order_lines": "{:,}",
    "customers": "{:,}",
    "net_sales": money,
    "profit": money,
    "loss_line_rate": "{:.1%}",
    "profit_margin": "{:.1%}",
}


def show_table(frame: pd.DataFrame, columns: list[str]) -> None:
    """Display selected summary columns with readable names and units."""
    names = {name: name.replace("_", " ").capitalize() for name in TABLE_FORMATS}
    formats = {names[key]: value for key, value in TABLE_FORMATS.items()}
    shown = frame[columns].rename(columns=names)
    st.dataframe(
        shown.style.format({k: v for k, v in formats.items() if k in shown}),
        width="stretch",
        hide_index=True,
    )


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
    st.caption("Leave a filter below empty to include everything.")
    # Each later list only offers values that exist under the earlier choice.
    choices = data
    selections = {}
    for column, label in [
        ("Market", "Market"),
        ("Order Region", "Region"),
        ("Category Name", "Category"),
        ("Product Name", "Product"),
    ]:
        options = sorted(choices[column].dropna().unique().tolist())
        selections[column] = st.multiselect(label, options, placeholder="All")
        if selections[column]:
            choices = choices.loc[choices[column].isin(selections[column])]
    lowest_rate, highest_rate = st.slider(
        "Discount rate", min_value=0, max_value=25, value=(0, 25), format="%d%%"
    )

discount_percent = data["Order Item Discount Rate"] * 100
filtered = data.loc[
    data["Order Status"].isin(selected_statuses)
    & data["Customer Segment"].isin(selected_segments)
    & discount_percent.between(lowest_rate - 0.001, highest_rate + 0.001)
]
for column, selected in selections.items():
    if selected:
        filtered = filtered.loc[filtered[column].isin(selected)]
filtered = filtered.copy()
kpis = calculate_kpis(filtered)

if filtered.empty:
    st.info(
        "No order lines match these filters. Select at least one order status and "
        "customer segment, or widen the other filters."
    )
    st.stop()

extra_kpis = brief_kpis(filtered)
customers = customer_summary(filtered)
products = product_summary(filtered)

metric_columns = st.columns(4)
metric_columns[0].metric("Total revenue (net sales)", money(kpis["net_sales"]))
metric_columns[1].metric("Total profit", money(kpis["profit"]))
metric_columns[2].metric("Profit margin", f"{kpis['profit_margin']:.1%}")
metric_columns[3].metric("Order lines", f"{kpis['order_lines']:,}")
metric_columns = st.columns(4)
metric_columns[0].metric(
    "Customer Value Index",
    f"${extra_kpis['customer_value_index']:,.2f}".replace("$-", "-$"),
    help="Average profit per customer: total profit divided by customers.",
)
metric_columns[1].metric(
    "Category Margin",
    f"{extra_kpis['category_margin']:.1%}",
    help="Simple average of the profit margins of all selected categories.",
)
impact = extra_kpis["discount_impact_ratio"]
metric_columns[2].metric(
    "Discount Impact Ratio",
    "n/a" if impact is None else f"{impact:.1%}",
    help=(
        "Share of margin missing on discounted lines: (margin without discount - "
        "margin with discount) / margin without discount. A comparison, not proof "
        "that discounts caused the difference."
    ),
)
metric_columns[3].metric("Pseudonymous customers", f"{kpis['customers']:,}")
st.caption(
    f"Discounts: {money(kpis['discount'])} · "
    f"Loss-making order lines: {kpis['loss_line_rate']:.1%}. "
    "Order-line counts are used because the supplied file has no order ID."
)

(
    overview_tab,
    customer_tab,
    product_tab,
    discount_tab,
    breakdown_tab,
    findings_tab,
    model_tab,
    late_tab,
) = st.tabs(
    [
        "Overview",
        "Customer value",
        "Products & categories",
        "Discount impact",
        "Markets & regions",
        "Findings",
        "Loss model",
        "Late delivery model",
    ]
)

with overview_tab:
    st.subheader("Revenue and profit overview")
    left, right = st.columns(2)
    by_rate = group_summary(
        filtered.assign(rate=(filtered["Order Item Discount Rate"] * 100).round()),
        "rate",
    ).sort_values("rate")
    rate_chart = px.line(
        by_rate,
        x="rate",
        y="profit_margin",
        markers=True,
        hover_data=["order_lines", "profit"],
        title="Margin trend by discount rate",
        labels={"rate": "Discount rate (%)", "profit_margin": "Profit margin"},
    )
    rate_chart.update_yaxes(tickformat=".0%", rangemode="tozero")
    left.plotly_chart(rate_chart, width="stretch")
    value_chart = px.line(
        order_value_margins(filtered),
        x="value_range",
        y="profit_margin",
        markers=True,
        hover_data=["order_lines", "profit"],
        title="Margin trend by order-line value",
        labels={"value_range": "Net sales per line", "profit_margin": "Profit margin"},
    )
    value_chart.update_yaxes(tickformat=".0%", rangemode="tozero")
    right.plotly_chart(value_chart, width="stretch")
    st.caption(
        "The supplied file has no order date, so margin cannot be shown over time. "
        "These charts show how it changes with discount and order size instead."
    )
    if kpis["profit"] > 0:
        leading = products.head(20).copy()
        leading["Revenue"] = leading["net_sales"].cumsum() / kpis["net_sales"]
        leading["Profit"] = leading["profit"].cumsum() / kpis["profit"]
        leading["rank"] = range(1, len(leading) + 1)
        concentration = px.line(
            leading,
            x="rank",
            y=["Revenue", "Profit"],
            markers=True,
            title="Share of revenue and profit from the most profitable products",
            labels={
                "rank": "Number of products, most profitable first",
                "value": "Share of total",
                "variable": "",
            },
        )
        concentration.update_yaxes(tickformat=".0%", rangemode="tozero")
        st.plotly_chart(concentration, width="stretch")
        st.caption(
            "Profit can pass 100% because loss-making products later bring it down."
        )
    with st.expander("Data validation checks"):
        checks = validation_summary(data).rename(
            columns={"check": "Check", "records": "Records found"}
        )
        st.dataframe(checks, width="stretch", hide_index=True)
        st.caption(
            f"Checked on all {len(data):,} order lines, whatever the filters. No "
            "records had to be removed. Amounts are shown in dollars; the file does "
            "not name a currency or mix several."
        )

with findings_tab:
    st.subheader("Findings and recommendations")
    st.caption("The numbers below follow the filters in the sidebar.")
    found = key_findings(filtered)
    top_share = (
        f", or {found['top_products_profit'] / kpis['profit']:.0%} of the total"
        if kpis["profit"] > 0
        else ""
    )
    st.markdown(
        f"""
**What the data shows**

- **Losses are large next to profit.** Profitable lines earned
  {money(found['gains'])} and loss-making lines gave back
  {money(found['losses'])}, leaving {money(kpis['profit'])}.
- **A few products carry the profit.** The top 8 of {found['products']} products
  earned {money(found['top_products_profit'])}{top_share}.
- **{found['losing_products']} products lost money overall**, across
  {found['losing_product_lines']:,} order lines.
- **{found['losing_customer_share']:.0%} of customers are unprofitable** once
  all their selected lines are added up.
- **Segment and market margins:** {found['segment_margin_min']:.1%} to
  {found['segment_margin_max']:.1%} across segments, and
  {found['market_margin_min']:.1%} to {found['market_margin_max']:.1%} across
  markets.

**What to do next**

1. Review cost and pricing on the high-volume products first, because small
   margin changes there move the most profit.
2. Check the loss-making products and customers one by one. Many have only a few
   order lines, so confirm the pattern before changing prices or terms.
3. Do not treat discounts as the main cause of losses. Use the Discount impact
   tab to see how little the loss rate changes between bands.
4. Test a discount cap on a small group first. The what-if tool shows the
   possible gain and how many sales could be lost before it stops paying off.
5. Start recording product cost, shipping cost, and order date. The current
   fields cannot predict which lines will lose money.
""".replace("$", r"\$")  # Unescaped dollar signs would render as math.
    )

with customer_tab:
    st.subheader("Customer contribution")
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
    worst_chart = px.bar(
        customers.tail(15).sort_values("profit", ascending=False),
        x="profit",
        y="Customer Key",
        color="Customer Segment",
        orientation="h",
        hover_data=["order_lines", "net_sales"],
        title="Worst customer profiles by total profit",
        labels={"profit": "Profit ($)", "Customer Key": "Pseudonymous key"},
    )
    worst_chart.update_yaxes(categoryorder="total descending")
    st.plotly_chart(worst_chart, width="stretch")
    st.markdown("**Customer value tiers**")
    left, right = st.columns(2)
    tiers = tier_summary(customers)
    with left:
        show_table(
            tiers.rename(columns={"value_tier": "Tier"}),
            ["Tier", "customers", "net_sales", "profit", "profit_margin"],
        )
        st.caption(
            "High: top 20% of customers by profit. Medium: other profitable "
            "customers. Low: customers with no profit or a loss."
        )
    segment_profit = group_summary(filtered, "Customer Segment")
    with right:
        st.plotly_chart(
            px.bar(
                segment_profit,
                x="Customer Segment",
                y="profit",
                hover_data=["net_sales", "profit_margin"],
                title="Profit by customer segment",
                labels={"profit": "Profit ($)"},
            ),
            width="stretch",
        )
    st.markdown("**Top 100 customer profiles**")
    st.dataframe(
        customer_tiers(customers).head(100).style.format(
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
    worst_chart = px.bar(
        products.tail(15).sort_values("profit", ascending=False),
        x="profit",
        y="Product Name",
        color="Category Name",
        orientation="h",
        hover_data=["order_lines", "net_sales", "profit_margin"],
        title="Worst products by total profit",
        labels={"profit": "Profit ($)"},
    )
    worst_chart.update_yaxes(categoryorder="total descending")
    st.plotly_chart(worst_chart, width="stretch")
    st.caption(
        "Many of the worst products have few order lines. Hover over a bar to see "
        "the count before drawing a conclusion."
    )
    st.markdown("**High revenue, low margin products**")
    show_table(
        high_sales_low_margin(products, kpis["profit_margin"]),
        ["Product Name", "Category Name", "order_lines", "net_sales", "profit", "profit_margin"],
    )
    st.caption(
        "Products in the top quarter by sales whose margin is below the overall "
        f"{kpis['profit_margin']:.1%}."
    )
    heatmap = px.imshow(
        category_market_margins(filtered),
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=kpis["profit_margin"],
        text_auto=".0%",
        aspect="auto",
        height=560,
        title="Profit margin by category and market (15 largest categories)",
        labels={"color": "Margin", "x": "Market", "y": "Category"},
    )
    heatmap.update_layout(coloraxis_colorbar_tickformat=".0%")
    st.plotly_chart(heatmap, width="stretch")
    categories = group_summary(filtered, "Category Name")
    losing_categories = categories.loc[categories["profit"].lt(0), "Category Name"]
    st.caption(
        "Green is above the overall margin and red is below. Blank cells had no "
        f"sales. Loss-making categories: {', '.join(losing_categories) or 'none'}."
    )
    st.markdown("**All products**")
    st.dataframe(
        products.style.format(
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

with breakdown_tab:
    st.subheader("Profit by market, region and country")
    for column, title in [
        ("Market", "market"),
        ("Order Region", "region"),
        ("Order Country", "country (15 largest by sales)"),
    ]:
        groups = group_summary(filtered, column)
        if column == "Order Country":
            groups = groups.nlargest(15, "net_sales").sort_values(
                "profit", ascending=False
            )
        chart_height = max(300, 26 * len(groups) + 120)
        left, right = st.columns(2)
        for area, value, label, tick_format in [
            (left, "profit", "Profit ($)", "~s"),
            (right, "profit_margin", "Profit margin", ".0%"),
        ]:
            chart = px.bar(
                groups,
                x=value,
                y=column,
                orientation="h",
                hover_data=["order_lines", "loss_line_rate"],
                title=f"{label.split(' (')[0]} by {title}",
                labels={value: label},
                height=chart_height,
            )
            chart.update_yaxes(categoryorder="array", categoryarray=groups[column][::-1])
            chart.update_xaxes(tickformat=tick_format)
            area.plotly_chart(chart, width="stretch")
        with st.expander(f"Table by {title}"):
            show_table(
                groups,
                [column, "order_lines", "net_sales", "profit", "loss_line_rate", "profit_margin"],
            )
    countries = group_summary(filtered, "Order Country")
    st.markdown("**Strong revenue, weak profit countries**")
    show_table(
        high_sales_low_margin(countries, kpis["profit_margin"]),
        ["Order Country", "order_lines", "net_sales", "profit", "loss_line_rate", "profit_margin"],
    )
    st.caption(
        "Countries in the top quarter by sales whose margin is below the overall "
        f"{kpis['profit_margin']:.1%}. {int(countries['profit'].lt(0).sum())} of "
        f"{len(countries)} countries lost money overall."
    )
    st.caption(
        "Regions and countries with few order lines can show unusual margins by "
        "chance. Check the line count in the table."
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
    st.markdown("**With and without discounts**")
    show_table(
        discount_comparison(filtered).rename(columns={"group": "Order lines sold"}),
        ["Order lines sold", "order_lines", "net_sales", "profit", "loss_line_rate", "profit_margin"],
    )
    weakest = by_rate.loc[by_rate["profit_margin"].idxmin()]
    st.caption(
        f"The weakest margin is {weakest['profit_margin']:.1%}, at a "
        f"{weakest['rate']:.0f}% discount. A true threshold would show margins "
        "staying low at every higher rate. Check the margin trend on the Overview tab."
    )
    st.markdown("**What if discounts were capped?**")
    left, right = st.columns(2)
    cap = left.slider("Maximum discount allowed", 0, 25, 10, format="%d%%")
    lost_sales = right.slider(
        "Affected sales lost because of the higher price", 0, 60, 0, format="%d%%"
    )
    scenario = what_if_discount_cap(filtered, cap / 100, lost_sales / 100)
    scenario_columns = st.columns(4)
    scenario_columns[0].metric("Lines affected", f"{scenario['affected_lines']:,}")
    change = scenario["profit_after"] - scenario["profit_before"]
    scenario_columns[1].metric(
        "Estimated profit",
        money(scenario["profit_after"]),
        delta=money(change),
    )
    scenario_columns[2].metric("Estimated margin", f"{scenario['margin_after']:.1%}")
    break_even = scenario["break_even_loss"]
    scenario_columns[3].metric(
        "Break-even sales loss",
        "n/a" if break_even is None else f"{break_even:.0%}",
        help="Above this loss of affected sales, the cap would reduce profit.",
    )
    st.caption(
        "Assumes costs stay the same and every dollar of discount removed becomes "
        "profit. This is arithmetic, not a forecast: the data cannot show how many "
        "customers would leave."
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

    if COMPARISON_REPORT_PATH.is_file():
        comparison = json.loads(COMPARISON_REPORT_PATH.read_text(encoding="utf-8"))
        st.subheader("Would another model do better?")
        results = pd.DataFrame(comparison["results"])
        honest = results.loc[~results["uses_leaked_data"]]
        st.dataframe(
            honest[["model", "roc_auc", "accuracy"]]
            .rename(
                columns={"model": "Model", "roc_auc": "ROC AUC", "accuracy": "Accuracy"}
            )
            .style.format({"ROC AUC": "{:.3f}", "Accuracy": "{:.1%}"}),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Averages over four customer-grouped folds, so the logistic regression "
            "differs slightly from the single holdout above. A ROC AUC of 0.5 is "
            "the same as guessing."
        )
        st.markdown(
            "**Why the score is low:** the available fields carry almost no "
            "information about which lines lose money, so stronger models do not "
            "help. High accuracy is misleading here, because always predicting "
            "“no loss” is right about 81% of the time and finds no losses."
        )
        for leak in results.loc[results["uses_leaked_data"]].itertuples():
            st.warning(
                f"Adding the profit ratio raises ROC AUC to {leak.roc_auc:.3f}, but "
                "that is data leakage: the ratio is calculated from the profit "
                "being predicted and is not known in advance. It is shown as an "
                "example of what to avoid and is not used."
            )

with late_tab:
    st.subheader("Late delivery model")
    st.write(
        "A logistic regression that predicts whether an order line is at risk of "
        "late delivery, using only fields known before shipping."
    )
    if LATE_REPORT_PATH.is_file():
        late = json.loads(LATE_REPORT_PATH.read_text(encoding="utf-8"))
        late_columns = st.columns(4)
        late_columns[0].metric("ROC AUC", f"{late['roc_auc']:.3f}")
        late_columns[1].metric("Accuracy", f"{late['accuracy']:.1%}")
        late_columns[2].metric("Precision", f"{late['precision']:.1%}")
        late_columns[3].metric("Recall", f"{late['recall']:.1%}")
        st.caption(
            f"Averages over four customer-grouped folds of all {late['rows']:,} order "
            "lines, whatever the sidebar filters. Always predicting “late” would be "
            f"{late['majority_accuracy']:.1%} accurate."
        )
        st.info(
            "Shipping mode does most of the work: on its own it reaches a ROC AUC of "
            f"{late['shipping_mode_only_roc_auc']:.3f}. Actual shipping days and "
            "delivery status are left out because they are only known afterwards."
        )
    else:
        st.error("Run `python -m src.train_late_delivery` to create the report.")

    late_rates = (
        filtered.groupby("Shipping Mode")[LATE_COLUMN]
        .mean()
        .sort_values()
        .reset_index()
    )
    late_chart = px.bar(
        late_rates,
        x=LATE_COLUMN,
        y="Shipping Mode",
        orientation="h",
        title="Late-delivery rate by shipping mode (selected lines)",
        labels={LATE_COLUMN: "Late-delivery rate"},
    )
    late_chart.update_xaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(late_chart, width="stretch")

st.divider()
st.caption(
    "Source file: supplied APL_Logistics.csv (180,519 order lines). "
    "Results are descriptive analyses of the supplied dataset; source, "
    "representativeness, and data-use rights should be verified before decisions."
)