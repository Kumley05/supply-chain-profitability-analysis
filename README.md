# Customer, Product, and Profitability Performance Analysis

An interactive analytics project that looks at the **commercial side of supply
chain performance**: which customers and products contribute profit, where
discounts coincide with weaker margins, and whether the available transaction
data can identify loss-making order lines.

> **Open the dashboard:** [Customer, Product, and Profitability Dashboard](https://supply-chain-profitability-analysis-ofpbsf9jvwnh46ehvzq7jj.streamlit.app)
>
> **Source code and notebooks:** [GitHub repository](https://github.com/Kumley05/supply-chain-profitability-analysis)

## Why this project

The internship brief asks for a complement to operational supply-chain
analytics. Delivery speed and efficiency answer questions such as “How quickly
did we deliver?” This project adds the commercial questions:

- Which customer groups and products contribute the most recorded profit?
- Which products or customer profiles have low margins or loss-making lines?
- How do sales, profit, and loss rates vary across discount levels?
- What additional data would be needed to make reliable profitability
  predictions?

The business goal is to help decision-makers consider **how profitably the
operation performs**, alongside how efficiently it delivers. The dashboard
supports investigation and prioritization; it does not automatically change
prices, approve discounts, or make customer decisions.

## How to use the dashboard

1. Open the [deployed Streamlit dashboard](https://supply-chain-profitability-analysis-ofpbsf9jvwnh46ehvzq7jj.streamlit.app).
2. Use the sidebar to choose order statuses and customer segments. The initial
   view focuses on `COMPLETE` orders and all segments.
3. Review the top-line counts and financial measures, then explore the tabs:
   - **Customer value** ranks pseudonymous customer profiles and compares their
     sales with recorded profit.
   - **Product profitability** compares product sales, profit, margins, and
     discount exposure.
   - **Discount impact** compares profit and loss-making-line rates across
     discount-rate bands.
   - **ML diagnostic** reports how well the experimental model performed on
     held-out customers.
4. Use the tables and charts to identify areas that may deserve follow-up
   analysis. A pattern in this dataset is a lead to investigate, not proof of
   its cause.

The supplied data is at **order-line level**. It has no order ID or order date,
so the dashboard counts order lines rather than distinct orders and cannot
show trends over time.

## What the measures mean

- **Net sales:** `Order Item Total`, the order-line value after the supplied
  discount.
- **Recorded profit:** `Order Profit Per Order`, as provided in the dataset.
- **Profit margin:** total recorded profit divided by net sales.
- **Loss-making-line rate:** the share of order lines with recorded profit
  below zero.
- **Discount rate:** the supplied rate, grouped into 0–5%, 5–10%, 10–15%,
  15–20%, and 20–25% bands.

These are calculations from the source fields, not independently audited
financial measures.

## Illustrative findings from this dataset

Among 59,491 completed order lines, the supplied records show approximately
$10.86 million in net sales and $1.32 million in recorded profit, a 12.2%
aggregate margin. About 18.6% of these lines have negative recorded profit.
The 15–20% discount band has a 10.9% margin and a 19.7% loss-line rate; the
20–25% band has a 13.1% margin. The relationship is not monotonic, so these
figures do **not** show that higher discounts necessarily cause lower profit.

These are exploratory results from the supplied file, not verified or audited
APL Logistics performance. Confirm the dataset's provenance, license, and
representativeness before presenting the figures as company results.

## Machine-learning model: purpose and limitations

The project includes a **class-weighted, L2-regularized logistic regression**
classifier. It estimates whether a completed order line has negative recorded
profit using sales, discount, item price, quantity, product/category, customer
segment, market, region, and shipping mode. It does not use customer IDs or
profit-derived fields as inputs.

The model was evaluated on a customer-group holdout, so the same pseudonymous
customer does not appear in both training and test partitions. Its ROC AUC is
0.512 and average precision is 0.189, versus a 0.184 loss-line rate in the
test set. This is near no-skill performance. The dashboard therefore shows
this as an **educational diagnostic**, not a reliable loss predictor or a
pricing recommendation.

To build a useful business predictor, the next steps would be to add validated
cost information (such as fulfillment and service costs), agree on the
business cost of missed loss lines versus unnecessary alerts, and test on
future-period data. Discount comparisons in this project are descriptive;
they do not establish causation.

## Run it locally

Use Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.sanitize_dataset
python -m src.train_model
streamlit run dashboard/app.py
```

Streamlit prints a local URL when the app starts. To run the tests:

```powershell
python -m unittest discover -s tests -v
```

## Learn from the project

The notebooks provide a step-by-step path through the work:

1. [01 — Exploratory data analysis](notebooks/01_EDA.ipynb)
2. [02 — Data cleaning and privacy](notebooks/02_Data_Cleaning.ipynb)
3. [03 — Business feature engineering](notebooks/03_Feature_Engineering.ipynb)
4. [04 — Logistic-regression model and evaluation](notebooks/04_Machine_Learning.ipynb)

The dashboard is in [`dashboard/app.py`](dashboard/app.py). Metric calculations
are in [`src/analysis.py`](src/analysis.py), dataset preparation is in
[`src/sanitize_dataset.py`](src/sanitize_dataset.py), and model training and
evaluation are in [`src/train_model.py`](src/train_model.py).

## Data privacy

The original local CSV contains customer names, addresses, direct identifiers,
and precise location data. It is excluded from the public repository.
Downstream project code uses an allowlist of approved fields from
`dataset/APL_Logistics_sanitized.csv.gz`: names, direct IDs, addresses, and
precise locations are removed, and a random pseudonymous customer key is
created only for grouping customer contribution. That key is not a source
customer ID and is not a model feature.

Pseudonymized data is not guaranteed anonymous. Review applicable privacy and
data-use requirements before sharing or using the data for business decisions.

## Related research

Blattberg, R. C., Briesch, R., & Fox, E. J. (1995). “How Promotions Work.”
*Marketing Science*, 14(3 supplement), G122–G132.
[Read the paper / DOI](https://doi.org/10.1287/mksc.14.3.G122).

This review of sales-promotion research provides context for evaluating
discounts. It is not the source of this dataset and does not validate the
project's results.

## Project files

| File or folder | What it contains |
| --- | --- |
| `dashboard/` | Streamlit dashboard |
| `src/analysis.py` | Customer, product, KPI, and discount summaries |
| `src/sanitize_dataset.py` | Creation of the privacy-filtered dataset |
| `src/train_model.py` | Model training and held-out evaluation |
| `src/predict.py` | Helper for scoring feature rows with the trained model |
| `notebooks/` | Reproducible analysis and ML learning notebooks |
| `reports/model_evaluation.json` | Saved evaluation metrics |
| `requirements.txt` | Python package dependencies |

## Research, attribution, and limits

The project uses the `APL_Logistics.csv` file supplied for this work. Its
original source, license, and right to redistribute were not included with the
file. Its relationship to APL Logistics has not been independently verified.
Do not present exploratory calculations as audited company financial results.

The project does not include a personal internship experience or feedback
testimonial. Add one only if you have an authorized link or approved content.
