import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.analysis import (
    brief_kpis,
    calculate_kpis,
    customer_summary,
    customer_tiers,
    discount_summary,
    group_summary,
    high_sales_low_margin,
    key_findings,
    validation_summary,
    what_if_discount_cap,
)
from src.preprocessing import (
    FEATURE_COLUMNS,
    LATE_FEATURE_COLUMNS,
    SAFE_DATA_COLUMNS,
    load_dataset,
)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "Customer Key": ["c1", "c1", "c2"],
                "Customer Segment": ["Consumer", "Consumer", "Corporate"],
                "Order Status": ["COMPLETE", "COMPLETE", "PENDING"],
                "Sales": [100.0, 50.0, 40.0],
                "Order Item Total": [90.0, 50.0, 36.0],
                "Order Profit Per Order": [20.0, -5.0, 4.0],
                "Order Item Discount": [10.0, 0.0, 4.0],
                "Order Item Discount Rate": [0.1, 0.0, 0.1],
                "Order Item Product Price": [100.0, 50.0, 40.0],
                "Order Item Quantity": [1, 1, 1],
                "Category Name": ["A", "A", "B"],
                "Product Name": ["P1", "P1", "P2"],
                "Market": ["M1", "M1", "M2"],
                "Order Region": ["R1", "R1", "R2"],
                "Shipping Mode": ["Standard", "Standard", "Express"],
                "Type": ["DEBIT", "DEBIT", "CASH"],
                "Late_delivery_risk": [1, 0, 1],
                "Order Country": ["Francia", "Francia", "Ghana"],
            }
        )

    def test_kpis_use_net_sales_and_line_level_loss_rate(self):
        result = calculate_kpis(self.frame)
        self.assertEqual(result["order_lines"], 3)
        self.assertEqual(result["customers"], 2)
        self.assertEqual(result["net_sales"], 176.0)
        self.assertEqual(result["profit"], 19.0)
        self.assertAlmostEqual(result["profit_margin"], 19 / 176)
        self.assertAlmostEqual(result["loss_line_rate"], 1 / 3)

    def test_customer_summary_ranks_by_total_profit(self):
        result = customer_summary(self.frame)
        self.assertEqual(result.iloc[0]["Customer Key"], "c1")
        self.assertEqual(result.iloc[0]["order_lines"], 2)
        self.assertEqual(result.iloc[0]["profit"], 15.0)

    def test_discount_summary_exposes_loss_rate_per_band(self):
        result = discount_summary(self.frame)
        zero_to_five = result.loc[result["discount_band"].eq("0-5%")].iloc[0]
        five_to_ten = result.loc[result["discount_band"].eq("5-10%")].iloc[0]
        self.assertEqual(zero_to_five["order_lines"], 1)
        self.assertEqual(zero_to_five["loss_line_rate"], 1.0)
        self.assertEqual(five_to_ten["order_lines"], 2)

    def test_loader_does_not_read_or_return_unapproved_columns(self):
        row = self.frame.iloc[0].to_dict()
        row["Customer Fname"] = "Must not be loaded"
        row["Customer Street"] = "Must not be loaded"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.csv"
            pd.DataFrame([row]).to_csv(path, index=False)
            loaded = load_dataset(path)
        self.assertEqual(list(loaded.columns), SAFE_DATA_COLUMNS)
        self.assertEqual(loaded["Order Country"].iloc[0], "France")
        self.assertNotIn("Customer Fname", loaded.columns)
        self.assertNotIn("Customer Street", loaded.columns)

    def test_model_features_exclude_customer_key_and_profit_outcomes(self):
        self.assertNotIn("Customer Key", FEATURE_COLUMNS)
        self.assertNotIn("Order Profit Per Order", FEATURE_COLUMNS)
        self.assertNotIn("Order Item Profit Ratio", FEATURE_COLUMNS)

    def test_late_features_exclude_target_and_after_delivery_fields(self):
        for column in [
            "Late_delivery_risk",
            "Delivery Status",
            "Days for shipping (real)",
            "Order Profit Per Order",
            "Customer Key",
        ]:
            self.assertNotIn(column, LATE_FEATURE_COLUMNS)

    def test_group_summary_reports_margin_and_loss_rate(self):
        result = group_summary(self.frame, "Market").set_index("Market")
        self.assertAlmostEqual(result.loc["M1", "profit_margin"], 15 / 140)
        self.assertEqual(result.loc["M1", "loss_line_rate"], 0.5)
        self.assertEqual(result.index[0], "M1")

    def test_brief_kpis(self):
        result = brief_kpis(self.frame)
        self.assertAlmostEqual(result["customer_value_index"], 19 / 2)
        self.assertAlmostEqual(result["category_margin"], (15 / 140 + 4 / 36) / 2)
        # The only undiscounted line lost money, so there is no margin to lose.
        self.assertIsNone(result["discount_impact_ratio"])

    def test_what_if_cap_turns_removed_discount_into_profit(self):
        result = what_if_discount_cap(self.frame, 0.05)
        self.assertEqual(result["affected_lines"], 2)
        # Discounts of 10 and 4 fall to 5 and 2, adding 7 to a profit of 19.
        self.assertAlmostEqual(result["profit_after"], 26.0)
        self.assertAlmostEqual(result["margin_after"], 26 / 183)
        at_break_even = what_if_discount_cap(
            self.frame, 0.05, result["break_even_loss"]
        )
        self.assertAlmostEqual(at_break_even["profit_after"], 19.0)

    def test_customer_tiers_put_unprofitable_customers_in_low(self):
        customers = pd.DataFrame({"profit": [50.0, 20.0, 10.0, 5.0, -1.0]})
        self.assertEqual(
            customer_tiers(customers)["value_tier"].tolist(),
            ["High", "Medium", "Medium", "Medium", "Low"],
        )

    def test_high_sales_low_margin_needs_both_conditions(self):
        summary = pd.DataFrame(
            {"net_sales": [100, 90, 10, 5], "profit_margin": [0.05, 0.2, 0.01, 0.01]}
        )
        result = high_sales_low_margin(summary, 0.12)
        self.assertEqual(result["net_sales"].tolist(), [100])

    def test_validation_counts_bad_records(self):
        self.frame.loc[0, "Order Item Total"] = 95.0
        result = validation_summary(self.frame).set_index("check")["records"]
        self.assertEqual(result["Sales minus discount does not equal net sales"], 1)
        self.assertEqual(result["Zero or negative sales"], 0)

    def test_key_findings_separate_gains_from_losses(self):
        result = key_findings(self.frame)
        self.assertEqual(result["gains"], 24.0)
        self.assertEqual(result["losses"], 5.0)
        self.assertEqual(result["losing_products"], 0)


if __name__ == "__main__":
    unittest.main()
