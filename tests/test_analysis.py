import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.analysis import calculate_kpis, customer_summary, discount_summary
from src.preprocessing import FEATURE_COLUMNS, SAFE_DATA_COLUMNS, load_dataset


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
        self.assertNotIn("Customer Fname", loaded.columns)
        self.assertNotIn("Customer Street", loaded.columns)

    def test_model_features_exclude_customer_key_and_profit_outcomes(self):
        self.assertNotIn("Customer Key", FEATURE_COLUMNS)
        self.assertNotIn("Order Profit Per Order", FEATURE_COLUMNS)
        self.assertNotIn("Order Item Profit Ratio", FEATURE_COLUMNS)


if __name__ == "__main__":
    unittest.main()
