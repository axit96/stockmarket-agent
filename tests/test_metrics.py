import unittest

import pandas as pd

from stock_agent.data.metrics import calculate_stock_metrics


class CalculateStockMetricsTests(unittest.TestCase):
    def test_sorts_rows_and_calculates_close_change_and_full_window_smas(self):
        dates = pd.date_range("2025-01-01", periods=220)
        data = pd.DataFrame({
            "Date": dates[::-1],
            "Close": range(220, 0, -1),
        })

        result = calculate_stock_metrics(data, "TEST.NS")

        self.assertEqual(result["as_of"], dates[-1].date().isoformat())
        self.assertEqual(result["close"], 220.0)
        self.assertEqual(result["daily_change_pct"], 0.46)
        self.assertEqual(result["sma_50"], 195.5)
        self.assertEqual(result["sma_200"], 120.5)

    def test_leaves_sma_unavailable_until_full_window_exists(self):
        data = pd.DataFrame({"Close": range(1, 50)})

        result = calculate_stock_metrics(data, "TEST.NS")

        self.assertIsNone(result["sma_50"])
        self.assertIsNone(result["sma_200"])


if __name__ == "__main__":
    unittest.main()
