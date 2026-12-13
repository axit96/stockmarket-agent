import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mplfinance
import pandas as pd

from stock_agent.agent.controller import (
    _generate_candlestick_chart,
    _generate_comparison_chart,
    _monthly_candles,
    run_query,
)


class AutomaticChartTests(unittest.TestCase):
    def setUp(self):
        self.metrics = [
            {"symbol": "TEST.NS", "company_name": "Test Company Limited"},
            {"symbol": "OTHER.NS", "company_name": "Other Company Limited"},
        ]

    def _run_query_with_chart_mock(self, symbols, metrics, instruction, chart_helper):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "chart.png"

            def write_chart(*args):
                output.write_bytes(b"chart")

            with patch(
                "stock_agent.agent.controller._ensure_datasets",
                return_value=("summary", symbols, metrics),
            ), patch(
                "stock_agent.agent.controller.run_agent",
                return_value={"text": "analysis", "turns": 1},
            ), patch(
                chart_helper,
                side_effect=write_chart,
            ) as generate_chart:
                result = run_query(instruction, out_path=str(output))

        return result, generate_chart

    def test_single_stock_always_generates_candlestick_chart(self):
        result, generate_chart = self._run_query_with_chart_mock(
            ["TEST.NS"], self.metrics[:1], "Analyze TEST.NS",
            "stock_agent.agent.controller._generate_candlestick_chart",
        )

        self.assertEqual(result["chart_type"], "candlestick")
        self.assertTrue(result["chart"].endswith("chart.png"))
        generate_chart.assert_called_once()

    def test_multiple_stocks_always_generate_comparison_line_chart(self):
        result, generate_chart = self._run_query_with_chart_mock(
            ["TEST.NS", "OTHER.NS"], self.metrics, "Compare TEST and OTHER",
            "stock_agent.agent.controller._generate_comparison_chart",
        )

        self.assertEqual(result["chart_type"], "line")
        self.assertTrue(result["chart"].endswith("chart.png"))
        generate_chart.assert_called_once()

    def test_candlestick_renderer_uses_ohlc_and_50_200_smas(self):
        open_prices = list(range(10, 215))
        data = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=205),
            "Open": open_prices,
            "High": [price + 2 for price in open_prices],
            "Low": [price - 1 for price in open_prices],
            "Close": [
                price + 1 if index % 2 == 0 else price - 1
                for index, price in enumerate(open_prices)
            ],
            "Volume": range(100, 305),
        })
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "chart.png"
            with patch(
                "stock_agent.agent.controller._chart_dataset", return_value=data
            ), patch("mplfinance.plot", wraps=mplfinance.plot) as plot:
                _generate_candlestick_chart("TEST.NS", "Test Company", output)

            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 1000)
            png = output.read_bytes()
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            self.assertLess(struct.unpack(">I", png[16:20])[0], 5000)
            self.assertEqual(plot.call_args.kwargs["type"], "candle")
            self.assertEqual(plot.call_args.kwargs["style"], "yahoo")
            self.assertEqual(len(plot.call_args.kwargs["addplot"]), 2)
            chart_data = plot.call_args.args[0]
            self.assertLessEqual(len(chart_data), 12)
            self.assertEqual(len(chart_data), len(chart_data.index.to_period("M").unique()))

    def test_monthly_candles_aggregate_ohlcv_and_sample_daily_smas(self):
        frame = pd.DataFrame({
            "Open": [10, 12, 20],
            "High": [15, 14, 24],
            "Low": [9, 11, 18],
            "Close": [13, 12, 23],
            "Volume": [100, 150, 300],
        }, index=pd.to_datetime(["2026-01-02", "2026-01-05", "2026-02-02"]))

        monthly = _monthly_candles(frame)

        self.assertEqual(len(monthly), 2)
        self.assertEqual(
            monthly.loc[pd.Timestamp("2026-01-31"), ["Open", "High", "Low", "Close", "Volume"]]
            .tolist(),
            [10, 15, 9, 12, 250],
        )
        self.assertEqual(
            monthly.loc[pd.Timestamp("2026-02-28"), ["Open", "High", "Low", "Close", "Volume"]]
            .tolist(),
            [20, 24, 18, 23, 300],
        )

    def test_comparison_renderer_writes_a_line_chart(self):
        data = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=3),
            "Close": [10, 11, 12],
        })
        metrics = self.metrics
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison.png"
            with patch(
                "stock_agent.agent.controller._chart_dataset",
                side_effect=[data.copy(), data.copy()],
            ):
                _generate_comparison_chart(
                    ["TEST.NS", "OTHER.NS"], metrics, output
                )

            self.assertTrue(output.is_file())
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
