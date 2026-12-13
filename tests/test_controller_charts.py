import argparse
import contextlib
import io
import struct
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import mplfinance
import pandas as pd

from stock_agent.agent.controller import (
    AnalysisDataError,
    AnalysisInputError,
    PreparedAnalysis,
    PreparedStock,
    _prepare_analysis,
    _requested_date_range,
    _run_query,
    run_query,
)
from stock_agent.charts import (
    _monthly_candles,
    generate_candlestick_chart,
    generate_comparison_chart,
)


class AutomaticChartTests(unittest.TestCase):
    def setUp(self):
        self.metrics = [
            {
                "symbol": "TEST.NS",
                "company_name": "Test Company Limited",
                "start_date": "2025-01-01",
                "as_of": "2026-01-01",
                "close": 20.0,
                "daily_change_pct": 1.0,
                "sma_50": 18.0,
                "sma_200": None,
                "return_52w": 5.0,
                "return_1y": 5.0,
                "return_3y": None,
                "return_5y": None,
            },
            {
                "symbol": "OTHER.NS",
                "company_name": "Other Company Limited",
                "start_date": "2025-01-01",
                "as_of": "2026-01-01",
                "close": 30.0,
                "daily_change_pct": -1.0,
                "sma_50": 28.0,
                "sma_200": None,
                "return_52w": 2.0,
                "return_1y": 2.0,
                "return_3y": None,
                "return_5y": None,
            },
        ]
        self.data = pd.DataFrame({
            "Date": pd.date_range("2025-01-01", periods=3),
            "Open": [10, 11, 12],
            "High": [11, 12, 13],
            "Low": [9, 10, 11],
            "Close": [10, 11, 12],
            "Volume": [100, 110, 120],
        })

    def _prepared_analysis(self, metrics):
        stocks = tuple(
            PreparedStock(stock, self.data.copy(), "test", Path("test.csv"))
            for stock in metrics
        )
        return PreparedAnalysis(stocks=stocks, summary="summary")

    def _run_query_with_chart_mock(self, symbols, metrics, instruction, chart_helper):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "chart.png"

            def write_chart(*args):
                args[-1].write_bytes(b"chart")

            with patch(
                "stock_agent.agent.controller._prepare_analysis",
                return_value=self._prepared_analysis(metrics),
            ), patch(
                "stock_agent.agent.controller.run_agent_loop",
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
            "stock_agent.agent.controller.generate_candlestick_chart",
        )

        self.assertEqual(result["chart_type"], "candlestick")
        self.assertTrue(result["chart"].endswith("chart.png"))
        generate_chart.assert_called_once()

    def test_multiple_stocks_always_generate_comparison_line_chart(self):
        result, generate_chart = self._run_query_with_chart_mock(
            ["TEST.NS", "OTHER.NS"], self.metrics, "Compare TEST and OTHER",
            "stock_agent.agent.controller.generate_comparison_chart",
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
            with patch("mplfinance.plot", wraps=mplfinance.plot) as plot:
                generate_candlestick_chart(
                    data, "TEST.NS", "Test Company", output
                )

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
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison.png"
            generate_comparison_chart(
                [
                    ("TEST.NS", "Test Company", data.copy()),
                    ("OTHER.NS", "Other Company", data.copy()),
                ],
                output,
            )

            self.assertTrue(output.is_file())
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_analysis_reuses_one_loaded_frame_for_model_and_chart(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "chart.png"

            def write_chart(data, *_args):
                self.assertIs(data, self.data)
                output.write_bytes(b"chart")

            with patch(
                "stock_agent.agent.controller.resolve_symbols",
                return_value=["TEST.NS"],
            ), patch(
                "stock_agent.agent.controller.fetch_dataset",
                return_value='{"ok": true, "file": "dataset.csv", '
                '"symbol": "TEST.NS", "source": "cache"}',
            ) as fetch, patch(
                "stock_agent.agent.controller.load_data",
                return_value=self.data,
            ) as load, patch(
                "stock_agent.agent.controller.run_agent_loop",
                return_value={"text": "analysis", "turns": 1},
            ) as agent, patch(
                "stock_agent.agent.controller.generate_candlestick_chart",
                side_effect=write_chart,
            ):
                run_query("Analyze TEST.NS", out_path=str(output))

            fetch.assert_called_once()
            load.assert_called_once()
            self.assertIs(
                agent.call_args.kwargs["datasets"]["TEST.NS"], self.data
            )

    def test_cli_delegates_to_shared_end_to_end_workflow(self):
        args = argparse.Namespace(
            model="test-model",
            out="chart.png",
            csv="prices.csv",
            max_turns=4,
        )
        result = {
            "symbols": ["TEST.NS"],
            "summary": "ready",
            "text": "analysis",
            "chart": "/tmp/chart.png",
            "chart_error": None,
        }
        output = io.StringIO()

        with patch("stock_agent.agent.controller.run_query", return_value=result) as query:
            with contextlib.redirect_stdout(output):
                exit_code = _run_query("Analyze TEST.NS", args)

        self.assertEqual(exit_code, 0)
        query.assert_called_once_with(
            "Analyze TEST.NS",
            model="test-model",
            out_path="chart.png",
            csv_override="prices.csv",
            max_turns=4,
        )
        self.assertIn("Chart saved to: /tmp/chart.png", output.getvalue())

    def test_unresolved_symbol_does_not_fall_back_to_default_stock(self):
        with patch("stock_agent.agent.controller.resolve_symbols", return_value=[]):
            with self.assertRaises(AnalysisInputError):
                _prepare_analysis("analyze this stock", None)

    def test_explicit_and_relative_date_ranges_are_resolved_by_controller(self):
        self.assertEqual(
            _requested_date_range("Analyze TEST.NS from 2020 to 2022"),
            ("2020-01-01", "2023-01-01"),
        )
        self.assertEqual(
            _requested_date_range(
                "Analyze TEST.NS for the last 3 years",
                today=date(2026, 1, 1),
            ),
            ("2023-01-01", None),
        )
        self.assertEqual(
            _requested_date_range("Analyze TEST.NS"),
            (None, None),
        )

    def test_controller_passes_explicit_range_to_dataset_service(self):
        with patch(
            "stock_agent.agent.controller.resolve_symbols",
            return_value=["TEST.NS"],
        ), patch(
            "stock_agent.agent.controller.fetch_dataset",
            return_value='{"ok": true, "file": "dataset.csv", '
            '"symbol": "TEST.NS", "source": "cache"}',
        ) as fetch, patch(
            "stock_agent.agent.controller.load_data",
            return_value=self.data,
        ):
            _prepare_analysis(
                "Analyze TEST.NS from 2020 to 2022",
                None,
            )

        self.assertEqual(fetch.call_args.kwargs["start"], "2020-01-01")
        self.assertEqual(fetch.call_args.kwargs["end"], "2023-01-01")

    def test_comparison_fails_instead_of_silently_analyzing_one_stock(self):
        with patch(
            "stock_agent.agent.controller.resolve_symbols",
            return_value=["TEST.NS", "OTHER.NS"],
        ), patch(
            "stock_agent.agent.controller._prepare_stock",
            side_effect=[
                PreparedStock(self.metrics[0], self.data, "test", Path("test.csv")),
                RuntimeError("Yahoo unavailable"),
            ],
        ):
            with self.assertRaises(AnalysisDataError):
                _prepare_analysis("Compare TEST.NS and OTHER.NS", None)


if __name__ == "__main__":
    unittest.main()
