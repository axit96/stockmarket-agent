import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from stock_agent.tools.dataset import (
    _default_date_range,
    _find_local,
    _is_fresh_local,
    _load_dataset,
    _range_metadata_path,
    cache_path_for,
)


class DatasetFreshnessTests(unittest.TestCase):
    def test_default_range_ends_tomorrow_and_covers_about_ten_years(self):
        start, end = _default_date_range()

        self.assertEqual(end, (date.today() + timedelta(days=1)).isoformat())
        self.assertAlmostEqual(
            (date.fromisoformat(end) - date.fromisoformat(start)).days,
            365.25 * 10,
            delta=2,
        )

    def test_rejects_stale_daily_cache_and_accepts_recent_close(self):
        today = date.today()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            pd.DataFrame({"Date": [today - timedelta(days=5)], "Close": [100]}).to_csv(
                path, index=False
            )
            self.assertTrue(_is_fresh_local(path, "1d", today))

            pd.DataFrame({"Date": [today - timedelta(days=8)], "Close": [100]}).to_csv(
                path, index=False
            )
            self.assertFalse(_is_fresh_local(path, "1d", today))

    def test_rejects_cache_without_a_date_column(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            pd.DataFrame({"Close": [100]}).to_csv(path, index=False)
            self.assertFalse(_is_fresh_local(path, "1d"))

    def test_default_dates_reuse_cache_but_explicit_dates_bypass_it(self):
        local_path = Path("/tmp/fresh-stock-data.csv")
        with patch("stock_agent.tools.dataset._find_local", return_value=local_path) as find:
            with patch("stock_agent.tools.dataset._download") as download:
                path, source = _load_dataset("AAA.NS", "1d", None, None, True)
                self.assertEqual(path, local_path)
                self.assertEqual(source, "cache")
                start, end = _default_date_range()
                find.assert_called_once_with("AAA.NS", "1d", start)
                download.assert_not_called()

        with patch("stock_agent.tools.dataset._find_local") as find:
            with patch("stock_agent.tools.dataset._download") as download:
                with patch("stock_agent.tools.dataset._write_range_metadata"):
                    _load_dataset("AAA.NS", "1d", "2020-01-01", "2021-01-01", True)
                find.assert_not_called()
                download.assert_called_once()

    def test_selects_ten_year_dataset_not_shorter_or_longer_data(self):
        today = date.today()
        start = today - timedelta(days=round(365.25 * 10))
        with tempfile.TemporaryDirectory() as directory:
            artifacts = Path(directory) / "artifacts"
            cache = Path(directory) / "cache"
            artifacts.mkdir()
            cache.mkdir()
            short = artifacts / "AAA_5Y_1d.csv"
            long = artifacts / "AAA_15Y_1d.csv"
            full = artifacts / "AAA_10Y_1d.csv"
            pd.DataFrame({
                "Date": [today - timedelta(days=round(365.25 * 5)), today - timedelta(days=1)],
                "Close": [100, 101],
            }).to_csv(short, index=False)
            pd.DataFrame({
                "Date": [today - timedelta(days=round(365.25 * 15)), today - timedelta(days=1)],
                "Close": [90, 101],
            }).to_csv(long, index=False)
            pd.DataFrame({
                "Date": [start, today - timedelta(days=1)],
                "Close": [100, 101],
            }).to_csv(full, index=False)

            with patch("stock_agent.tools.dataset.STORE_ARTIFACTS", artifacts):
                with patch("stock_agent.tools.dataset.STORE_CACHE", cache):
                    self.assertEqual(_find_local("AAA.NS", "1d"), full)

    def test_range_metadata_preserves_cache_for_a_shorter_listing_history(self):
        today = date.today()
        start, end = _default_date_range()
        with tempfile.TemporaryDirectory() as directory:
            artifacts = Path(directory) / "artifacts"
            cache = Path(directory) / "cache"
            artifacts.mkdir()
            cache.mkdir()
            path = cache / "AAA_10Y_1d.csv"
            pd.DataFrame({
                "Date": [today - timedelta(days=1)],
                "Close": [101],
            }).to_csv(path, index=False)
            _range_metadata_path(path).write_text(
                json.dumps({"requested_start": start, "requested_end": end}),
                encoding="utf-8",
            )

            with patch("stock_agent.tools.dataset.STORE_ARTIFACTS", artifacts):
                with patch("stock_agent.tools.dataset.STORE_CACHE", cache):
                    self.assertEqual(_find_local("AAA.NS", "1d", start), path)

    def test_explicit_ranges_get_distinct_cache_paths(self):
        first = cache_path_for(
            "AAA.NS", "1d", "2020-01-01", "2021-01-01", explicit_dates=True
        )
        second = cache_path_for(
            "AAA.NS", "1d", "2021-01-01", "2022-01-01", explicit_dates=True
        )

        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
