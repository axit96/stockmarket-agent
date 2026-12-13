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
)


class DatasetFreshnessTests(unittest.TestCase):
    def test_default_range_ends_today_and_covers_about_five_years(self):
        start, end = _default_date_range()

        self.assertEqual(end, (date.today() + timedelta(days=1)).isoformat())
        self.assertAlmostEqual(
            (date.fromisoformat(end) - date.fromisoformat(start)).days,
            365.25 * 5,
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
                find.assert_called_once_with("AAA.NS", "1d")
                download.assert_not_called()

        with patch("stock_agent.tools.dataset._find_local") as find:
            with patch("stock_agent.tools.dataset._download") as download:
                _load_dataset(
                    "AAA.NS", "1d", "2020-01-01", "2021-01-01", True
                )
                find.assert_not_called()
                download.assert_called_once()

    def test_prefers_the_freshest_matching_local_dataset(self):
        today = date.today()
        with tempfile.TemporaryDirectory() as directory:
            artifacts = Path(directory) / "artifacts"
            cache = Path(directory) / "cache"
            artifacts.mkdir()
            cache.mkdir()
            older = artifacts / "AAA_5Y_1d.csv"
            newer = artifacts / "AAA_7Y_1d.csv"
            pd.DataFrame({
                "Date": [today - timedelta(days=5)],
                "Close": [100],
            }).to_csv(older, index=False)
            pd.DataFrame({
                "Date": [today - timedelta(days=1)],
                "Close": [101],
            }).to_csv(newer, index=False)

            with patch("stock_agent.tools.dataset.STORE_ARTIFACTS", artifacts):
                with patch("stock_agent.tools.dataset.STORE_CACHE", cache):
                    self.assertEqual(_find_local("AAA.NS", "1d"), newer)


if __name__ == "__main__":
    unittest.main()
