import unittest
from unittest.mock import patch

from stock_agent.data.symbols import company_name_for_symbol


class CompanyNameLookupTests(unittest.TestCase):
    def tearDown(self):
        company_name_for_symbol.cache_clear()

    def test_uses_yahoo_full_name_for_display(self):
        company_name_for_symbol.cache_clear()
        with patch(
            "stock_agent.data.symbols._probe_symbol",
            return_value={"symbol": "M&M.NS", "name": "Mahindra & Mahindra Limited"},
        ) as probe:
            name = company_name_for_symbol("M&M.NS")

        self.assertEqual(name, "Mahindra & Mahindra Limited")
        probe.assert_called_once_with("M&M.NS", timeout=3.0)


if __name__ == "__main__":
    unittest.main()
