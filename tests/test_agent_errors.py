import unittest
from types import SimpleNamespace

from stock_agent.agent.client import (
    _DECLS,
    _classify_provider_error,
    _prepared_dataset,
)


class ProviderErrorMappingTests(unittest.TestCase):
    def test_maps_provider_quota_errors_to_retryable_rate_limit(self):
        error = _classify_provider_error(SimpleNamespace(
            code=429,
            status="RESOURCE_EXHAUSTED",
            message="quota exceeded",
        ))

        self.assertEqual(error.code, "provider_rate_limited")
        self.assertEqual(error.http_status, 429)
        self.assertTrue(error.retryable)
        self.assertIn("quota", str(error).lower())

    def test_maps_unavailable_model_errors_to_retryable_service_unavailable(self):
        error = _classify_provider_error(SimpleNamespace(
            code=503,
            status="UNAVAILABLE",
            message="model is overloaded",
        ))

        self.assertEqual(error.code, "model_unavailable")
        self.assertEqual(error.http_status, 503)
        self.assertTrue(error.retryable)

    def test_maps_rejected_requests_to_actionable_client_error(self):
        error = _classify_provider_error(SimpleNamespace(
            code=400,
            status="INVALID_ARGUMENT",
            message="unsupported request",
        ))

        self.assertEqual(error.code, "model_rejected_request")
        self.assertEqual(error.http_status, 422)
        self.assertFalse(error.retryable)

    def test_agent_does_not_get_redundant_symbol_or_dataset_tools(self):
        tool_names = {declaration.name for declaration in _DECLS}

        self.assertNotIn("find_symbols", tool_names)
        self.assertNotIn("fetch_dataset", tool_names)

    def test_local_analysis_uses_the_prepared_dataset_for_a_symbol(self):
        prepared = object()

        symbol, data = _prepared_dataset(
            "M&M", {"M&M.NS": prepared, "RELIANCE.NS": object()}
        )

        self.assertEqual(symbol, "M&M.NS")
        self.assertIs(data, prepared)


if __name__ == "__main__":
    unittest.main()
