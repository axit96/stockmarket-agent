import asyncio
import importlib
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

from starlette.responses import JSONResponse

from stock_agent.agent.client import AgentRequestError
from stock_agent.web.app import AnalyzeRequest, analyze, app

web_app = importlib.import_module("stock_agent.web.app")


class WebErrorResponseTests(unittest.TestCase):
    def test_health_route_is_registered(self):
        routes = {route.path for route in app.routes}

        self.assertIn("/health", routes)
        self.assertNotIn("/healthz", routes)

    def test_production_startup_rejects_missing_authentication(self):
        async def start_production():
            with patch.object(web_app, "APP_ENV", "production"):
                with patch.object(web_app, "AUTH_ENABLED", False):
                    async with web_app.lifespan(app):
                        pass

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaisesRegex(RuntimeError, "APP_USERNAME and APP_PASSWORD"):
                asyncio.run(start_production())

    def test_production_startup_rejects_in_process_code_execution(self):
        async def start_production():
            with patch.object(web_app, "APP_ENV", "production"):
                with patch.object(web_app, "AUTH_ENABLED", True):
                    with patch.object(web_app, "CODE_EXECUTION", True):
                        async with web_app.lifespan(app):
                            pass

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaisesRegex(RuntimeError, "not allowed in production"):
                asyncio.run(start_production())

    def test_provider_quota_failure_returns_structured_retryable_error(self):
        error = AgentRequestError(
            "provider_rate_limited",
            "Gemini rate limit or quota reached.",
            http_status=429,
            retryable=True,
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch(
                "stock_agent.web.app.run_in_threadpool",
                new_callable=AsyncMock,
                side_effect=error,
            ):
                response = asyncio.run(
                    analyze(AnalyzeRequest(instruction="Analyze AAPL"), None)
                )

        self.assertIsInstance(response, JSONResponse)
        self.assertEqual(response.status_code, 429)
        self.assertEqual(json.loads(response.body), {
            "ok": False,
            "error": {
                "code": "provider_rate_limited",
                "message": "Gemini rate limit or quota reached.",
                "retryable": True,
            },
        })

    def test_analysis_response_exposes_deterministic_historical_returns(self):
        metrics = {
            "symbol": "TEST.NS",
            "company_name": "Test Company",
            "start_date": "2020-01-01",
            "as_of": "2026-01-01",
            "close": 100.0,
            "daily_change_pct": 1.0,
            "sma_50": 98.0,
            "sma_200": 95.0,
            "return_52w": 10.0,
            "return_1y": 10.0,
            "return_3y": 30.0,
            "return_5y": 50.0,
        }
        result = {
            "text": "analysis",
            "symbols": ["TEST.NS"],
            "stock_metrics": [metrics],
            "chart": None,
            "chart_type": "candlestick",
            "chart_error": None,
            "turns": 1,
            "elapsed_s": 0.1,
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch(
                "stock_agent.web.app.run_in_threadpool",
                new_callable=AsyncMock,
                return_value=result,
            ):
                response = asyncio.run(
                    analyze(AnalyzeRequest(instruction="Analyze TEST.NS"), None)
                )

        self.assertEqual(response.stock_metrics[0].return_52w, 10.0)
        self.assertEqual(response.stock_metrics[0].return_5y, 50.0)


if __name__ == "__main__":
    unittest.main()
