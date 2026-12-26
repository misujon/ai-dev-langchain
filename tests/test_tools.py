"""Offline unit tests for ``crypto_agent.tools``.

Exercises ``.invoke(...)`` on all three LangChain tools using synthetic
provider clients, deterministic RNG, and deterministic UTC clock.
"""

from __future__ import annotations

import json
import random
import unittest
from datetime import UTC, datetime
from typing import Any

from crypto_agent.providers import ProviderError
from crypto_agent.tools import create_crypto_tools

FIXED_UTC = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)


class _StubFreeCryptoClient:
    """Injectable fake FreeCryptoAPI client for tool contract tests."""

    def __init__(
        self,
        *,
        list_payload: Any = None,
        data_payload: Any = None,
        list_error: Exception | None = None,
        data_error: Exception | None = None,
    ) -> None:
        self.list_payload = list_payload
        self.data_payload = data_payload
        self.list_error = list_error
        self.data_error = data_error
        self.data_calls: list[str] = []

    def get_crypto_list(self) -> Any:
        if self.list_error is not None:
            raise self.list_error
        return self.list_payload

    def get_crypto_data(self, symbol: str) -> Any:
        self.data_calls.append(symbol)
        if self.data_error is not None:
            raise self.data_error
        return self.data_payload


class _StubNewsClient:
    """Injectable fake NewsAPI adapter for tool contract tests."""

    def __init__(
        self,
        *,
        payload: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.payload = payload
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def get_everything(self, query: str, **kwargs: Any) -> Any:
        self.calls.append({"query": query, **kwargs})
        if self.error is not None:
            raise self.error
        return self.payload


def _build_tools(
    fc_client: _StubFreeCryptoClient | None = None,
    news_client: _StubNewsClient | None = None,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    tools = create_crypto_tools(
        fc_client or _StubFreeCryptoClient(),
        news_client or _StubNewsClient(),
        rng=random.Random(seed),
        clock=lambda: FIXED_UTC,
    )
    return {t.name: t for t in tools}


class TestCryptoListTool(unittest.TestCase):
    """Verify ``crypto_list_tool`` contract, envelopes, bounds, and modes."""

    def test_direct_array_with_alternate_keys_and_malformed_entries(self) -> None:
        fc = _StubFreeCryptoClient(
            list_payload=[
                {"symbol": "btc", "name": "Bitcoin"},
                {"Symbol": "ETH", "Name": "Ethereum"},
                {"ticker": "SOL", "name": "Solana"},
                {"symbol": "BTC", "name": "Duplicate Bitcoin"},
                {"symbol": "", "name": "Blank Symbol"},
                {"symbol": "NO_NAME"},
                "not-a-dict",
                42,
            ]
        )
        list_tool = _build_tools(fc)["crypto_list_tool"]

        raw = list_tool.invoke({"limit": 10})
        doc = json.loads(raw)

        self.assertTrue(doc["status"])
        self.assertEqual(doc["provider"], "freecryptoapi")
        self.assertEqual(doc["retrieved_at_utc"], "2026-12-27T12:00:00Z")
        self.assertFalse(doc["randomized"])
        self.assertEqual(doc["returned"], 3)
        self.assertEqual(doc["available_valid"], 3)
        self.assertEqual(
            doc["coins"],
            [
                {"symbol": "BTC", "name": "Bitcoin"},
                {"symbol": "ETH", "name": "Ethereum"},
                {"symbol": "SOL", "name": "Solana"},
            ],
        )

    def test_envelope_and_randomize_samples_before_truncation(self) -> None:
        coins = [{"symbol": f"C{i}", "name": f"Coin {i}"} for i in range(1, 21)]
        fc = _StubFreeCryptoClient(list_payload={"status": "success", "symbols": coins})
        list_tool = _build_tools(fc, seed=7)["crypto_list_tool"]

        seq_doc = json.loads(list_tool.invoke({"limit": 5, "randomize": False}))
        rand_doc = json.loads(list_tool.invoke({"limit": 5, "randomize": True}))

        seq_symbols = [c["symbol"] for c in seq_doc["coins"]]
        rand_symbols = [c["symbol"] for c in rand_doc["coins"]]

        self.assertEqual(seq_symbols, ["C1", "C2", "C3", "C4", "C5"])
        self.assertTrue(rand_doc["randomized"])
        self.assertEqual(len(rand_symbols), 5)
        self.assertEqual(len(set(rand_symbols)), 5)
        # Random sampling draws from the full 20-coin list before truncation.
        self.assertTrue(any(sym not in seq_symbols for sym in rand_symbols))

    def test_invalid_limit_bounds_and_unsupported_schema(self) -> None:
        list_tool = _build_tools(_StubFreeCryptoClient(list_payload={"foo": "bar"}))[
            "crypto_list_tool"
        ]

        for bad_limit in (0, -3, 101):
            doc = json.loads(list_tool.invoke({"limit": bad_limit}))
            self.assertFalse(doc["status"])
            self.assertEqual(doc["error_code"], "invalid_limit")

        schema_doc = json.loads(list_tool.invoke({"limit": 5}))
        self.assertFalse(schema_doc["status"])
        self.assertEqual(schema_doc["error_code"], "unsupported_schema")


class TestCryptoDataTool(unittest.TestCase):
    """Verify ``crypto_data_tool`` contract, zero-vs-null, and mismatch rejection."""

    def test_preserves_provider_fields_zero_vs_null_without_assuming_price_usd(
        self,
    ) -> None:
        fc = _StubFreeCryptoClient(
            data_payload={
                "status": "success",
                "symbols": [
                    {
                        "symbol": "BTC",
                        "last": "95000.50",
                        "lowest": 0,
                        "daily_change_percentage": 0.0,
                        "market_cap": None,
                        "currency": "USD",
                        "date": "2026-12-26 23:55:00",
                    }
                ],
            }
        )
        data_tool = _build_tools(fc)["crypto_data_tool"]

        doc = json.loads(data_tool.invoke({"symbol": "  btc  "}))

        self.assertTrue(doc["status"])
        self.assertEqual(doc["provider"], "freecryptoapi")
        self.assertEqual(doc["retrieved_at_utc"], "2026-12-27T12:00:00Z")
        self.assertEqual(fc.data_calls, ["BTC"])
        self.assertEqual(doc["requested_symbol"], "BTC")
        self.assertEqual(doc["returned_symbol"], "BTC")
        self.assertEqual(doc["currency"], "USD")
        self.assertEqual(doc["source_time"], "2026-12-26 23:55:00")
        self.assertNotIn("priceUsd", doc["fields"])
        self.assertEqual(doc["available_metrics"]["last"], "95000.50")
        # Zero must stay distinct from None (null).
        self.assertEqual(doc["available_metrics"]["lowest"], 0)
        self.assertIsNotNone(doc["available_metrics"]["lowest"])
        self.assertEqual(doc["available_metrics"]["daily_change_percentage"], 0.0)
        self.assertIsNone(doc["available_metrics"]["market_cap"])

    def test_rejects_mismatched_coin_and_unknown_symbol(self) -> None:
        mismatch_fc = _StubFreeCryptoClient(
            data_payload={
                "status": "success",
                "symbols": [{"symbol": "ETH", "last": "3200.0"}],
            }
        )
        mismatch_tool = _build_tools(mismatch_fc)["crypto_data_tool"]
        mismatch_doc = json.loads(mismatch_tool.invoke({"symbol": "BTC"}))
        self.assertFalse(mismatch_doc["status"])
        self.assertEqual(mismatch_doc["error_code"], "symbol_mismatch")

        unknown_fc = _StubFreeCryptoClient(
            data_error=ProviderError(
                "freecryptoapi",
                "empty_result",
                "FreeCryptoAPI returned no market data for symbol FAKECOIN.",
            )
        )
        unknown_tool = _build_tools(unknown_fc)["crypto_data_tool"]
        unknown_doc = json.loads(unknown_tool.invoke({"symbol": "FAKECOIN"}))
        self.assertFalse(unknown_doc["status"])
        self.assertEqual(unknown_doc["error_code"], "empty_result")

    def test_rejects_invalid_symbol_and_sanitizes_nan(self) -> None:
        nan_fc = _StubFreeCryptoClient(
            data_payload={"symbol": "BTC", "last": float("nan"), "volume": 0}
        )
        data_tool = _build_tools(nan_fc)["crypto_data_tool"]

        for bad_sym in ("", "   ", "BTC ETH"):
            err_doc = json.loads(data_tool.invoke({"symbol": bad_sym}))
            self.assertFalse(err_doc["status"])
            self.assertEqual(err_doc["error_code"], "invalid_symbol")

        raw = data_tool.invoke({"symbol": "BTC"})
        doc = json.loads(raw)
        self.assertTrue(doc["status"])
        self.assertIsNone(doc["available_metrics"]["last"])
        self.assertEqual(doc["available_metrics"]["volume"], 0)


class TestCryptoNewsTool(unittest.TestCase):
    """Verify ``crypto_news_tool`` contract, deduplication, bounds, and shortages."""

    def test_returns_exact_count_and_deduplicates_links(self) -> None:
        news_client = _StubNewsClient(
            payload={
                "status": "ok",
                "totalResults": 50,
                "articles": [
                    {
                        "title": "Ethereum upgrade milestone",
                        "source": {"id": None, "name": "CoinDesk"},
                        "url": "https://example.test/eth-1",
                        "publishedAt": "2026-12-26T15:00:00Z",
                    },
                    {
                        "title": "Ethereum upgrade milestone (duplicate link)",
                        "source": {"id": None, "name": "Mirror"},
                        "url": "https://example.test/eth-1/",
                        "publishedAt": "2026-12-26T14:59:00Z",
                    },
                    {
                        "title": "ETH staking trends",
                        "source": {"id": None, "name": "The Block"},
                        "url": "https://example.test/eth-2",
                        "publishedAt": "2026-12-26T12:00:00Z",
                    },
                    {
                        "title": "Layer-2 fees drop",
                        "source": {"id": None, "name": "Decrypt"},
                        "url": "https://example.test/eth-3",
                        "publishedAt": "2026-12-26T10:00:00Z",
                    },
                    {
                        "title": "Fourth article should be excluded by max_items=3",
                        "source": {"id": None, "name": "Reuters"},
                        "url": "https://example.test/eth-4",
                        "publishedAt": "2026-12-26T08:00:00Z",
                    },
                ],
            }
        )
        news_tool = _build_tools(news_client=news_client)["crypto_news_tool"]

        doc = json.loads(news_tool.invoke({"query": " Ethereum ", "max_items": 3}))

        self.assertTrue(doc["status"])
        self.assertEqual(doc["provider"], "newsapi")
        self.assertEqual(doc["retrieved_at_utc"], "2026-12-27T12:00:00Z")
        self.assertEqual(doc["totalResults"], 50)
        self.assertEqual(doc["returned"], 3)
        self.assertFalse(doc["shortage"])
        self.assertIsNone(doc["shortage_note"])
        self.assertEqual(
            [a["url"] for a in doc["articles"]],
            [
                "https://example.test/eth-1",
                "https://example.test/eth-2",
                "https://example.test/eth-3",
            ],
        )
        self.assertEqual(doc["articles"][0]["source"], "CoinDesk")
        self.assertEqual(
            news_client.calls[0],
            {
                "query": "Ethereum",
                "language": "en",
                "sort_by": "publishedAt",
                "page": 1,
                "allow_empty": True,
            },
        )

    def test_reports_shortage_when_fewer_articles_available(self) -> None:
        news_client = _StubNewsClient(
            payload={
                "status": "ok",
                "totalResults": 1,
                "articles": [
                    {
                        "title": "Only one article",
                        "source": {"name": "Desk"},
                        "url": "https://example.test/only-1",
                        "publishedAt": "2026-12-25T10:00:00Z",
                    }
                ],
            }
        )
        news_tool = _build_tools(news_client=news_client)["crypto_news_tool"]

        doc = json.loads(news_tool.invoke({"query": "RareCoin", "max_items": 5}))

        self.assertTrue(doc["status"])
        self.assertEqual(doc["returned"], 1)
        self.assertTrue(doc["shortage"])
        self.assertIsNotNone(doc["shortage_note"])

    def test_invalid_query_and_max_items_bounds(self) -> None:
        news_tool = _build_tools()["crypto_news_tool"]

        blank_doc = json.loads(news_tool.invoke({"query": "   ", "max_items": 3}))
        self.assertFalse(blank_doc["status"])
        self.assertEqual(blank_doc["error_code"], "invalid_query")

        for bad_max in (0, -1, 11):
            err_doc = json.loads(
                news_tool.invoke({"query": "bitcoin", "max_items": bad_max})
            )
            self.assertFalse(err_doc["status"])
            self.assertEqual(err_doc["error_code"], "invalid_max_items")

    def test_news_modes_default_invocation_and_text_truncation(self) -> None:
        long_desc = "A" * 400
        long_content = "B" * 700
        news_client = _StubNewsClient(
            payload={
                "status": "ok",
                "totalResults": 99,
                "articles": [
                    {
                        "title": "Crypto overview",
                        "source": {"name": "Desk"},
                        "url": "https://example.test/c1",
                        "publishedAt": "2026-12-26T00:00:00Z",
                        "description": long_desc,
                        "content": long_content,
                    }
                ],
            }
        )
        news_tool = _build_tools(news_client=news_client)["crypto_news_tool"]

        # Default empty invocation works (query="crypto", mode="top", max_items=5).
        default_doc = json.loads(news_tool.invoke({}))
        self.assertTrue(default_doc["status"])
        self.assertEqual(default_doc["query"], "crypto")
        self.assertEqual(default_doc["mode"], "top")
        self.assertEqual(default_doc["totalResults"], 99)
        self.assertEqual(default_doc["returned"], 1)
        self.assertLessEqual(len(default_doc["articles"][0]["description"]), 300)
        self.assertLessEqual(len(default_doc["articles"][0]["content"]), 500)

        # Verify exact NewsAPI sort_by mapping for all 4 modes.
        expected_sorts = {
            "top": "publishedAt",
            "latest": "publishedAt",
            "relevant": "relevancy",
            "popular": "popularity",
        }
        for mode, expected_sort in expected_sorts.items():
            doc = json.loads(
                news_tool.invoke({"query": "ethereum", "mode": mode, "max_items": 2})
            )
            self.assertTrue(doc["status"])
            self.assertEqual(doc["mode"], mode)
            self.assertEqual(news_client.calls[-1]["sort_by"], expected_sort)

        # Invalid mode returns a friendly validation error.
        invalid_doc = json.loads(
            news_tool.invoke({"query": "ethereum", "mode": "unsupported"})
        )
        self.assertFalse(invalid_doc["status"])
        self.assertEqual(invalid_doc["error_code"], "invalid_mode")


if __name__ == "__main__":
    unittest.main()
