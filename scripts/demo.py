"""One-turn diagnostic runner for the course demo scenarios.

Defaults strictly to offline fixtures so running ``scripts.demo`` never makes
external API calls unless ``--live`` is passed explicitly.

Usage:
    python -m scripts.demo --case list --trace
    python -m scripts.demo --case data --trace
    python -m scripts.demo --case news --trace
    python -m scripts.demo --case compare --trace
    python -m scripts.demo --case xrp-doge --trace
    python -m scripts.demo --case compare --live --trace
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, TextIO

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from crypto_agent.analyst import build_analyst
from crypto_agent.config import ConfigurationError, Settings, load_settings
from crypto_agent.graph import compile_react_graph, invoke_graph
from crypto_agent.providers import (
    FreeCryptoClient,
    NewsAPIClientAdapter,
    ProviderError,
    redact_sample,
    sanitize_text,
)
from crypto_agent.tools import create_crypto_tools

DEMO_QUESTIONS: dict[str, str] = {
    "list": "Show me five random cryptocurrencies and their symbols.",
    "data": "Give me current data for BTC and explain the key metrics in bullets.",
    "news": "Give me five recent articles on Ethereum, including titles and links.",
    "compare": (
        "Compare BTC and ETH with current data and three latest headlines each. "
        "Which looks stronger short-term? Keep it concise."
    ),
    "xrp-doge": (
        "Look at the most recent available news for both XRP and DOGE, "
        "retrieve their market information and compare their current market "
        "conditions. Which one appears stronger based on the available evidence?"
    ),
}

FIXTURE_UTC = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)


class FixtureFreeCryptoClient:
    """Deterministic offline FreeCryptoAPI fixture client."""

    def get_crypto_list(self) -> dict[str, Any]:
        return {
            "status": "success",
            "symbols": [
                {"symbol": "BTC", "name": "Bitcoin"},
                {"symbol": "ETH", "name": "Ethereum"},
                {"symbol": "SOL", "name": "Solana"},
                {"symbol": "ADA", "name": "Cardano"},
                {"symbol": "XRP", "name": "XRP"},
                {"symbol": "DOGE", "name": "Dogecoin"},
                {"symbol": "LINK", "name": "Chainlink"},
                {"symbol": "DOT", "name": "Polkadot"},
            ],
        }

    def get_crypto_data(self, symbol: str) -> dict[str, Any]:
        normalized = symbol.strip().upper()
        fixtures: dict[str, dict[str, Any]] = {
            "BTC": {
                "symbol": "BTC",
                "last": 95250.5,
                "lowest": 94100.0,
                "highest": 96120.0,
                "daily_change_percentage": 1.45,
                "currency": "USD",
                "date": "2026-12-26 23:55:00",
            },
            "ETH": {
                "symbol": "ETH",
                "last": 3420.25,
                "lowest": 3350.0,
                "highest": 3490.0,
                "daily_change_percentage": 0.85,
                "currency": "USD",
                "date": "2026-12-26 23:55:00",
            },
            "XRP": {
                "symbol": "XRP",
                "last": 2.35,
                "lowest": 2.21,
                "highest": 2.42,
                "daily_change_percentage": 3.2,
                "volume": 4100000000,
                "currency": "USD",
                "date": "2026-12-26 23:55:00",
            },
            "DOGE": {
                "symbol": "DOGE",
                "last": 0.34,
                "lowest": 0.33,
                "highest": 0.35,
                "daily_change_percentage": 0.6,
                "volume": 1900000000,
                "currency": "USD",
                "date": "2026-12-26 23:55:00",
            },
        }
        if normalized not in fixtures:
            raise ProviderError(
                "freecryptoapi",
                "empty_result",
                f"FreeCryptoAPI returned no market data for symbol {normalized}.",
            )
        return {"status": "success", "symbols": [fixtures[normalized]]}


class FixtureNewsClient:
    """Deterministic offline NewsAPI fixture client."""

    def get_everything(self, query: str, **kwargs: Any) -> dict[str, Any]:
        lowered = query.strip().lower()
        if "eth" in lowered:
            prefix, slug, desk = "Ethereum network milestone", "eth", "EthDesk"
        elif "btc" in lowered or "bitcoin" in lowered:
            prefix, slug, desk = "Bitcoin market report", "btc", "BtcDesk"
        elif "xrp" in lowered:
            prefix, slug, desk = "XRP liquidity update", "xrp", "XrpDesk"
        elif "doge" in lowered:
            prefix, slug, desk = "Dogecoin community update", "doge", "DogeDesk"
        else:
            return {"status": "ok", "totalResults": 0, "articles": []}

        articles = [
            {
                "title": f"{prefix} #{i}",
                "source": {"id": None, "name": f"{desk} {i}"},
                "url": f"https://example.test/{slug}-news-{i}",
                "publishedAt": f"2026-12-25T1{i}:00:00Z",
                "description": f"Summary coverage for {prefix} #{i}.",
                "content": f"Detailed reporting excerpt for {prefix} #{i}.",
            }
            for i in range(1, 6)
        ]
        return {
            "status": "ok",
            "totalResults": len(articles),
            "articles": articles,
        }


class ScriptedDemoModel:
    """Deterministic scripted model that routes real tools and cites their outputs."""

    def __init__(self, case: str) -> None:
        self.case = case
        self._step = 0

    def bind_tools(self, tools: list[Any]) -> ScriptedDemoModel:
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self._step += 1
        if self._step == 1:
            if self.case == "list":
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "crypto_list_tool",
                            "args": {"limit": 5, "randomize": True},
                            "id": "demo_call_list_1",
                        }
                    ],
                )
            if self.case == "data":
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "crypto_data_tool",
                            "args": {"symbol": "BTC"},
                            "id": "demo_call_data_btc",
                        }
                    ],
                )
            if self.case == "news":
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "crypto_news_tool",
                            "args": {
                                "query": "Ethereum",
                                "mode": "latest",
                                "max_items": 5,
                            },
                            "id": "demo_call_news_eth",
                        }
                    ],
                )
            if self.case == "compare":
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "crypto_data_tool",
                            "args": {"symbol": "BTC"},
                            "id": "demo_call_cmp_btc_data",
                        },
                        {
                            "name": "crypto_data_tool",
                            "args": {"symbol": "ETH"},
                            "id": "demo_call_cmp_eth_data",
                        },
                        {
                            "name": "crypto_news_tool",
                            "args": {
                                "query": "Bitcoin",
                                "mode": "latest",
                                "max_items": 3,
                            },
                            "id": "demo_call_cmp_btc_news",
                        },
                        {
                            "name": "crypto_news_tool",
                            "args": {
                                "query": "Ethereum",
                                "mode": "latest",
                                "max_items": 3,
                            },
                            "id": "demo_call_cmp_eth_news",
                        },
                    ],
                )
            if self.case == "xrp-doge":
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "crypto_data_tool",
                            "args": {"symbol": "XRP"},
                            "id": "demo_call_xrp_data",
                        },
                        {
                            "name": "crypto_data_tool",
                            "args": {"symbol": "DOGE"},
                            "id": "demo_call_doge_data",
                        },
                        {
                            "name": "crypto_news_tool",
                            "args": {"query": "XRP", "mode": "latest", "max_items": 3},
                            "id": "demo_call_xrp_news",
                        },
                        {
                            "name": "crypto_news_tool",
                            "args": {"query": "DOGE", "mode": "latest", "max_items": 3},
                            "id": "demo_call_doge_news",
                        },
                    ],
                )

        tool_outputs = [
            json.loads(str(m.content)) for m in messages if isinstance(m, ToolMessage)
        ]
        return AIMessage(content=_format_evidence_response(self.case, tool_outputs))


def _format_evidence_response(
    case: str,
    tool_outputs: list[dict[str, Any]],
) -> str:
    """Build a structured, evidence-only response from actual tool JSON payloads."""
    lines: list[str] = ["Summary"]
    if case == "list":
        doc = tool_outputs[0]
        coins = doc.get("coins", [])
        lines.append(
            f"- Retrieved {len(coins)} distinct cryptocurrencies from {doc.get('provider')}."
        )
        lines.append("\nMarket Data")
        lines.append(f"- Retrieved (UTC): {doc.get('retrieved_at_utc')}")
        for coin in coins:
            lines.append(f"- {coin['symbol']}: {coin['name']}")
        lines.append("\nWhat It Means")
        lines.append(
            "- These entries are supported symbols returned by the list endpoint."
        )
        lines.append("\nNext Steps")
        lines.append("- Request current market metrics or news for any symbol above.")
        return "\n".join(lines)

    if case == "data":
        doc = tool_outputs[0]
        metrics = doc.get("available_metrics", {})
        lines.append(
            f"- Current {doc.get('requested_symbol')} market metrics from {doc.get('provider')}."
        )
        lines.append("\nMarket Data")
        lines.append(f"- Currency: {doc.get('currency')}")
        lines.append(f"- Source as-of time: {doc.get('source_time')}")
        lines.append(f"- Retrieved (UTC): {doc.get('retrieved_at_utc')}")
        for key, value in metrics.items():
            lines.append(f"- {key}: {value}")
        lines.append("\nWhat It Means")
        lines.append(
            "- Figures reflect the latest provider snapshot; no forecast is implied."
        )
        lines.append("\nNext Steps")
        lines.append("- Compare with another asset or request dated news context.")
        return "\n".join(lines)

    if case == "news":
        doc = tool_outputs[0]
        articles = doc.get("articles", [])
        lines.append(
            f"- Found {len(articles)} recent articles for {doc.get('query')} "
            "(NewsAPI Developer plan may be delayed up to 24 hours)."
        )
        lines.append("\nLatest Available News")
        lines.append(f"- Retrieved (UTC): {doc.get('retrieved_at_utc')}")
        for art in articles:
            lines.append(
                f"- {art['title']} | {art['source']} | {art['publishedAt']} | {art['url']}"
            )
        lines.append("\nWhat It Means")
        lines.append("- Headlines provide dated context rather than price causation.")
        lines.append("\nNext Steps")
        lines.append("- Combine with current coin metrics for a fuller picture.")
        return "\n".join(lines)

    # compare or xrp-doge
    data_docs = [d for d in tool_outputs if "requested_symbol" in d]
    news_docs = [d for d in tool_outputs if "articles" in d]
    symbols = [d["requested_symbol"] for d in data_docs]
    pair_label = " and ".join(symbols) if symbols else "selected assets"
    lines.append(
        f"- Observed short-term metrics and dated headlines for {pair_label} "
        "(observations only; not a forecast or trade recommendation)."
    )
    lines.append("\nMarket Data")
    for doc in data_docs:
        metrics = doc.get("available_metrics", {})
        lines.append(
            f"- {doc['requested_symbol']} ({doc.get('currency')}, as of {doc.get('source_time')}, "
            f"retrieved {doc.get('retrieved_at_utc')}): last={metrics.get('last')}, "
            f"daily_change_percentage={metrics.get('daily_change_percentage')}"
        )
    lines.append("\nLatest Available News")
    for doc in news_docs:
        lines.append(
            f"- {doc.get('query')} (mode={doc.get('mode')}, retrieved {doc.get('retrieved_at_utc')}, "
            "subject to NewsAPI Developer 24-hour delay):"
        )
        for art in doc.get("articles", []):
            lines.append(
                f"  - {art['title']} | {art['source']} | {art['publishedAt']} | {art['url']}"
            )
    lines.append("\nWhat It Means")
    if len(data_docs) >= 2:
        first, second = data_docs[0], data_docs[1]
        c1 = first.get("available_metrics", {}).get("daily_change_percentage")
        c2 = second.get("available_metrics", {}).get("daily_change_percentage")
        if isinstance(c1, (int, float)) and isinstance(c2, (int, float)):
            stronger = (
                first["requested_symbol"] if c1 >= c2 else second["requested_symbol"]
            )
            lines.append(
                f"- On matching USD daily_change_percentage snapshots, observed "
                f"short-term momentum is stronger for {stronger}; this reflects "
                "past snapshots only and does not predict future returns."
            )
    lines.append("\nNext Steps")
    lines.append("- Ask follow-up questions to inspect another symbol or metric.")
    return "\n".join(lines)


def extract_final_text(messages: Sequence[BaseMessage]) -> str:
    """Extract visible text from the final non-tool-call AIMessage."""
    for msg in reversed(messages):
        if not isinstance(msg, AIMessage):
            continue
        if getattr(msg, "tool_calls", None):
            continue
        content = msg.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str) and block.strip():
                    parts.append(block.strip())
                elif isinstance(block, Mapping):
                    block_type = str(block.get("type", "")).lower()
                    if block_type in {"reasoning", "thinking"}:
                        continue
                    text_val = block.get("text")
                    if isinstance(text_val, str) and text_val.strip():
                        parts.append(text_val.strip())
            if parts:
                return "\n".join(parts)
    return ""


def _count_tool_results(payload: Mapping[str, Any]) -> int:
    """Return a safe result count from a standardized tool JSON response."""
    if not payload.get("status"):
        return 0
    if isinstance(payload.get("coins"), list):
        return len(payload["coins"])
    if isinstance(payload.get("articles"), list):
        return len(payload["articles"])
    if isinstance(payload.get("available_metrics"), Mapping):
        return len(payload["available_metrics"])
    return 1


def extract_token_usage(messages: Sequence[BaseMessage]) -> dict[str, int] | None:
    """Aggregate token usage metadata from ``AIMessage`` objects when present."""
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    found = False

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        usage = getattr(msg, "usage_metadata", None)
        if isinstance(usage, Mapping):
            found = True
            input_tokens += int(usage.get("input_tokens", 0) or 0)
            output_tokens += int(usage.get("output_tokens", 0) or 0)
            total_tokens += int(usage.get("total_tokens", 0) or 0)

    if not found:
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def build_sanitized_trace(
    messages: Sequence[BaseMessage],
    *,
    secrets: Sequence[str] = (),
    detailed: bool = False,
) -> list[dict[str, Any]]:
    """Build a secret-free, reasoning-free trace summary of graph messages."""
    trace: list[dict[str, Any]] = []
    for msg in messages:
        entry: dict[str, Any] = {"type": type(msg).__name__}
        if isinstance(msg, HumanMessage):
            entry["content"] = sanitize_text(str(msg.content), secrets=secrets)
        elif isinstance(msg, AIMessage):
            calls = getattr(msg, "tool_calls", None) or []
            if calls:
                entry["tool_calls"] = [
                    {
                        "name": str(c.get("name", "")),
                        "id": str(c.get("id", "")),
                        "args": redact_sample(c.get("args"), secrets=secrets),
                    }
                    for c in calls
                    if isinstance(c, Mapping)
                ]
            else:
                entry["has_final_text"] = bool(extract_final_text([msg]))
        elif isinstance(msg, ToolMessage):
            entry["tool_name"] = msg.name
            entry["tool_call_id"] = msg.tool_call_id
            try:
                parsed = json.loads(str(msg.content))
            except (ValueError, json.JSONDecodeError):
                parsed = {}
            if isinstance(parsed, Mapping):
                entry["status"] = bool(parsed.get("status"))
                entry["result_count"] = _count_tool_results(parsed)
                if not parsed.get("status") and parsed.get("error_code"):
                    entry["error_code"] = sanitize_text(
                        str(parsed["error_code"]),
                        secrets=secrets,
                    )
                if detailed:
                    entry["payload"] = redact_sample(parsed, secrets=secrets)
        trace.append(entry)
    return trace


def run_demo_case(
    case: str,
    *,
    live: bool = False,
    detailed: bool = False,
    settings: Settings | None = None,
    freecrypto_client: Any | None = None,
    news_client: Any | None = None,
    chat_model: Any | None = None,
) -> dict[str, Any]:
    """Execute one stateless demo turn in offline fixture mode or live mode."""
    if case not in DEMO_QUESTIONS:
        raise ValueError(f"Unsupported demo case: {case!r}")

    question = DEMO_QUESTIONS[case]
    if live:
        active_settings = settings if settings is not None else load_settings()
        fc = freecrypto_client or FreeCryptoClient(
            token=active_settings.freecrypto_token,
            timeout=active_settings.http_timeout,
        )
        news = news_client or NewsAPIClientAdapter(
            api_key=active_settings.newsapi_key,
            timeout=active_settings.http_timeout,
        )
        tools = create_crypto_tools(
            fc,
            news,
            news_max_items_limit=active_settings.news_max_items,
            news_delay_hours=active_settings.news_delay_hours,
        )
        analyst = build_analyst(active_settings, tools, chat_model=chat_model)
        mode = "live"
    else:
        active_settings = settings or Settings(
            openai_api_key="offline-demo-placeholder",
            freecrypto_token="offline-demo-placeholder",
            newsapi_key="offline-demo-placeholder",
            openai_model="gpt-6-luna",
        )
        fc = freecrypto_client or FixtureFreeCryptoClient()
        news = news_client or FixtureNewsClient()
        tools = create_crypto_tools(
            fc,
            news,
            rng=random.Random(42),
            clock=lambda: FIXTURE_UTC,
            news_max_items_limit=active_settings.news_max_items,
            news_delay_hours=active_settings.news_delay_hours,
        )
        analyst = build_analyst(
            active_settings,
            tools,
            chat_model=chat_model or ScriptedDemoModel(case),
        )
        mode = "offline_fixture"

    secrets = (
        active_settings.openai_api_key,
        active_settings.freecrypto_token,
        active_settings.newsapi_key,
    )
    react_graph = compile_react_graph(
        analyst,
        checkpointer=None,
        max_tool_calls_per_turn=active_settings.max_tool_calls,
    )

    started = time.perf_counter()
    result = invoke_graph(
        react_graph,
        [HumanMessage(content=question)],
        recursion_limit=active_settings.graph_recursion_limit,
    )
    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

    messages = result["messages"]
    tool_call_count = sum(1 for m in messages if isinstance(m, ToolMessage))
    final_response = sanitize_text(
        extract_final_text(messages),
        secrets=secrets,
        max_length=8000,
    )
    return {
        "mode": mode,
        "case": case,
        "question": question,
        "duration_ms": duration_ms,
        "tool_call_count": tool_call_count,
        "token_usage": extract_token_usage(messages),
        "trace": build_sanitized_trace(
            messages,
            secrets=secrets,
            detailed=detailed,
        ),
        "final_response": final_response,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``scripts.demo``."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.demo",
        description=(
            "Run one stateless demo scenario. Defaults to offline fixtures; "
            "pass --live to contact external providers."
        ),
    )
    parser.add_argument(
        "--case",
        choices=tuple(DEMO_QUESTIONS.keys()),
        required=True,
        help="Demo scenario to execute.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Contact real external APIs using configured credentials.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print sanitized message types, tool names, args, call IDs, counts, and timing.",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Include redacted normalized tool payloads inside --trace output.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    freecrypto_client: Any | None = None,
    news_client: Any | None = None,
    chat_model: Any | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """CLI entry point for ``scripts.demo``."""
    stdout = out if out is not None else sys.stdout
    stderr = err if err is not None else sys.stderr
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        outcome = run_demo_case(
            args.case,
            live=args.live,
            detailed=args.detailed,
            settings=settings,
            freecrypto_client=freecrypto_client,
            news_client=news_client,
            chat_model=chat_model,
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=stderr)
        return 1
    except ProviderError as exc:
        print(f"Provider error ({exc.provider}:{exc.code}): {exc.message}", file=stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        status_code = getattr(exc, "status_code", None)
        if status_code == 404 or "notfound" in type(exc).__name__.lower():
            print("Model error: configured model is unavailable.", file=stderr)
        elif status_code in (401, 403):
            print("Authentication error: provider denied access.", file=stderr)
        elif status_code == 429:
            print("Rate limit error: provider quota exceeded.", file=stderr)
        else:
            print(
                "Demo execution failed safely without a fallback answer.", file=stderr
            )
        return 1

    print(
        f"Mode: {outcome['mode']} | Case: {outcome['case']} | "
        f"Tool calls: {outcome['tool_call_count']} | "
        f"Duration: {outcome['duration_ms']} ms",
        file=stdout,
    )
    if outcome["token_usage"] is not None:
        print(f"Token usage: {json.dumps(outcome['token_usage'])}", file=stdout)
    if args.trace:
        print("Trace:", file=stdout)
        print(json.dumps(outcome["trace"], indent=2, ensure_ascii=True), file=stdout)
    print("\nFinal Response:", file=stdout)
    print(outcome["final_response"], file=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
