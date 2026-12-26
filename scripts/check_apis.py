"""Manual provider probe CLI for verifying live API access and schemas.

Usage (run manually by the user; contacts external services):
    python -m scripts.check_apis list
    python -m scripts.check_apis data BTC
    python -m scripts.check_apis news bitcoin
    python -m scripts.check_apis model

No network calls occur on import. Output is strictly sanitized: credentials,
secret-bearing URLs, and raw exceptions are never printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any, TextIO

from crypto_agent.config import ConfigurationError, Settings, load_settings
from crypto_agent.providers import (
    FreeCryptoClient,
    NewsAPIClientAdapter,
    OpenAIProbeClient,
    ProviderError,
    redact_sample,
)


def _summarize_freecrypto_payload(
    payload: Any,
    *,
    secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """Extract safe schema keys, counts, and one redacted sample."""
    summary: dict[str, Any] = {
        "top_level_type": type(payload).__name__,
        "top_level_keys": sorted(str(k) for k in payload)
        if isinstance(payload, Mapping)
        else [],
    }

    records: list[Any] | None = None
    records_key: str | None = None
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, Mapping):
        for key in ("symbols", "coins", "data", "result", "results", "list"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                records = candidate
                records_key = key
                break
            if isinstance(candidate, Mapping):
                records = [candidate]
                records_key = key
                break
        if records is None:
            records = [payload]

    summary["records_key"] = records_key
    summary["count"] = len(records) if records is not None else 0

    first_record = records[0] if records else None
    summary["sample_keys"] = (
        sorted(str(k) for k in first_record)
        if isinstance(first_record, Mapping)
        else []
    )
    summary["sample"] = redact_sample(first_record, secrets=secrets)
    return summary


def _summarize_news_payload(
    payload: Mapping[str, Any],
    *,
    secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """Extract safe NewsAPI counts, field names, and one redacted article."""
    articles = payload.get("articles")
    article_list = articles if isinstance(articles, list) else []
    first_article = article_list[0] if article_list else None
    return {
        "top_level_keys": sorted(str(k) for k in payload),
        "total_results": payload.get("totalResults"),
        "count": len(article_list),
        "sample_keys": (
            sorted(str(k) for k in first_article)
            if isinstance(first_article, Mapping)
            else []
        ),
        "sample": redact_sample(first_article, secrets=secrets),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``scripts.check_apis``."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.check_apis",
        description="Run manual, sanitized live probes against configured providers.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "list",
        help="Probe FreeCryptoAPI /v1/getCryptoList.",
    )

    data_parser = subparsers.add_parser(
        "data",
        help="Probe FreeCryptoAPI /v1/getData for a single ticker symbol.",
    )
    data_parser.add_argument(
        "symbol",
        help="Cryptocurrency ticker symbol (e.g., BTC).",
    )

    news_parser = subparsers.add_parser(
        "news",
        help="Probe NewsAPI get_everything for a search query.",
    )
    news_parser.add_argument(
        "query",
        nargs="?",
        default="bitcoin",
        help="Search query string (default: bitcoin).",
    )

    subparsers.add_parser(
        "model",
        help="Probe OpenAI Responses API structured tool calling with a harmless stub.",
    )
    return parser


def _write_json(stream: TextIO, payload: Mapping[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=True), file=stream)


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    freecrypto_client: FreeCryptoClient | None = None,
    news_client: NewsAPIClientAdapter | None = None,
    openai_client: OpenAIProbeClient | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Execute one manual provider probe and emit a sanitized JSON summary."""
    stdout = out if out is not None else sys.stdout
    stderr = err if err is not None else sys.stderr
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    active_settings = settings
    if active_settings is None:
        try:
            active_settings = load_settings()
        except ConfigurationError as exc:
            _write_json(
                stderr,
                {
                    "status": "error",
                    "provider": "config",
                    "code": "configuration_error",
                    "message": str(exc),
                },
            )
            return 1

    secrets = (
        active_settings.openai_api_key,
        active_settings.freecrypto_token,
        active_settings.newsapi_key,
    )

    try:
        if args.command == "list":
            client = freecrypto_client or FreeCryptoClient(
                token=active_settings.freecrypto_token
            )
            payload = client.get_crypto_list()
            result = {
                "status": "ok",
                "provider": "freecryptoapi",
                "endpoint": "/v1/getCryptoList",
                **_summarize_freecrypto_payload(payload, secrets=secrets),
            }
            _write_json(stdout, result)
            return 0

        if args.command == "data":
            client = freecrypto_client or FreeCryptoClient(
                token=active_settings.freecrypto_token
            )
            normalized_symbol = args.symbol.strip().upper()
            payload = client.get_crypto_data(normalized_symbol)
            result = {
                "status": "ok",
                "provider": "freecryptoapi",
                "endpoint": "/v1/getData",
                "symbol": normalized_symbol,
                **_summarize_freecrypto_payload(payload, secrets=secrets),
            }
            _write_json(stdout, result)
            return 0

        if args.command == "news":
            client = news_client or NewsAPIClientAdapter(
                api_key=active_settings.newsapi_key
            )
            payload = client.get_everything(
                args.query,
                language="en",
                sort_by="relevancy",
                page=1,
            )
            result = {
                "status": "ok",
                "provider": "newsapi",
                "endpoint": "get_everything",
                "query": args.query.strip(),
                **_summarize_news_payload(payload, secrets=secrets),
            }
            _write_json(stdout, result)
            return 0

        if args.command == "model":
            client = openai_client or OpenAIProbeClient(
                api_key=active_settings.openai_api_key,
                model=active_settings.model,
            )
            probe_result = client.probe_tool_call(symbol="BTC")
            result = {
                "status": "ok",
                "provider": "openai",
                **probe_result,
            }
            _write_json(stdout, result)
            return 0

    except ProviderError as exc:
        _write_json(
            stderr,
            {
                "status": "error",
                "provider": exc.provider,
                "code": exc.code,
                "message": exc.message,
                "status_code": exc.status_code,
            },
        )
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
