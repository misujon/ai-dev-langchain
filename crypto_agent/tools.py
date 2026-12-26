"""Validated LangChain tools for cryptocurrency research.

Exposes three ``@tool``-decorated functions via an injectable factory
(:func:`create_crypto_tools`) so the model and LangGraph ``ToolNode`` share
the exact same tool instances and can be tested completely offline.

Every tool:
- Accepts typed arguments with validated bounds.
- Returns a strict RFC 8259 JSON string (``allow_nan=False``).
- Includes ``status``, ``provider``, and ``retrieved_at_utc`` on success.
- Returns ``{"status": false, "provider": ..., "error_code": ..., "message": ...}``
  on any validation or provider failure, never leaking raw payloads or secrets.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from langchain_core.tools import BaseTool, tool

from crypto_agent.providers import (
    FreeCryptoClient,
    NewsAPIClientAdapter,
    ProviderError,
    resolve_news_sort_by,
)

MAX_DESCRIPTION_CHARS: int = 300
MAX_CONTENT_CHARS: int = 500
DEFAULT_NEWS_DELAY_HOURS: int = 24

LIST_ENVELOPE_KEYS: tuple[str, ...] = (
    "symbols",
    "coins",
    "data",
    "result",
    "results",
    "list",
)
DATA_ENVELOPE_KEYS: tuple[str, ...] = (
    "symbols",
    "data",
    "result",
    "results",
    "coins",
)
SYMBOL_KEYS: tuple[str, ...] = ("symbol", "Symbol", "ticker")
NAME_KEYS: tuple[str, ...] = ("name", "Name")
CURRENCY_KEYS: tuple[str, ...] = (
    "currency",
    "Currency",
    "quote_currency",
    "vs_currency",
)
TIME_KEYS: tuple[str, ...] = (
    "date",
    "Date",
    "timestamp",
    "last_updated",
    "updated_at",
    "time",
)
_METADATA_KEYS = frozenset(
    (*SYMBOL_KEYS, *NAME_KEYS, *CURRENCY_KEYS, *TIME_KEYS, "status", "source")
)


def _utc_timestamp(clock: Callable[[], datetime] | None = None) -> str:
    """Return an ISO-8601 UTC timestamp string ending in ``Z``."""
    now = clock() if clock is not None else datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    return now.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _sanitize_json_value(value: Any) -> Any:
    """Ensure nested values are strict JSON-safe while preserving ``0`` vs ``None``."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(item) for item in value]
    return str(value)


def _strict_dumps(payload: Mapping[str, Any]) -> str:
    """Serialize a mapping to a strict JSON string."""
    sanitized = _sanitize_json_value(payload)
    return json.dumps(sanitized, ensure_ascii=True, allow_nan=False)


def _error_json(provider: str, error_code: str, message: str) -> str:
    """Return a standardized strict JSON error payload."""
    return _strict_dumps(
        {
            "status": False,
            "provider": provider,
            "error_code": error_code,
            "message": message,
        }
    )


def _first_nonblank_str(
    mapping: Mapping[str, Any],
    keys: tuple[str, ...],
) -> str | None:
    """Return the first stripped non-blank string for any key in ``keys``."""
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _first_present_value(
    mapping: Mapping[str, Any],
    keys: tuple[str, ...],
) -> Any:
    """Return the first non-None (and non-blank if str) value for ``keys``."""
    for key in keys:
        if key in mapping:
            value = mapping[key]
            if value is None:
                continue
            if isinstance(value, str):
                if value.strip():
                    return value.strip()
                continue
            return value
    return None


def _is_valid_int(value: Any) -> bool:
    """Return True if ``value`` is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_list_entries(payload: Any) -> list[Any] | None:
    """Extract raw list entries from a direct array or verified envelope."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in LIST_ENVELOPE_KEYS:
            candidate = payload.get(key)
            if isinstance(candidate, list):
                return candidate
    return None


def _extract_data_records(payload: Any) -> list[Mapping[str, Any]] | None:
    """Extract candidate coin data records from a direct dict or envelope."""
    if isinstance(payload, list):
        records = [item for item in payload if isinstance(item, Mapping)]
        return records if records else None
    if isinstance(payload, Mapping):
        for key in DATA_ENVELOPE_KEYS:
            candidate = payload.get(key)
            if isinstance(candidate, list):
                records = [item for item in candidate if isinstance(item, Mapping)]
                return records
            if isinstance(candidate, Mapping):
                return [candidate]
        if any(k in payload for k in SYMBOL_KEYS) or len(payload) > 0:
            # Exclude status-only wrapper dicts with no actual coin fields.
            non_status_keys = [k for k in payload if k != "status"]
            if non_status_keys:
                return [payload]
    return None


def _truncate_text(value: Any, max_chars: int) -> str | None:
    """Return stripped text bounded to ``max_chars`` or ``None`` if empty."""
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 3].rstrip()}..."


def create_crypto_tools(
    freecrypto_client: FreeCryptoClient,
    news_client: NewsAPIClientAdapter,
    *,
    rng: random.Random | None = None,
    clock: Callable[[], datetime] | None = None,
    news_max_items_limit: int = 10,
    news_delay_hours: int = DEFAULT_NEWS_DELAY_HOURS,
) -> list[BaseTool]:
    """Create the three validated LangChain tools bound to injected clients.

    Args:
        freecrypto_client: Injectable FreeCryptoAPI client.
        news_client: Injectable NewsAPI client adapter.
        rng: Optional ``random.Random`` instance for deterministic sampling in tests.
        clock: Optional UTC clock callable for deterministic timestamps in tests.

    Returns:
        A list of three ``BaseTool`` instances: ``crypto_list_tool``,
        ``crypto_data_tool``, and ``crypto_news_tool``.
    """
    sampler = rng if rng is not None else random.Random()

    @tool
    def crypto_list_tool(limit: int = 25, randomize: bool = False) -> str:
        """List supported cryptocurrencies and their ticker symbols from FreeCryptoAPI.

        Args:
            limit: Maximum number of distinct valid coins to return (1 to 100, default 25).
            randomize: When True, randomly samples distinct valid coins across the full
                supported list before applying ``limit``.

        Returns:
            A strict JSON string containing ``status``, ``provider``, ``retrieved_at_utc``,
            ``randomized``, ``requested_limit``, ``returned``, ``available_valid``, and
            ``coins`` (each with ``symbol`` and ``name``), or ``status=false`` with
            ``error_code`` and ``message`` on failure.
        """
        if not _is_valid_int(limit) or limit < 1 or limit > 100:
            return _error_json(
                "freecryptoapi",
                "invalid_limit",
                "Parameter 'limit' must be an integer between 1 and 100.",
            )
        if not isinstance(randomize, bool):
            return _error_json(
                "freecryptoapi",
                "invalid_randomize",
                "Parameter 'randomize' must be a boolean.",
            )

        try:
            payload = freecrypto_client.get_crypto_list()
        except ProviderError as exc:
            return _error_json(exc.provider, exc.code, exc.message)
        except Exception:  # noqa: BLE001
            return _error_json(
                "freecryptoapi",
                "unexpected_error",
                "Unexpected error while retrieving cryptocurrency list.",
            )

        raw_entries = _extract_list_entries(payload)
        if raw_entries is None:
            return _error_json(
                "freecryptoapi",
                "unsupported_schema",
                "Unsupported response schema from FreeCryptoAPI list endpoint.",
            )

        valid_coins: list[dict[str, str]] = []
        seen_symbols: set[str] = set()
        for entry in raw_entries:
            if not isinstance(entry, Mapping):
                continue
            raw_symbol = _first_nonblank_str(entry, SYMBOL_KEYS)
            raw_name = _first_nonblank_str(entry, NAME_KEYS)
            if raw_symbol is None or raw_name is None:
                continue
            symbol_upper = raw_symbol.upper()
            if symbol_upper in seen_symbols:
                continue
            seen_symbols.add(symbol_upper)
            valid_coins.append({"symbol": symbol_upper, "name": raw_name})

        if not valid_coins:
            return _error_json(
                "freecryptoapi",
                "empty_result",
                "No valid cryptocurrency entries were found in the provider response.",
            )

        sample_size = min(limit, len(valid_coins))
        selected = (
            sampler.sample(valid_coins, sample_size)
            if randomize
            else valid_coins[:sample_size]
        )

        return _strict_dumps(
            {
                "status": True,
                "provider": "freecryptoapi",
                "retrieved_at_utc": _utc_timestamp(clock),
                "randomized": randomize,
                "requested_limit": limit,
                "returned": len(selected),
                "available_valid": len(valid_coins),
                "coins": selected,
            }
        )

    @tool
    def crypto_data_tool(symbol: str) -> str:
        """Fetch current market metrics for a single cryptocurrency ticker from FreeCryptoAPI.

        Args:
            symbol: A single non-empty cryptocurrency ticker symbol (e.g., ``BTC``, ``ETH``).

        Returns:
            A strict JSON string containing ``status``, ``provider``, ``retrieved_at_utc``,
            ``requested_symbol``, ``returned_symbol``, ``currency``, ``source_time``,
            ``fields`` (original provider field names and values, keeping ``0`` distinct
            from ``null``), and ``available_metrics``, or ``status=false`` with
            ``error_code`` and ``message`` on failure.
        """
        if not isinstance(symbol, str) or not symbol.strip():
            return _error_json(
                "freecryptoapi",
                "invalid_symbol",
                "Parameter 'symbol' must be a non-empty ticker string.",
            )
        normalized_symbol = symbol.strip().upper()
        if any(ch.isspace() for ch in normalized_symbol):
            return _error_json(
                "freecryptoapi",
                "invalid_symbol",
                "Parameter 'symbol' must contain a single ticker without spaces.",
            )

        try:
            payload = freecrypto_client.get_crypto_data(normalized_symbol)
        except ProviderError as exc:
            return _error_json(exc.provider, exc.code, exc.message)
        except Exception:  # noqa: BLE001
            return _error_json(
                "freecryptoapi",
                "unexpected_error",
                f"Unexpected error while retrieving data for {normalized_symbol}.",
            )

        records = _extract_data_records(payload)
        if records is None:
            return _error_json(
                "freecryptoapi",
                "unsupported_schema",
                "Unsupported response schema from FreeCryptoAPI data endpoint.",
            )
        if not records:
            return _error_json(
                "freecryptoapi",
                "empty_result",
                f"No market data record returned for symbol {normalized_symbol}.",
            )

        selected_record: Mapping[str, Any] | None = None
        for rec in records:
            rec_sym = _first_nonblank_str(rec, SYMBOL_KEYS)
            if rec_sym is not None and rec_sym.upper() == normalized_symbol:
                selected_record = rec
                break

        if selected_record is None:
            if len(records) == 1:
                only_rec = records[0]
                only_sym = _first_nonblank_str(only_rec, SYMBOL_KEYS)
                if only_sym is not None and only_sym.upper() != normalized_symbol:
                    return _error_json(
                        "freecryptoapi",
                        "symbol_mismatch",
                        (
                            f"Requested symbol {normalized_symbol}, but provider "
                            f"returned {only_sym.upper()}."
                        ),
                    )
                selected_record = only_rec
            else:
                return _error_json(
                    "freecryptoapi",
                    "symbol_mismatch",
                    f"Provider response did not contain a matching record for {normalized_symbol}.",
                )

        returned_symbol = _first_nonblank_str(selected_record, SYMBOL_KEYS)
        if returned_symbol is not None:
            returned_symbol = returned_symbol.upper()
            if returned_symbol != normalized_symbol:
                return _error_json(
                    "freecryptoapi",
                    "symbol_mismatch",
                    (
                        f"Requested symbol {normalized_symbol}, but provider "
                        f"returned {returned_symbol}."
                    ),
                )

        fields = {
            str(k): _sanitize_json_value(v)
            for k, v in selected_record.items()
            if str(k) != "status"
        }
        available_metrics = {k: v for k, v in fields.items() if k not in _METADATA_KEYS}
        if not available_metrics:
            return _error_json(
                "freecryptoapi",
                "unsupported_schema",
                f"Provider returned no usable metric fields for {normalized_symbol}.",
            )

        currency = _first_nonblank_str(selected_record, CURRENCY_KEYS)
        source_time = _first_present_value(selected_record, TIME_KEYS)

        return _strict_dumps(
            {
                "status": True,
                "provider": "freecryptoapi",
                "retrieved_at_utc": _utc_timestamp(clock),
                "requested_symbol": normalized_symbol,
                "returned_symbol": returned_symbol or normalized_symbol,
                "currency": currency,
                "source_time": source_time,
                "fields": fields,
                "available_metrics": available_metrics,
            }
        )

    @tool
    def crypto_news_tool(
        query: str = "crypto",
        mode: str = "top",
        max_items: int = 5,
    ) -> str:
        """Fetch recent English cryptocurrency news articles from NewsAPI.

        Args:
            query: Non-empty search query (default ``"crypto"``).
            mode: Sorting mode: ``"top"`` (compatibility alias for latest available
                articles), ``"latest"`` (``publishedAt``), ``"relevant"``
                (``relevancy``), or ``"popular"`` (``popularity``).
            max_items: Maximum number of unique articles to return (1 to
                configured maximum, default 5).

        Returns:
            A strict JSON string containing ``status``, ``provider``,
            ``retrieved_at_utc``, ``query``, ``mode``, ``requested_items``,
            ``totalResults``, ``returned``, ``news_delay_hours``,
            ``freshness_note``, ``shortage``, ``shortage_note``, and
            ``articles`` (each with ``title``, ``source``, ``url``,
            ``publishedAt``, truncated ``description``, and truncated
            ``content``), or ``status=false`` with ``error_code`` and
            ``message`` on failure.
        """
        if not isinstance(query, str) or not query.strip():
            return _error_json(
                "newsapi",
                "invalid_query",
                "Parameter 'query' must be a non-empty string.",
            )
        if (
            not _is_valid_int(max_items)
            or max_items < 1
            or max_items > news_max_items_limit
        ):
            return _error_json(
                "newsapi",
                "invalid_max_items",
                (
                    f"Parameter 'max_items' must be an integer between 1 and "
                    f"{news_max_items_limit}."
                ),
            )

        try:
            normalized_mode, sort_by = resolve_news_sort_by(mode)
        except ProviderError as exc:
            return _error_json(exc.provider, exc.code, exc.message)

        cleaned_query = query.strip()
        try:
            payload = news_client.get_everything(
                cleaned_query,
                language="en",
                sort_by=sort_by,
                page=1,
                allow_empty=True,
            )
        except ProviderError as exc:
            return _error_json(exc.provider, exc.code, exc.message)
        except Exception:  # noqa: BLE001
            return _error_json(
                "newsapi",
                "unexpected_error",
                "Unexpected error while retrieving news articles.",
            )

        raw_articles = payload.get("articles")
        if not isinstance(raw_articles, list):
            return _error_json(
                "newsapi",
                "unsupported_schema",
                "NewsAPI response is missing an 'articles' list.",
            )

        raw_total = payload.get("totalResults")
        total_results: int | None = raw_total if _is_valid_int(raw_total) else None

        articles: list[dict[str, str | None]] = []
        seen_urls: set[str] = set()
        for item in raw_articles:
            if not isinstance(item, Mapping):
                continue
            title = item.get("title")
            url = item.get("url")
            if not isinstance(title, str) or not title.strip():
                continue
            if not isinstance(url, str) or not url.strip():
                continue

            cleaned_url = url.strip()
            dedupe_key = cleaned_url.rstrip("/").lower()
            if dedupe_key in seen_urls:
                continue
            seen_urls.add(dedupe_key)

            raw_source = item.get("source")
            source_name: str | None = None
            if isinstance(raw_source, Mapping):
                name_val = raw_source.get("name")
                if isinstance(name_val, str) and name_val.strip():
                    source_name = name_val.strip()
            elif isinstance(raw_source, str) and raw_source.strip():
                source_name = raw_source.strip()

            raw_published = item.get("publishedAt")
            published_at = (
                raw_published.strip()
                if isinstance(raw_published, str) and raw_published.strip()
                else None
            )

            articles.append(
                {
                    "title": title.strip(),
                    "source": source_name,
                    "url": cleaned_url,
                    "publishedAt": published_at,
                    "description": _truncate_text(
                        item.get("description"),
                        MAX_DESCRIPTION_CHARS,
                    ),
                    "content": _truncate_text(
                        item.get("content"),
                        MAX_CONTENT_CHARS,
                    ),
                }
            )
            if len(articles) >= max_items:
                break

        shortage = len(articles) < max_items
        shortage_note = (
            f"Requested {max_items} articles, but only {len(articles)} unique "
            "valid articles were available."
            if shortage
            else None
        )
        freshness_note = (
            f"NewsAPI Developer results may be delayed by up to {news_delay_hours} "
            "hours and should not be described as live breaking news."
            if news_delay_hours > 0
            else "Verify article publishedAt timestamps separately from retrieval time."
        )

        return _strict_dumps(
            {
                "status": True,
                "provider": "newsapi",
                "retrieved_at_utc": _utc_timestamp(clock),
                "query": cleaned_query,
                "mode": normalized_mode,
                "requested_items": max_items,
                "totalResults": total_results,
                "returned": len(articles),
                "news_delay_hours": news_delay_hours,
                "freshness_note": freshness_note,
                "shortage": shortage,
                "shortage_note": shortage_note,
                "articles": articles,
            }
        )

    return [crypto_list_tool, crypto_data_tool, crypto_news_tool]
