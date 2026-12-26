"""Injectable external API adapters for FreeCryptoAPI, NewsAPI, and OpenAI.

Design guarantees:
- Zero network calls or client instantiation at module import time.
- Explicit network timeouts on all outbound HTTP requests (default 30s).
- Structured ``ProviderError`` exceptions that never expose API keys, tokens,
  secret-bearing URLs, or raw underlying exception traces.
- Full dependency injection for offline unit testing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

import requests
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from newsapi import NewsApiClient
from newsapi.newsapi_exception import NewsAPIException

from crypto_agent.config import Settings

FREECRYPTO_BASE_URL: str = "https://api.freecryptoapi.com"
FREECRYPTO_LIST_PATH: str = "/v1/getCryptoList"
FREECRYPTO_DATA_PATH: str = "/v1/getData"
DEFAULT_TIMEOUT_SECONDS: float = 30.0

# NewsAPI sorting map. "top" is preserved as a compatibility alias for the
# latest available articles (matching the original course behavior).
NEWS_MODE_SORT_MAP: dict[str, str] = {
    "top": "publishedAt",
    "latest": "publishedAt",
    "relevant": "relevancy",
    "popular": "popularity",
}

_REDACTED: str = "[REDACTED]"
_SECRET_QUERY_RE = re.compile(
    r"([?&](?:apiKey|api_key|token|key|access_token)=)([^&\s]+)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)([^\s\"']+)", re.IGNORECASE)

_NEWSAPI_AUTH_CODES = frozenset({"apiKeyDisabled", "apiKeyInvalid", "apiKeyMissing"})
_NEWSAPI_RATE_CODES = frozenset({"apiKeyExhausted", "rateLimited"})
_NEWSAPI_PLAN_CODES = frozenset(
    {
        "corsNotAllowed",
        "maximumResultsReached",
        "sourcesTooMany",
        "upgradeRequired",
    }
)


class ProviderError(RuntimeError):
    """Safe, sanitized error raised when an external provider call fails."""

    def __init__(
        self,
        provider: str,
        code: str,
        message: str,
        *,
        status_code: int | None = None,
    ) -> None:
        self.provider: str = provider
        self.code: str = code
        self.message: str = message
        self.status_code: int | None = status_code
        super().__init__(f"[{provider}:{code}] {message}")


def sanitize_text(
    text: str,
    *,
    secrets: Sequence[str] = (),
    max_length: int = 200,
) -> str:
    """Redact credentials and secret query parameters from text."""
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, _REDACTED)
    cleaned = _BEARER_RE.sub(rf"\1{_REDACTED}", cleaned)
    cleaned = _SECRET_QUERY_RE.sub(rf"\1{_REDACTED}", cleaned)
    if len(cleaned) > max_length:
        cleaned = f"{cleaned[:max_length]}..."
    return cleaned


def redact_sample(
    value: Any,
    *,
    secrets: Sequence[str] = (),
    max_depth: int = 3,
    max_items: int = 12,
) -> Any:
    """Return a bounded, secret-redacted copy of a provider sample object."""
    if max_depth <= 0:
        return "..."
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return sanitize_text(value, secrets=secrets)
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for idx, (key, item) in enumerate(value.items()):
            if idx >= max_items:
                sanitized["_truncated"] = f"{len(value) - max_items} more keys"
                break
            key_str = str(key)
            if any(
                sensitive in key_str.lower()
                for sensitive in ("key", "token", "secret", "auth", "password")
            ):
                sanitized[key_str] = _REDACTED
            else:
                sanitized[key_str] = redact_sample(
                    item,
                    secrets=secrets,
                    max_depth=max_depth - 1,
                    max_items=max_items,
                )
        return sanitized
    if isinstance(value, list):
        items = [
            redact_sample(
                item,
                secrets=secrets,
                max_depth=max_depth - 1,
                max_items=max_items,
            )
            for item in value[:3]
        ]
        if len(value) > 3:
            items.append(f"... ({len(value) - 3} more items)")
        return items
    return sanitize_text(str(value), secrets=secrets)


class TimeoutSession(requests.Session):
    """A ``requests.Session`` that enforces a default timeout on every call."""

    def __init__(self, default_timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        super().__init__()
        self.default_timeout: float = default_timeout

    def request(self, method: str, url: str, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self.default_timeout
        return super().request(method, url, *args, **kwargs)


def _is_false_status(status_value: Any) -> bool:
    """Return True if a provider payload indicates a logical failure status."""
    if status_value is False:
        return True
    if isinstance(status_value, str):
        return status_value.strip().lower() in {"false", "error", "fail", "failed"}
    return False


def _extract_freecrypto_records(payload: Any) -> list[Any] | None:
    """Extract a list of records from common FreeCryptoAPI response envelopes."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in ("symbols", "coins", "data", "result", "results", "list"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                return candidate
            if isinstance(candidate, Mapping):
                return [candidate]
        if any(
            k in payload
            for k in ("symbol", "Symbol", "ticker", "last", "price", "priceUsd")
        ):
            return [payload]
    return None


class FreeCryptoClient:
    """Injectable HTTP client for FreeCryptoAPI v1 endpoints."""

    def __init__(
        self,
        token: str,
        *,
        base_url: str = FREECRYPTO_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        session: Any | None = None,
    ) -> None:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("FREECRYPTO_TOKEN must be a non-empty string.")
        self._token: str = token.strip()
        self.base_url: str = base_url.rstrip("/")
        self.timeout: float = float(timeout)
        self._session: Any = session if session is not None else requests.Session()

    def __repr__(self) -> str:
        return (
            f"FreeCryptoClient(base_url={self.base_url!r}, "
            f"timeout={self.timeout!r}, token={_REDACTED!r})"
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
        }

    def _get(
        self,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        request_kwargs: dict[str, Any] = {
            "headers": self._headers(),
            "timeout": self.timeout,
        }
        if params is not None:
            request_kwargs["params"] = dict(params)

        try:
            response = self._session.get(url, **request_kwargs)
        except requests.Timeout as exc:
            raise ProviderError(
                "freecryptoapi",
                "timeout",
                f"Request to {path} timed out after {self.timeout:.0f}s.",
            ) from exc
        except requests.RequestException as exc:
            raise ProviderError(
                "freecryptoapi",
                "network_error",
                f"Network error while contacting FreeCryptoAPI ({path}).",
            ) from exc

        status_code = getattr(response, "status_code", None)
        if status_code == 400:
            raise ProviderError(
                "freecryptoapi",
                "bad_request",
                f"FreeCryptoAPI rejected the request parameters for {path} (HTTP 400).",
                status_code=status_code,
            )
        if status_code in (401, 403):
            raise ProviderError(
                "freecryptoapi",
                "auth_error",
                f"FreeCryptoAPI rejected authentication or access (HTTP {status_code}).",
                status_code=status_code,
            )
        if status_code == 404:
            raise ProviderError(
                "freecryptoapi",
                "not_found",
                f"FreeCryptoAPI reported resource not found for {path} (HTTP 404).",
                status_code=status_code,
            )
        if status_code == 429:
            raise ProviderError(
                "freecryptoapi",
                "rate_limited",
                "FreeCryptoAPI rate limit exceeded (HTTP 429).",
                status_code=status_code,
            )
        if isinstance(status_code, int) and status_code >= 400:
            raise ProviderError(
                "freecryptoapi",
                "http_error",
                f"FreeCryptoAPI returned HTTP {status_code} for {path}.",
                status_code=status_code,
            )

        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError, TypeError) as exc:
            raise ProviderError(
                "freecryptoapi",
                "invalid_json",
                f"FreeCryptoAPI returned malformed JSON for {path}.",
                status_code=status_code,
            ) from exc

        if not isinstance(payload, (dict, list)):
            raise ProviderError(
                "freecryptoapi",
                "invalid_json",
                f"FreeCryptoAPI returned an unexpected JSON type for {path}.",
                status_code=status_code,
            )

        if isinstance(payload, Mapping) and _is_false_status(payload.get("status")):
            raw_msg = payload.get("message") or payload.get("error") or ""
            detail = (
                sanitize_text(str(raw_msg), secrets=(self._token,))
                if raw_msg
                else "Provider returned status=false."
            )
            lowered = detail.lower()
            if "plan" in lowered or "upgrade" in lowered or "entitle" in lowered:
                code = "plan_restricted"
            elif "limit" in lowered or "quota" in lowered or "rate" in lowered:
                code = "rate_limited"
            elif "auth" in lowered or "token" in lowered or "unauthorized" in lowered:
                code = "auth_error"
            else:
                code = "provider_error"
            raise ProviderError(
                "freecryptoapi",
                code,
                detail,
                status_code=status_code,
            )

        return payload

    def get_crypto_list(self) -> Any:
        """Fetch supported cryptocurrency listings via ``/v1/getCryptoList``."""
        payload = self._get(FREECRYPTO_LIST_PATH, params=None)
        records = _extract_freecrypto_records(payload)
        if records is not None and len(records) == 0:
            raise ProviderError(
                "freecryptoapi",
                "empty_result",
                "FreeCryptoAPI returned an empty cryptocurrency list.",
            )
        if isinstance(payload, Mapping) and len(payload) == 0:
            raise ProviderError(
                "freecryptoapi",
                "empty_result",
                "FreeCryptoAPI returned an empty response object.",
            )
        return payload

    def get_crypto_data(self, symbol: str) -> Any:
        """Fetch current market data for one symbol via ``/v1/getData``."""
        if not isinstance(symbol, str) or not symbol.strip():
            raise ProviderError(
                "freecryptoapi",
                "invalid_input",
                "Cryptocurrency symbol must be a non-empty string.",
            )
        normalized = symbol.strip().upper()
        payload = self._get(FREECRYPTO_DATA_PATH, params={"symbol": normalized})
        records = _extract_freecrypto_records(payload)
        if records is not None and len(records) == 0:
            raise ProviderError(
                "freecryptoapi",
                "empty_result",
                f"FreeCryptoAPI returned no market data for symbol {normalized}.",
            )
        if isinstance(payload, Mapping) and len(payload) == 0:
            raise ProviderError(
                "freecryptoapi",
                "empty_result",
                f"FreeCryptoAPI returned an empty payload for symbol {normalized}.",
            )
        return payload


class NewsAPIClientAdapter:
    """Injectable adapter around ``newsapi.NewsApiClient`` with bounded waits."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: Any | None = None,
        session: requests.Session | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("NEWSAPI_KEY must be a non-empty string.")
        self._api_key: str = api_key.strip()
        self.timeout: float = float(timeout)
        if client is not None:
            self._client: Any = client
        else:
            bounded_session = (
                session
                if session is not None
                else TimeoutSession(default_timeout=self.timeout)
            )
            self._client = NewsApiClient(
                api_key=self._api_key,
                session=bounded_session,
            )

    def __repr__(self) -> str:
        return f"NewsAPIClientAdapter(timeout={self.timeout!r}, api_key={_REDACTED!r})"

    def _map_newsapi_error(
        self,
        error_code: str | None,
        raw_message: str | None,
    ) -> ProviderError:
        code_str = str(error_code or "").strip()
        if code_str in _NEWSAPI_AUTH_CODES:
            mapped_code = "auth_error"
            default_msg = "NewsAPI rejected authentication credentials."
        elif code_str in _NEWSAPI_RATE_CODES:
            mapped_code = "rate_limited"
            default_msg = "NewsAPI rate limit or quota exceeded."
        elif code_str in _NEWSAPI_PLAN_CODES:
            mapped_code = "plan_restricted"
            default_msg = "NewsAPI plan restriction prevented this request."
        else:
            mapped_code = "provider_error"
            default_msg = "NewsAPI returned an error response."

        message = (
            sanitize_text(str(raw_message), secrets=(self._api_key,))
            if raw_message
            else default_msg
        )
        return ProviderError("newsapi", mapped_code, message)

    def get_everything(
        self,
        query: str,
        *,
        language: str = "en",
        sort_by: str = "relevancy",
        page: int = 1,
        page_size: int | None = None,
        allow_empty: bool = False,
    ) -> dict[str, Any]:
        """Query NewsAPI ``/v2/everything`` with safe error handling."""
        if not isinstance(query, str) or not query.strip():
            raise ProviderError(
                "newsapi",
                "invalid_input",
                "News search query must be a non-empty string.",
            )

        params: dict[str, Any] = {
            "q": query.strip(),
            "language": language,
            "sort_by": sort_by,
            "page": page,
        }
        if page_size is not None:
            params["page_size"] = page_size

        try:
            response = self._client.get_everything(**params)
        except requests.Timeout as exc:
            raise ProviderError(
                "newsapi",
                "timeout",
                f"NewsAPI request timed out after {self.timeout:.0f}s.",
            ) from exc
        except requests.RequestException as exc:
            raise ProviderError(
                "newsapi",
                "network_error",
                "Network error while contacting NewsAPI.",
            ) from exc
        except NewsAPIException as exc:
            err_code = exc.get_code() if hasattr(exc, "get_code") else None
            err_msg = exc.get_message() if hasattr(exc, "get_message") else None
            raise self._map_newsapi_error(err_code, err_msg) from exc
        except (ValueError, json.JSONDecodeError) as exc:
            raise ProviderError(
                "newsapi",
                "invalid_json",
                "NewsAPI returned malformed JSON.",
            ) from exc
        except Exception as exc:
            raise ProviderError(
                "newsapi",
                "provider_error",
                "Unexpected error while querying NewsAPI.",
            ) from exc

        if not isinstance(response, Mapping):
            raise ProviderError(
                "newsapi",
                "invalid_json",
                "NewsAPI returned an unexpected non-object response.",
            )

        status_val = response.get("status")
        if status_val != "ok":
            raise self._map_newsapi_error(
                response.get("code"),
                response.get("message"),
            )

        articles = response.get("articles")
        if not isinstance(articles, list):
            raise ProviderError(
                "newsapi",
                "invalid_json",
                "NewsAPI response is missing an 'articles' list.",
            )

        if not allow_empty and len(articles) == 0:
            raise ProviderError(
                "newsapi",
                "empty_result",
                f"NewsAPI returned no articles for query {query.strip()!r}.",
            )

        return dict(response)


@tool
def probe_market_stub(symbol: str) -> str:
    """Harmless stub tool used only to verify structured tool calling.

    Args:
        symbol: Cryptocurrency ticker symbol such as BTC.

    Returns:
        A placeholder string. This stub must not be executed during probes.
    """
    raise RuntimeError("probe_market_stub must never be executed during model checks.")


class OpenAIProbeClient:
    """Injectable probe client to verify ChatOpenAI Responses API tool calling."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = 1,
        chat_model: Any | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("OPENAI_API_KEY must be a non-empty string.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("OPENAI_MODEL must be a non-empty string.")
        self._api_key: str = api_key.strip()
        self.model: str = model.strip()
        self.timeout: float = float(timeout)
        self.max_retries: int = int(max_retries)
        self._chat_model: Any | None = chat_model

    def __repr__(self) -> str:
        return (
            f"OpenAIProbeClient(model={self.model!r}, "
            f"timeout={self.timeout!r}, api_key={_REDACTED!r})"
        )

    def _get_model(self) -> Any:
        if self._chat_model is not None:
            return self._chat_model
        return ChatOpenAI(
            model=self.model,
            api_key=self._api_key,
            use_responses_api=True,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def probe_tool_call(self, symbol: str = "BTC") -> dict[str, Any]:
        """Make one small Responses API request and verify a structured tool call.

        The bound stub tool is never executed.
        """
        normalized = symbol.strip().upper() or "BTC"
        base_model = self._get_model()

        try:
            bound_model = base_model.bind_tools([probe_market_stub])
            reply = bound_model.invoke(
                [
                    HumanMessage(
                        content=(
                            f"Call the probe_market_stub tool once with "
                            f"symbol={normalized!r}. Do not answer in plain text."
                        )
                    )
                ]
            )
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            exc_name = type(exc).__name__.lower()
            if "timeout" in exc_name:
                raise ProviderError(
                    "openai",
                    "timeout",
                    f"OpenAI model probe timed out after {self.timeout:.0f}s.",
                ) from exc
            if status_code in (401, 403) or "authentication" in exc_name:
                raise ProviderError(
                    "openai",
                    "auth_error",
                    "OpenAI rejected authentication or model access.",
                    status_code=status_code,
                ) from exc
            if status_code == 429 or "ratelimit" in exc_name:
                raise ProviderError(
                    "openai",
                    "rate_limited",
                    "OpenAI rate limit or quota exceeded.",
                    status_code=status_code,
                ) from exc
            if status_code == 404 or "notfound" in exc_name:
                raise ProviderError(
                    "openai",
                    "model_error",
                    f"Configured OpenAI model {self.model!r} was not found or is unavailable.",
                    status_code=status_code,
                ) from exc
            raise ProviderError(
                "openai",
                "model_error",
                f"OpenAI probe failed for model {self.model!r}.",
                status_code=status_code,
            ) from exc

        raw_calls = getattr(reply, "tool_calls", None)
        if not isinstance(raw_calls, list) or len(raw_calls) == 0:
            raise ProviderError(
                "openai",
                "model_error",
                f"Model {self.model!r} did not return a structured tool call.",
            )

        sanitized_calls: list[dict[str, Any]] = []
        for call in raw_calls:
            if not isinstance(call, Mapping):
                continue
            call_name = str(call.get("name", ""))
            call_args = call.get("args")
            call_id = call.get("id")
            sanitized_calls.append(
                {
                    "name": call_name,
                    "args": redact_sample(call_args, secrets=(self._api_key,)),
                    "has_id": bool(call_id),
                }
            )

        if not sanitized_calls or not any(
            c["name"] == probe_market_stub.name for c in sanitized_calls
        ):
            raise ProviderError(
                "openai",
                "model_error",
                f"Model {self.model!r} did not call the expected stub tool.",
            )

        return {
            "model": self.model,
            "use_responses_api": True,
            "tool_call_count": len(sanitized_calls),
            "tool_calls": sanitized_calls,
            "stub_executed": False,
        }


def resolve_news_sort_by(mode: str) -> tuple[str, str]:
    """Validate a news retrieval mode and return ``(normalized_mode, sort_by)``.

    ``top`` is intentionally supported as a compatibility alias for ``latest``
    (both map to ``publishedAt``).
    """
    if not isinstance(mode, str) or not mode.strip():
        supported = ", ".join(NEWS_MODE_SORT_MAP)
        raise ProviderError(
            "newsapi",
            "invalid_mode",
            f"News mode must be a non-empty string. Supported modes: {supported}.",
        )
    normalized = mode.strip().lower()
    sort_by = NEWS_MODE_SORT_MAP.get(normalized)
    if sort_by is None:
        supported = ", ".join(NEWS_MODE_SORT_MAP)
        raise ProviderError(
            "newsapi",
            "invalid_mode",
            f"Unsupported news mode {mode!r}. Supported modes: {supported}.",
        )
    return normalized, sort_by


def build_providers(
    settings: Settings,
    *,
    timeout: float | None = None,
) -> tuple[FreeCryptoClient, NewsAPIClientAdapter, OpenAIProbeClient]:
    """Construct all three provider clients from validated ``Settings``."""
    http_timeout = timeout if timeout is not None else settings.http_timeout
    openai_timeout = timeout if timeout is not None else settings.openai_timeout
    return (
        FreeCryptoClient(token=settings.freecrypto_token, timeout=http_timeout),
        NewsAPIClientAdapter(api_key=settings.newsapi_key, timeout=http_timeout),
        OpenAIProbeClient(
            api_key=settings.openai_api_key,
            model=settings.model,
            timeout=openai_timeout,
        ),
    )
