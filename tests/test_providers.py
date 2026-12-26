"""Offline unit tests for ``crypto_agent.providers`` and ``scripts.check_apis``.

All tests use synthetic credentials and mocked/injected clients. Zero live API
calls are made and no ``.env`` files are read.
"""

from __future__ import annotations

import io
import json
import unittest
from typing import Any

import requests
from langchain_core.messages import AIMessage
from newsapi.newsapi_exception import NewsAPIException

from crypto_agent.config import Settings
from crypto_agent.providers import (
    FREECRYPTO_BASE_URL,
    FREECRYPTO_DATA_PATH,
    FREECRYPTO_LIST_PATH,
    FreeCryptoClient,
    NewsAPIClientAdapter,
    OpenAIProbeClient,
    ProviderError,
    TimeoutSession,
    probe_market_stub,
    sanitize_text,
)
from scripts import check_apis

SYNTHETIC_SETTINGS = Settings(
    openai_api_key="sk-test-openai-secret",
    freecrypto_token="fc-test-token-secret",
    newsapi_key="news-test-key-secret",
    openai_model="gpt-6-luna",
)


class _FakeResponse:
    """Minimal fake ``requests.Response`` for offline tests."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: Any = None,
        json_error: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self._json_error = json_error

    def json(self) -> Any:
        if self._json_error is not None:
            raise self._json_error
        return self._json_data


class _RecordingSession:
    """Fake HTTP session that records calls and returns a scripted response."""

    def __init__(
        self,
        response: _FakeResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> Any:
        self.calls.append({"url": url, **kwargs})
        if self.error is not None:
            raise self.error
        return self.response


class _FakeNewsApiClient:
    """Fake ``NewsApiClient`` for offline adapter tests."""

    def __init__(
        self,
        response: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def get_everything(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class _FakeBoundChatModel:
    """Fake bound chat model returning a scripted AIMessage or raising."""

    def __init__(
        self,
        reply: AIMessage | None = None,
        error: Exception | None = None,
    ) -> None:
        self.reply = reply
        self.error = error
        self.invocations: list[Any] = []

    def invoke(self, messages: Any) -> AIMessage:
        self.invocations.append(messages)
        if self.error is not None:
            raise self.error
        assert self.reply is not None
        return self.reply


class _FakeChatModel:
    """Fake ``ChatOpenAI`` supporting ``bind_tools``."""

    def __init__(self, bound: _FakeBoundChatModel) -> None:
        self.bound = bound
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> _FakeBoundChatModel:
        self.bound_tools = list(tools)
        return self.bound


class _FakeHttpStatusError(RuntimeError):
    """Fake SDK exception carrying an HTTP ``status_code`` attribute."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class TestFreeCryptoClient(unittest.TestCase):
    """Offline tests for ``FreeCryptoClient``."""

    def test_get_crypto_list_request_shape_and_success(self) -> None:
        payload = {
            "status": "success",
            "symbols": [
                {"symbol": "BTC", "name": "Bitcoin"},
                {"symbol": "ETH", "name": "Ethereum"},
            ],
        }
        session = _RecordingSession(response=_FakeResponse(json_data=payload))
        client = FreeCryptoClient(token="fc-test-token-secret", session=session)

        result = client.get_crypto_list()

        self.assertEqual(result, payload)
        self.assertEqual(len(session.calls), 1)
        call = session.calls[0]
        self.assertEqual(call["url"], f"{FREECRYPTO_BASE_URL}{FREECRYPTO_LIST_PATH}")
        self.assertNotIn("params", call)
        self.assertEqual(
            call["headers"]["Authorization"],
            "Bearer fc-test-token-secret",
        )
        self.assertEqual(call["timeout"], 30.0)
        self.assertNotIn("fc-test-token-secret", repr(client))

    def test_get_crypto_data_normalizes_symbol(self) -> None:
        payload = {
            "status": "success",
            "symbols": [{"symbol": "BTC", "last": "95000.0", "date": "2026-12-26"}],
        }
        session = _RecordingSession(response=_FakeResponse(json_data=payload))
        client = FreeCryptoClient(token="fc-test-token-secret", session=session)

        result = client.get_crypto_data("  btc \n")

        self.assertEqual(result, payload)
        call = session.calls[0]
        self.assertEqual(call["url"], f"{FREECRYPTO_BASE_URL}{FREECRYPTO_DATA_PATH}")
        self.assertEqual(call["params"], {"symbol": "BTC"})
        self.assertEqual(call["timeout"], 30.0)

    def test_http_error_mapping(self) -> None:
        for status, expected_code in (
            (400, "bad_request"),
            (401, "auth_error"),
            (403, "auth_error"),
            (404, "not_found"),
            (429, "rate_limited"),
            (500, "http_error"),
            (502, "http_error"),
        ):
            session = _RecordingSession(response=_FakeResponse(status_code=status))
            client = FreeCryptoClient(token="fc-test-token-secret", session=session)
            with self.assertRaises(ProviderError) as ctx:
                client.get_crypto_list()
            self.assertEqual(ctx.exception.code, expected_code)
            self.assertEqual(ctx.exception.status_code, status)
            self.assertNotIn("fc-test-token-secret", str(ctx.exception))

    def test_status_false_in_200_response_redacts_token(self) -> None:
        payload = {
            "status": False,
            "message": "Invalid token fc-test-token-secret for plan upgrade",
        }
        session = _RecordingSession(
            response=_FakeResponse(status_code=200, json_data=payload)
        )
        client = FreeCryptoClient(token="fc-test-token-secret", session=session)

        with self.assertRaises(ProviderError) as ctx:
            client.get_crypto_data("BTC")

        self.assertEqual(ctx.exception.code, "plan_restricted")
        self.assertNotIn("fc-test-token-secret", str(ctx.exception))
        self.assertIn("[REDACTED]", ctx.exception.message)

    def test_malformed_json_raises_invalid_json(self) -> None:
        session = _RecordingSession(
            response=_FakeResponse(json_error=json.JSONDecodeError("bad", "", 0))
        )
        client = FreeCryptoClient(token="fc-test-token-secret", session=session)

        with self.assertRaises(ProviderError) as ctx:
            client.get_crypto_list()

        self.assertEqual(ctx.exception.code, "invalid_json")

    def test_timeout_and_network_errors(self) -> None:
        timeout_client = FreeCryptoClient(
            token="fc-test-token-secret",
            session=_RecordingSession(error=requests.Timeout("timed out")),
        )
        with self.assertRaises(ProviderError) as ctx:
            timeout_client.get_crypto_list()
        self.assertEqual(ctx.exception.code, "timeout")

        net_client = FreeCryptoClient(
            token="fc-test-token-secret",
            session=_RecordingSession(
                error=requests.ConnectionError("secret=fc-test-token-secret")
            ),
        )
        with self.assertRaises(ProviderError) as ctx:
            net_client.get_crypto_data("ETH")
        self.assertEqual(ctx.exception.code, "network_error")
        self.assertNotIn("fc-test-token-secret", str(ctx.exception))

    def test_empty_result_and_blank_symbol(self) -> None:
        empty_client = FreeCryptoClient(
            token="fc-test-token-secret",
            session=_RecordingSession(
                response=_FakeResponse(json_data={"status": "success", "symbols": []})
            ),
        )
        with self.assertRaises(ProviderError) as ctx:
            empty_client.get_crypto_list()
        self.assertEqual(ctx.exception.code, "empty_result")

        with self.assertRaises(ProviderError) as ctx:
            empty_client.get_crypto_data("   ")
        self.assertEqual(ctx.exception.code, "invalid_input")


class TestNewsAPIClientAdapter(unittest.TestCase):
    """Offline tests for ``NewsAPIClientAdapter`` and ``TimeoutSession``."""

    def test_timeout_session_injects_default_timeout(self) -> None:
        recorded: dict[str, Any] = {}

        class _TestTimeoutSession(TimeoutSession):
            def send(self, request: Any, **kwargs: Any) -> Any:
                recorded["timeout"] = kwargs.get("timeout")
                return _FakeResponse(status_code=200, json_data={})

        session = _TestTimeoutSession(default_timeout=17.5)
        session.request("GET", "https://example.test/ping")
        self.assertEqual(recorded["timeout"], 17.5)

    def test_get_everything_success_and_arguments(self) -> None:
        payload = {
            "status": "ok",
            "totalResults": 1,
            "articles": [
                {
                    "title": "Bitcoin holds steady",
                    "source": {"id": None, "name": "Example News"},
                    "url": "https://example.test/btc",
                    "publishedAt": "2026-12-26T10:00:00Z",
                }
            ],
        }
        fake_client = _FakeNewsApiClient(response=payload)
        adapter = NewsAPIClientAdapter(
            api_key="news-test-key-secret", client=fake_client
        )

        result = adapter.get_everything(
            "bitcoin",
            language="en",
            sort_by="relevancy",
            page=1,
        )

        self.assertEqual(result["totalResults"], 1)
        self.assertEqual(
            fake_client.calls[0],
            {"q": "bitcoin", "language": "en", "sort_by": "relevancy", "page": 1},
        )
        self.assertNotIn("news-test-key-secret", repr(adapter))

    def test_newsapi_exception_mappings_and_redaction(self) -> None:
        cases = (
            ("apiKeyInvalid", "auth_error"),
            ("rateLimited", "rate_limited"),
            ("maximumResultsReached", "plan_restricted"),
            ("unexpectedCode", "provider_error"),
        )
        for api_code, expected_code in cases:
            exc = NewsAPIException(
                {
                    "status": "error",
                    "code": api_code,
                    "message": f"Failed with key news-test-key-secret ({api_code})",
                }
            )
            adapter = NewsAPIClientAdapter(
                api_key="news-test-key-secret",
                client=_FakeNewsApiClient(error=exc),
            )
            with self.assertRaises(ProviderError) as ctx:
                adapter.get_everything("bitcoin")
            self.assertEqual(ctx.exception.code, expected_code)
            self.assertNotIn("news-test-key-secret", str(ctx.exception))

    def test_timeout_empty_and_malformed_news_responses(self) -> None:
        timeout_adapter = NewsAPIClientAdapter(
            api_key="news-test-key-secret",
            client=_FakeNewsApiClient(error=requests.Timeout("slow")),
        )
        with self.assertRaises(ProviderError) as ctx:
            timeout_adapter.get_everything("bitcoin")
        self.assertEqual(ctx.exception.code, "timeout")

        empty_adapter = NewsAPIClientAdapter(
            api_key="news-test-key-secret",
            client=_FakeNewsApiClient(
                response={"status": "ok", "totalResults": 0, "articles": []}
            ),
        )
        with self.assertRaises(ProviderError) as ctx:
            empty_adapter.get_everything("bitcoin")
        self.assertEqual(ctx.exception.code, "empty_result")

        allowed = empty_adapter.get_everything("bitcoin", allow_empty=True)
        self.assertEqual(allowed["articles"], [])

        bad_adapter = NewsAPIClientAdapter(
            api_key="news-test-key-secret",
            client=_FakeNewsApiClient(response="not-a-dict"),
        )
        with self.assertRaises(ProviderError) as ctx:
            bad_adapter.get_everything("bitcoin")
        self.assertEqual(ctx.exception.code, "invalid_json")


class TestOpenAIProbeClient(unittest.TestCase):
    """Offline tests for ``OpenAIProbeClient``."""

    def test_probe_tool_call_succeeds_without_executing_stub(self) -> None:
        reply = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": probe_market_stub.name,
                    "args": {"symbol": "BTC"},
                    "id": "call_probe_001",
                }
            ],
        )
        fake_chat = _FakeChatModel(_FakeBoundChatModel(reply=reply))
        client = OpenAIProbeClient(
            api_key="sk-test-openai-secret",
            model="gpt-6-luna",
            chat_model=fake_chat,
        )

        result = client.probe_tool_call(symbol="btc")

        self.assertEqual(result["model"], "gpt-6-luna")
        self.assertTrue(result["use_responses_api"])
        self.assertEqual(result["tool_call_count"], 1)
        self.assertFalse(result["stub_executed"])
        self.assertEqual(result["tool_calls"][0]["name"], probe_market_stub.name)
        self.assertEqual(result["tool_calls"][0]["args"], {"symbol": "BTC"})
        self.assertTrue(result["tool_calls"][0]["has_id"])
        self.assertEqual(
            [t.name for t in fake_chat.bound_tools], [probe_market_stub.name]
        )
        self.assertNotIn("sk-test-openai-secret", repr(client))

    def test_probe_fails_when_no_tool_call_returned(self) -> None:
        reply = AIMessage(content="BTC looks fine.")
        fake_chat = _FakeChatModel(_FakeBoundChatModel(reply=reply))
        client = OpenAIProbeClient(
            api_key="sk-test-openai-secret",
            model="gpt-6-luna",
            chat_model=fake_chat,
        )

        with self.assertRaises(ProviderError) as ctx:
            client.probe_tool_call()

        self.assertEqual(ctx.exception.code, "model_error")

    def test_probe_error_mappings_never_leak_key(self) -> None:
        cases = (
            (_FakeHttpStatusError("bad sk-test-openai-secret", 401), "auth_error"),
            (_FakeHttpStatusError("quota sk-test-openai-secret", 429), "rate_limited"),
            (_FakeHttpStatusError("missing model", 404), "model_error"),
            (TimeoutError("timed out"), "timeout"),
        )
        for error, expected_code in cases:
            fake_chat = _FakeChatModel(_FakeBoundChatModel(error=error))
            client = OpenAIProbeClient(
                api_key="sk-test-openai-secret",
                model="gpt-6-luna",
                chat_model=fake_chat,
            )
            with self.assertRaises(ProviderError) as ctx:
                client.probe_tool_call()
            self.assertEqual(ctx.exception.code, expected_code)
            self.assertNotIn("sk-test-openai-secret", str(ctx.exception))


class TestCheckApisCli(unittest.TestCase):
    """Offline tests for ``scripts.check_apis`` subcommands."""

    def test_list_data_news_model_subcommands_emit_sanitized_json(self) -> None:
        fc_list_session = _RecordingSession(
            response=_FakeResponse(
                json_data={
                    "status": "success",
                    "symbols": [
                        {
                            "symbol": "BTC",
                            "name": "Bitcoin",
                            "url": "https://api.example/x?apiKey=fc-test-token-secret",
                        }
                    ],
                }
            )
        )
        fc_data_session = _RecordingSession(
            response=_FakeResponse(
                json_data={
                    "status": "success",
                    "symbols": [
                        {"symbol": "BTC", "last": "95000.0", "date": "2026-12-26"}
                    ],
                }
            )
        )
        news_fake = _FakeNewsApiClient(
            response={
                "status": "ok",
                "totalResults": 42,
                "articles": [
                    {
                        "title": "Bitcoin update",
                        "source": {"name": "Desk"},
                        "url": "https://news.example/btc?apiKey=news-test-key-secret",
                        "publishedAt": "2026-12-26T00:00:00Z",
                    }
                ],
            }
        )
        openai_fake = _FakeChatModel(
            _FakeBoundChatModel(
                reply=AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": probe_market_stub.name,
                            "args": {"symbol": "BTC"},
                            "id": "call_1",
                        }
                    ],
                )
            )
        )

        # list
        out, err = io.StringIO(), io.StringIO()
        code = check_apis.main(
            ["list"],
            settings=SYNTHETIC_SETTINGS,
            freecrypto_client=FreeCryptoClient(
                token=SYNTHETIC_SETTINGS.freecrypto_token,
                session=fc_list_session,
            ),
            out=out,
            err=err,
        )
        self.assertEqual(code, 0)
        self.assertEqual(err.getvalue(), "")
        list_doc = json.loads(out.getvalue())
        self.assertEqual(list_doc["status"], "ok")
        self.assertEqual(list_doc["count"], 1)
        self.assertNotIn("fc-test-token-secret", out.getvalue())

        # data
        out, err = io.StringIO(), io.StringIO()
        code = check_apis.main(
            ["data", "btc"],
            settings=SYNTHETIC_SETTINGS,
            freecrypto_client=FreeCryptoClient(
                token=SYNTHETIC_SETTINGS.freecrypto_token,
                session=fc_data_session,
            ),
            out=out,
            err=err,
        )
        self.assertEqual(code, 0)
        data_doc = json.loads(out.getvalue())
        self.assertEqual(data_doc["symbol"], "BTC")
        self.assertIn("last", data_doc["sample_keys"])

        # news
        out, err = io.StringIO(), io.StringIO()
        code = check_apis.main(
            ["news", "bitcoin"],
            settings=SYNTHETIC_SETTINGS,
            news_client=NewsAPIClientAdapter(
                api_key=SYNTHETIC_SETTINGS.newsapi_key,
                client=news_fake,
            ),
            out=out,
            err=err,
        )
        self.assertEqual(code, 0)
        news_doc = json.loads(out.getvalue())
        self.assertEqual(news_doc["total_results"], 42)
        self.assertEqual(news_doc["count"], 1)
        self.assertNotIn("news-test-key-secret", out.getvalue())

        # model
        out, err = io.StringIO(), io.StringIO()
        code = check_apis.main(
            ["model"],
            settings=SYNTHETIC_SETTINGS,
            openai_client=OpenAIProbeClient(
                api_key=SYNTHETIC_SETTINGS.openai_api_key,
                model=SYNTHETIC_SETTINGS.model,
                chat_model=openai_fake,
            ),
            out=out,
            err=err,
        )
        self.assertEqual(code, 0)
        model_doc = json.loads(out.getvalue())
        self.assertEqual(model_doc["tool_call_count"], 1)
        self.assertFalse(model_doc["stub_executed"])

    def test_cli_failure_returns_nonzero_and_safe_json(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        failing_client = FreeCryptoClient(
            token=SYNTHETIC_SETTINGS.freecrypto_token,
            session=_RecordingSession(response=_FakeResponse(status_code=429)),
        )
        code = check_apis.main(
            ["data", "BTC"],
            settings=SYNTHETIC_SETTINGS,
            freecrypto_client=failing_client,
            out=out,
            err=err,
        )

        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        err_doc = json.loads(err.getvalue())
        self.assertEqual(err_doc["status"], "error")
        self.assertEqual(err_doc["code"], "rate_limited")
        self.assertNotIn("fc-test-token-secret", err.getvalue())

    def test_sanitize_text_redacts_bearer_and_query_secrets(self) -> None:
        raw = "GET https://api.test/v1?apiKey=abc123 Authorization: Bearer tok999"
        cleaned = sanitize_text(raw)
        self.assertNotIn("abc123", cleaned)
        self.assertNotIn("tok999", cleaned)
        self.assertIn("[REDACTED]", cleaned)


if __name__ == "__main__":
    unittest.main()
