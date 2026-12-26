"""Offline unit tests for ``crypto_agent.graph`` and ``scripts.render_graph``.

Covers direct END, single tool cycle, parallel tool calls, call-ID integrity,
per-turn tool-call cap (8, counting parallel calls), recursion limit handling,
no persisted SystemMessage, and local Mermaid export.
"""

from __future__ import annotations

import json
import unittest
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from crypto_agent.analyst import ANALYST_SYSTEM_MESSAGE, build_analyst
from crypto_agent.config import Settings
from crypto_agent.graph import (
    RECURSION_LIMIT_MESSAGE,
    TOOL_BUDGET_EXCEEDED_MESSAGE,
    compile_react_graph,
    invoke_graph,
)
from crypto_agent.tools import create_crypto_tools
from scripts.render_graph import render_mermaid_diagram

SYNTHETIC_SETTINGS = Settings(
    openai_api_key="sk-test-openai-secret",
    freecrypto_token="fc-test-token-secret",
    newsapi_key="news-test-key-secret",
    openai_model="gpt-6-luna",
)


class _StubFreeCryptoClient:
    """Fake FreeCryptoAPI client recording calls for graph tests."""

    def __init__(self) -> None:
        self.list_calls: int = 0
        self.data_calls: list[str] = []

    def get_crypto_list(self) -> dict[str, Any]:
        self.list_calls += 1
        return {
            "status": "success",
            "symbols": [
                {"symbol": "BTC", "name": "Bitcoin"},
                {"symbol": "ETH", "name": "Ethereum"},
            ],
        }

    def get_crypto_data(self, symbol: str) -> dict[str, Any]:
        self.data_calls.append(symbol)
        return {
            "status": "success",
            "symbols": [
                {
                    "symbol": symbol,
                    "last": "95000.0" if symbol == "BTC" else "3200.0",
                    "currency": "USD",
                    "date": "2026-12-26 23:55:00",
                }
            ],
        }


class _StubNewsClient:
    """Fake NewsAPI adapter recording calls for graph tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_everything(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(query)
        return {
            "status": "ok",
            "totalResults": 1,
            "articles": [
                {
                    "title": f"{query} market update",
                    "source": {"name": "Desk"},
                    "url": f"https://example.test/{query.lower()}-1",
                    "publishedAt": "2026-12-26T10:00:00Z",
                }
            ],
        }


class _ScriptedModel:
    """Scripted fake chat model returning pre-defined ``AIMessage`` replies."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self._replies = list(replies)
        self.invocations: list[list[Any]] = []

    def bind_tools(self, tools: list[Any]) -> _ScriptedModel:
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.invocations.append(list(messages))
        if not self._replies:
            return AIMessage(content="Fallback final response.")
        return self._replies.pop(0)


class _LoopingModel:
    """Fake model that always requests ``batch_size`` parallel tool calls."""

    def __init__(self, batch_size: int = 1) -> None:
        self.batch_size = batch_size
        self.turn = 0

    def bind_tools(self, tools: list[Any]) -> _LoopingModel:
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.turn += 1
        calls = [
            {
                "name": "crypto_data_tool",
                "args": {"symbol": "BTC"},
                "id": f"loop_call_{self.turn}_{idx}",
            }
            for idx in range(self.batch_size)
        ]
        return AIMessage(content="", tool_calls=calls)


def _assert_no_unresolved_tool_calls(
    test_case: unittest.TestCase,
    messages: list[Any],
) -> None:
    """Verify every AIMessage tool_call ID has a matching ToolMessage."""
    requested_ids: set[str] = set()
    resolved_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                requested_ids.add(call["id"])
        elif isinstance(msg, ToolMessage):
            resolved_ids.add(msg.tool_call_id)
    test_case.assertEqual(requested_ids, resolved_ids)


class TestReActGraph(unittest.TestCase):
    """Verify ReAct graph routing, call IDs, bounds, and Mermaid export."""

    def _make_graph(
        self,
        model: Any,
        *,
        max_tool_calls_per_turn: int = 8,
    ) -> tuple[Any, _StubFreeCryptoClient, _StubNewsClient]:
        fc = _StubFreeCryptoClient()
        news = _StubNewsClient()
        tools = create_crypto_tools(fc, news)  # type: ignore[arg-type]
        analyst = build_analyst(SYNTHETIC_SETTINGS, tools, chat_model=model)
        graph = compile_react_graph(
            analyst,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
        )
        return graph, fc, news

    def test_direct_end_without_tool_calls_and_no_persisted_system_message(
        self,
    ) -> None:
        model = _ScriptedModel(
            [AIMessage(content="Proof of Stake secures a network via staked tokens.")]
        )
        graph, fc, news = self._make_graph(model)

        result = invoke_graph(
            graph,
            [HumanMessage(content="What is proof of stake?")],
        )

        self.assertEqual(len(model.invocations), 1)
        self.assertIs(model.invocations[0][0], ANALYST_SYSTEM_MESSAGE)
        self.assertEqual(fc.data_calls, [])
        self.assertEqual(news.calls, [])

        messages = result["messages"]
        self.assertFalse(any(isinstance(m, SystemMessage) for m in messages))
        self.assertEqual(len(messages), 2)
        self.assertIsInstance(messages[-1], AIMessage)
        self.assertIn("Proof of Stake", str(messages[-1].content))

    def test_single_tool_cycle_preserves_call_id(self) -> None:
        model = _ScriptedModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "crypto_data_tool",
                            "args": {"symbol": "BTC"},
                            "id": "call_btc_1",
                        }
                    ],
                ),
                AIMessage(content="Summary\n- BTC last price is 95000.0 USD."),
            ]
        )
        graph, fc, _ = self._make_graph(model)

        result = invoke_graph(graph, [HumanMessage(content="Get BTC data.")])

        self.assertEqual(fc.data_calls, ["BTC"])
        self.assertEqual(len(model.invocations), 2)
        messages = result["messages"]
        self.assertFalse(any(isinstance(m, SystemMessage) for m in messages))
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].tool_call_id, "call_btc_1")
        parsed = json.loads(str(tool_messages[0].content))
        self.assertTrue(parsed["status"])
        self.assertEqual(parsed["requested_symbol"], "BTC")
        _assert_no_unresolved_tool_calls(self, messages)

    def test_parallel_tool_calls_preserve_all_call_ids(self) -> None:
        model = _ScriptedModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "crypto_data_tool",
                            "args": {"symbol": "BTC"},
                            "id": "call_parallel_1",
                        },
                        {
                            "name": "crypto_news_tool",
                            "args": {"query": "Bitcoin", "max_items": 3},
                            "id": "call_parallel_2",
                        },
                    ],
                ),
                AIMessage(content="Summary\n- Combined BTC data and news."),
            ]
        )
        graph, fc, news = self._make_graph(model)

        result = invoke_graph(
            graph,
            [HumanMessage(content="Give me BTC data and news.")],
        )

        self.assertEqual(fc.data_calls, ["BTC"])
        self.assertEqual(news.calls, ["Bitcoin"])
        messages = result["messages"]
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        self.assertEqual(
            {m.tool_call_id for m in tool_messages},
            {"call_parallel_1", "call_parallel_2"},
        )
        _assert_no_unresolved_tool_calls(self, messages)

    def test_looping_model_stops_at_tool_budget_without_unresolved_call_ids(
        self,
    ) -> None:
        # 3 parallel calls per turn: turn 1 -> 3, turn 2 -> 6, turn 3 requests 3
        # more (9 > 8), so turn 3 must stop BEFORE executing the excess 3 calls.
        model = _LoopingModel(batch_size=3)
        graph, fc, _ = self._make_graph(model, max_tool_calls_per_turn=8)

        result = invoke_graph(
            graph,
            [HumanMessage(content="Keep fetching BTC forever.")],
        )

        self.assertEqual(len(fc.data_calls), 6)
        messages = result["messages"]
        self.assertIsInstance(messages[-1], AIMessage)
        self.assertEqual(messages[-1].content, TOOL_BUDGET_EXCEEDED_MESSAGE)
        self.assertFalse(messages[-1].tool_calls)
        _assert_no_unresolved_tool_calls(self, messages)

    def test_recursion_limit_exhaustion_returns_friendly_message(self) -> None:
        model = _LoopingModel(batch_size=1)
        graph, _, _ = self._make_graph(model, max_tool_calls_per_turn=20)

        result = invoke_graph(
            graph,
            [HumanMessage(content="Loop until recursion limit.")],
            recursion_limit=4,
        )

        self.assertEqual(result.get("limit_exceeded"), "recursion_limit")
        messages = result["messages"]
        self.assertIsInstance(messages[-1], AIMessage)
        self.assertEqual(messages[-1].content, RECURSION_LIMIT_MESSAGE)

    def test_render_mermaid_diagram_exports_two_working_nodes(self) -> None:
        mermaid = render_mermaid_diagram()

        self.assertIn("__start__", mermaid)
        self.assertIn("assistant", mermaid)
        self.assertIn("tools", mermaid)
        self.assertIn("__end__", mermaid)

    def test_render_local_png_reports_manual_install_when_mmdc_missing(self) -> None:
        from pathlib import Path

        from scripts.render_graph import render_local_png

        ok, msg = render_local_png(
            Path("docs/graph.mmd"),
            Path("docs/graph.png"),
            which_fn=lambda _: None,
        )
        self.assertFalse(ok)
        self.assertIn("mermaid-cli", msg)

        class _FakeProc:
            returncode = 0

        ok_present, msg_present = render_local_png(
            Path("docs/graph.mmd"),
            Path("docs/graph.png"),
            which_fn=lambda _: "/usr/local/bin/mmdc",
            run_fn=lambda *a, **kw: _FakeProc(),
        )
        self.assertTrue(ok_present)
        self.assertIn("docs/graph.png", msg_present)


if __name__ == "__main__":
    unittest.main()
