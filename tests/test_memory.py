"""Offline tests for Phase 07 thread memory, isolation, and failure hygiene.

Verifies ``InMemorySaver`` persistence across turns in one thread, strict
isolation across threads and fresh savers, stateless preservation, per-turn
tool-budget resets, and recovery from failed turns without leaving unresolved
tool-call sequences.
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
    ChatSession,
    compile_react_graph,
    compile_react_graph_memory,
    has_unresolved_tool_calls,
    invoke_graph,
)
from crypto_agent.tools import create_crypto_tools

SYNTHETIC_SETTINGS = Settings(
    openai_api_key="sk-test-openai-secret",
    freecrypto_token="fc-test-token-secret",
    newsapi_key="news-test-key-secret",
    openai_model="gpt-6-luna",
)


class _StubFreeCryptoClient:
    """Fake FreeCryptoAPI client tracking per-symbol requests."""

    def __init__(self) -> None:
        self.data_calls: list[str] = []

    def get_crypto_list(self) -> dict[str, Any]:
        return {
            "status": "success",
            "symbols": [
                {"symbol": "BTC", "name": "Bitcoin"},
                {"symbol": "ETH", "name": "Ethereum"},
            ],
        }

    def get_crypto_data(self, symbol: str) -> dict[str, Any]:
        self.data_calls.append(symbol)
        if symbol == "BTC":
            return {
                "status": "success",
                "symbols": [
                    {
                        "symbol": "BTC",
                        "last": 95100.0,
                        "circulating_supply": 19800000,
                        "currency": "USD",
                        "date": "2026-12-26 23:55:00",
                    }
                ],
            }
        return {
            "status": "success",
            "symbols": [
                {
                    "symbol": symbol,
                    "last": 3410.0,
                    "circulating_supply": 120400000,
                    "currency": "USD",
                    "date": "2026-12-26 23:55:00",
                }
            ],
        }


class _StubNewsClient:
    def get_everything(self, query: str, **kwargs: Any) -> dict[str, Any]:
        return {"status": "ok", "totalResults": 0, "articles": []}


class _ContextAwareModel:
    """Fake model that uses thread context to resolve follow-ups like 'What about ETH?'."""

    def __init__(self) -> None:
        self.invocations: list[list[Any]] = []
        self._call_counter = 0

    def bind_tools(self, tools: list[Any]) -> _ContextAwareModel:
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.invocations.append(list(messages))
        last = messages[-1]

        if isinstance(last, ToolMessage):
            doc = json.loads(str(last.content))
            sym = doc["requested_symbol"]
            metrics = doc["available_metrics"]
            return AIMessage(
                content=(
                    f"{sym}: last={metrics.get('last')} {doc.get('currency')}, "
                    f"circulating_supply={metrics.get('circulating_supply')}."
                )
            )

        assert isinstance(last, HumanMessage)
        text = str(last.content).lower()

        if "btc" in text:
            self._call_counter += 1
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "crypto_data_tool",
                        "args": {"symbol": "BTC"},
                        "id": f"mem_call_{self._call_counter}",
                    }
                ],
            )

        if "what about eth" in text:
            # Verify prior thread context mentioned price and supply.
            prior_human = " ".join(
                str(m.content).lower()
                for m in messages[:-1]
                if isinstance(m, HumanMessage)
            )
            if "price" in prior_human and "supply" in prior_human:
                self._call_counter += 1
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "crypto_data_tool",
                            "args": {"symbol": "ETH"},
                            "id": f"mem_call_{self._call_counter}",
                        }
                    ],
                )
            return AIMessage(content="Please specify which ETH metrics you want.")

        return AIMessage(
            content="Could you clarify which cryptocurrency and metrics you are asking about?"
        )


class _MultiCallBudgetModel:
    """Fake model that makes ``calls_per_turn`` tool calls before answering."""

    def __init__(self, calls_per_turn: int = 6) -> None:
        self.calls_per_turn = calls_per_turn
        self._turn_seq = 0

    def bind_tools(self, tools: list[Any]) -> _MultiCallBudgetModel:
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="Turn completed cleanly.")
        self._turn_seq += 1
        calls = [
            {
                "name": "crypto_data_tool",
                "args": {"symbol": "BTC"},
                "id": f"budget_{self._turn_seq}_{idx}",
            }
            for idx in range(self.calls_per_turn)
        ]
        return AIMessage(content="", tool_calls=calls)


class _LoopingModel:
    """Fake model that always requests a tool call to trigger recursion_limit."""

    def __init__(self) -> None:
        self._seq = 0

    def bind_tools(self, tools: list[Any]) -> _LoopingModel:
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self._seq += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "crypto_data_tool",
                    "args": {"symbol": "BTC"},
                    "id": f"loop_{self._seq}",
                }
            ],
        )


class TestThreadMemoryAndIsolation(unittest.TestCase):
    """Verify multi-turn thread continuity, isolation, budgets, and recovery."""

    def _build_memory_graph(
        self,
        model: Any,
        *,
        max_tool_calls_per_turn: int = 8,
    ) -> tuple[Any, Any, _StubFreeCryptoClient]:
        fc = _StubFreeCryptoClient()
        tools = create_crypto_tools(fc, _StubNewsClient())  # type: ignore[arg-type]
        analyst = build_analyst(SYNTHETIC_SETTINGS, tools, chat_model=model)
        graph, saver = compile_react_graph_memory(
            analyst,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
        )
        return graph, saver, fc

    def test_thread_a_followup_and_thread_b_isolation(self) -> None:
        model = _ContextAwareModel()
        graph, _, fc = self._build_memory_graph(model)

        thread_a = ChatSession(graph, thread_id="thread-a")
        thread_b = ChatSession(graph, thread_id="thread-b")

        # Turn 1 on Thread A: BTC price and supply.
        res_a1 = thread_a.send("Give me BTC price and supply.")
        self.assertEqual(fc.data_calls, ["BTC"])
        self.assertIn("95100.0", str(res_a1["messages"][-1].content))
        self.assertIn("19800000", str(res_a1["messages"][-1].content))

        # Turn 2 on Thread A: "What about ETH?" reuses context and fetches fresh ETH data.
        res_a2 = thread_a.send("What about ETH?")
        self.assertEqual(fc.data_calls, ["BTC", "ETH"])
        self.assertIn("ETH", str(res_a2["messages"][-1].content))
        self.assertIn("3410.0", str(res_a2["messages"][-1].content))
        self.assertIn("120400000", str(res_a2["messages"][-1].content))

        # Check message counts: no duplicate HumanMessages, no persisted SystemMessages.
        history_a = thread_a.get_history()
        human_msgs_a = [m for m in history_a if isinstance(m, HumanMessage)]
        system_msgs_a = [m for m in history_a if isinstance(m, SystemMessage)]
        self.assertEqual(len(human_msgs_a), 2)
        self.assertEqual(len(system_msgs_a), 0)
        self.assertFalse(has_unresolved_tool_calls(history_a))

        # Turn 1 on Thread B: "What about it?" must seek clarification with zero Thread A leakage.
        invocations_before_b = len(model.invocations)
        res_b1 = thread_b.send("What about it?")
        self.assertEqual(fc.data_calls, ["BTC", "ETH"])  # No new tool call.
        self.assertIn("clarify", str(res_b1["messages"][-1].content).lower())

        sent_to_model_b = model.invocations[invocations_before_b]
        self.assertIs(sent_to_model_b[0], ANALYST_SYSTEM_MESSAGE)
        self.assertEqual(len(sent_to_model_b), 2)
        self.assertEqual(sent_to_model_b[1].content, "What about it?")

        history_b = thread_b.get_history()
        self.assertEqual(len(history_b), 2)
        self.assertNotIn("BTC", " ".join(str(m.content) for m in history_b))
        self.assertNotIn("ETH", " ".join(str(m.content) for m in history_b))

    def test_fresh_saver_and_stateless_mode_do_not_retain_history(self) -> None:
        model1 = _ContextAwareModel()
        graph1, _, _ = self._build_memory_graph(model1)
        ChatSession(graph1, thread_id="same-id").send("Give me BTC price and supply.")

        # A fresh InMemorySaver has no knowledge even with the same thread_id.
        model2 = _ContextAwareModel()
        graph2, _, fc2 = self._build_memory_graph(model2)
        res_fresh = ChatSession(graph2, thread_id="same-id").send("What about ETH?")
        self.assertEqual(fc2.data_calls, [])
        self.assertIn("specify", str(res_fresh["messages"][-1].content).lower())

        # Stateless mode retains nothing across invocations.
        fc_stateless = _StubFreeCryptoClient()
        tools = create_crypto_tools(fc_stateless, _StubNewsClient())  # type: ignore[arg-type]
        analyst = build_analyst(
            SYNTHETIC_SETTINGS,
            tools,
            chat_model=_ContextAwareModel(),
        )
        stateless_graph = compile_react_graph(analyst, checkpointer=None)
        invoke_graph(
            stateless_graph,
            [HumanMessage(content="Give me BTC price and supply.")],
        )
        res_second = invoke_graph(
            stateless_graph,
            [HumanMessage(content="What about ETH?")],
        )
        self.assertEqual(fc_stateless.data_calls, ["BTC"])
        self.assertIn("specify", str(res_second["messages"][-1].content).lower())

    def test_per_turn_tool_budget_resets_each_turn(self) -> None:
        model = _MultiCallBudgetModel(calls_per_turn=6)
        graph, _, fc = self._build_memory_graph(model, max_tool_calls_per_turn=8)
        session = ChatSession(graph)

        res1 = session.send("First turn with 6 calls.")
        res2 = session.send("Second turn with 6 calls.")

        # 6 + 6 = 12 total across thread, but each turn stays within the 8-call cap.
        self.assertEqual(len(fc.data_calls), 12)
        self.assertEqual(res1["messages"][-1].content, "Turn completed cleanly.")
        self.assertEqual(res2["messages"][-1].content, "Turn completed cleanly.")

    def test_failed_turn_does_not_leave_unresolved_tool_calls_in_active_thread(
        self,
    ) -> None:
        model = _LoopingModel()
        graph, _, _ = self._build_memory_graph(model, max_tool_calls_per_turn=20)
        session = ChatSession(graph, thread_id="fail-thread", recursion_limit=3)

        result = session.send("Loop until recursion limit hits.")

        self.assertEqual(result.get("limit_exceeded"), "recursion_limit")
        self.assertEqual(result["messages"][-1].content, RECURSION_LIMIT_MESSAGE)
        # Active session history must never contain an unresolved tool_call_id.
        self.assertFalse(has_unresolved_tool_calls(session.get_history()))

    def test_new_thread_starts_clean_isolated_history(self) -> None:
        model = _ContextAwareModel()
        graph, _, _ = self._build_memory_graph(model)
        session = ChatSession(graph)
        old_id = session.thread_id

        session.send("Give me BTC price and supply.")
        self.assertGreater(len(session.get_history()), 0)

        new_id = session.new_thread()
        self.assertNotEqual(old_id, new_id)
        self.assertEqual(session.get_history(), [])

    def test_course_thread_recall_without_unnecessary_api_calls_and_next_turn_recovery(
        self,
    ) -> None:
        model = _ContextAwareModel()
        graph, _, fc = self._build_memory_graph(model)
        course_thread = ChatSession(graph, thread_id="crypto-thread-1")

        # Turn 1 fetches BTC; Turn 2 asks a simple recall question (no new tool call).
        course_thread.send("Give me BTC price and supply.")
        self.assertEqual(fc.data_calls, ["BTC"])
        course_thread.send("Which one was stronger again?")
        self.assertEqual(fc.data_calls, ["BTC"])

        # After a recursion-limit failure, the next user turn remains usable.
        class _FailThenRecoverModel:
            def __init__(self) -> None:
                self.fail_mode = True
                self.seq = 0

            def bind_tools(self, tools: list[Any]) -> _FailThenRecoverModel:
                return self

            def invoke(self, messages: list[Any]) -> AIMessage:
                if self.fail_mode:
                    self.seq += 1
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "crypto_data_tool",
                                "args": {"symbol": "BTC"},
                                "id": f"rec_{self.seq}",
                            }
                        ],
                    )
                return AIMessage(content="Next turn succeeded cleanly.")

        rec_model = _FailThenRecoverModel()
        rec_graph, _, _ = self._build_memory_graph(
            rec_model,
            max_tool_calls_per_turn=20,
        )
        session = ChatSession(rec_graph, thread_id="recover-thread", recursion_limit=3)
        failed = session.send("Trigger limit")
        self.assertEqual(failed.get("limit_exceeded"), "recursion_limit")
        self.assertFalse(has_unresolved_tool_calls(session.get_history()))

        rec_model.fail_mode = False
        recovered = session.send("Are you still usable?")
        self.assertEqual(
            recovered["messages"][-1].content,
            "Next turn succeeded cleanly.",
        )


if __name__ == "__main__":
    unittest.main()
