"""Offline unit tests for ``crypto_agent.cli``.

Simulates every exit path (exit, quit case-insensitively, Ctrl+C, Ctrl+D),
blank input skipping, ``/new`` thread reset, empty/stale output handling,
content-block extraction without reasoning leakage, startup errors, failed
turns, and successful retries using dependency injection.
"""

from __future__ import annotations

import unittest
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from crypto_agent.analyst import build_analyst
from crypto_agent.cli import (
    EMPTY_RESPONSE_RETRY_MESSAGE,
    extract_current_turn_reply,
    run_cli,
)
from crypto_agent.config import ConfigurationError, Settings
from crypto_agent.graph import compile_react_graph_memory
from crypto_agent.tools import create_crypto_tools

SYNTHETIC_SETTINGS = Settings(
    openai_api_key="sk-test-openai-secret",
    freecrypto_token="fc-test-token-secret",
    newsapi_key="news-test-key-secret",
    openai_model="gpt-6-luna",
)


class _ScriptedInput:
    """Callable input stub yielding lines or raising EOFError / KeyboardInterrupt."""

    def __init__(self, events: Sequence[str | BaseException]) -> None:
        self._events = list(events)

    def __call__(self, prompt: str = "") -> str:
        if not self._events:
            raise EOFError
        event = self._events.pop(0)
        if isinstance(event, BaseException):
            raise event
        return event


class _StubFreeCrypto:
    def get_crypto_list(self) -> dict[str, Any]:
        return {"status": "success", "symbols": [{"symbol": "BTC", "name": "Bitcoin"}]}

    def get_crypto_data(self, symbol: str) -> dict[str, Any]:
        return {
            "status": "success",
            "symbols": [{"symbol": symbol, "last": 95000.0, "currency": "USD"}],
        }


class _StubNews:
    def get_everything(self, query: str, **kwargs: Any) -> dict[str, Any]:
        return {"status": "ok", "totalResults": 0, "articles": []}


class _StatusError(RuntimeError):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class _SequenceGraphModel:
    """Fake model returning scripted AIMessages or raising exceptions per call."""

    def __init__(self, outcomes: Sequence[AIMessage | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.seen_histories: list[list[Any]] = []

    def bind_tools(self, tools: list[Any]) -> _SequenceGraphModel:
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.seen_histories.append(list(messages))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _make_memory_graph(model: Any) -> Any:
    tools = create_crypto_tools(_StubFreeCrypto(), _StubNews())  # type: ignore[arg-type]
    analyst = build_analyst(SYNTHETIC_SETTINGS, tools, chat_model=model)
    graph, _ = compile_react_graph_memory(analyst)
    return graph


class TestCliExitsAndCommands(unittest.TestCase):
    """Verify exit paths, blank input, and /new thread isolation."""

    def test_exit_and_quit_case_insensitive_ctrl_c_and_ctrl_d(self) -> None:
        graph = _make_memory_graph(_SequenceGraphModel([]))

        for trigger in ("QUIT", "Exit", KeyboardInterrupt(), EOFError()):
            outputs: list[str] = []
            errors: list[str] = []
            code = run_cli(
                input_fn=_ScriptedInput([trigger]),
                output_fn=outputs.append,
                error_fn=errors.append,
                settings=SYNTHETIC_SETTINGS,
                graph=graph,
            )
            self.assertEqual(code, 0)
            self.assertEqual(errors, [])
            self.assertTrue(
                any("Crypto Market Analysis AI Agent" in o for o in outputs)
            )
            self.assertTrue(any("24 hours" in o for o in outputs))
            self.assertTrue(any("Goodbye." in o for o in outputs))

    def test_blank_inputs_are_skipped_without_invoking_graph(self) -> None:
        model = _SequenceGraphModel([])
        graph = _make_memory_graph(model)
        outputs: list[str] = []

        code = run_cli(
            input_fn=_ScriptedInput(["", "   ", "\t", "quit"]),
            output_fn=outputs.append,
            error_fn=outputs.append,
            settings=SYNTHETIC_SETTINGS,
            graph=graph,
        )

        self.assertEqual(code, 0)
        self.assertEqual(model.seen_histories, [])

    def test_new_command_starts_fresh_isolated_thread(self) -> None:
        model = _SequenceGraphModel(
            [
                AIMessage(content="BTC is at 95000.0 USD."),
                AIMessage(content="I do not know which coin you mean. Please specify."),
            ]
        )
        graph = _make_memory_graph(model)
        outputs: list[str] = []

        code = run_cli(
            input_fn=_ScriptedInput(
                [
                    "Give me BTC data.",
                    "/new",
                    "Which coin did I ask about?",
                    "exit",
                ]
            ),
            output_fn=outputs.append,
            error_fn=outputs.append,
            settings=SYNTHETIC_SETTINGS,
            graph=graph,
        )

        self.assertEqual(code, 0)
        self.assertTrue(any("new conversation thread" in o.lower() for o in outputs))
        # Second question must see only [SystemMessage, HumanMessage("Which coin did I ask about?")]
        self.assertEqual(len(model.seen_histories), 2)
        second_turn_input = model.seen_histories[1]
        self.assertEqual(len(second_turn_input), 2)
        self.assertEqual(second_turn_input[1].content, "Which coin did I ask about?")

    def test_help_clear_history_tools_and_slash_exit_commands(self) -> None:
        model = _SequenceGraphModel(
            [
                AIMessage(content="BTC is at 95000.0 USD."),
                AIMessage(content="Still remembers BTC after /clear."),
            ]
        )
        graph = _make_memory_graph(model)
        outputs: list[str] = []
        cleared_count = 0

        def fake_clear() -> None:
            nonlocal cleared_count
            cleared_count += 1

        code = run_cli(
            input_fn=_ScriptedInput(
                [
                    "/help",
                    "/tools",
                    "Give me BTC data.",
                    "/history",
                    "/clear",
                    "Follow-up after clear",
                    "/exit",
                ]
            ),
            output_fn=outputs.append,
            error_fn=outputs.append,
            clear_fn=fake_clear,
            settings=SYNTHETIC_SETTINGS,
            graph=graph,
        )

        self.assertEqual(code, 0)
        self.assertEqual(cleared_count, 1)
        joined = "\n".join(outputs)
        self.assertIn("Available commands:", joined)
        self.assertIn("crypto_list_tool", joined)
        self.assertIn("crypto_data_tool", joined)
        self.assertIn("crypto_news_tool", joined)
        self.assertIn("You: Give me BTC data.", joined)
        self.assertIn("Assistant: BTC is at 95000.0 USD.", joined)
        # /clear must NOT delete conversation memory: turn 2 still sees turn 1 history.
        self.assertGreater(len(model.seen_histories[1]), 2)


class TestCliRenderingAndErrorRecovery(unittest.TestCase):
    """Verify current-turn extraction, empty output, failures, and retries."""

    def test_empty_output_shows_retry_message_not_stale_answer(self) -> None:
        model = _SequenceGraphModel(
            [
                AIMessage(content="First turn BTC answer."),
                AIMessage(content=[{"type": "reasoning", "text": "HIDDEN_THOUGHT"}]),
            ]
        )
        graph = _make_memory_graph(model)
        outputs: list[str] = []
        errors: list[str] = []

        code = run_cli(
            input_fn=_ScriptedInput(["First question", "Second question", "quit"]),
            output_fn=outputs.append,
            error_fn=errors.append,
            settings=SYNTHETIC_SETTINGS,
            graph=graph,
        )

        self.assertEqual(code, 0)
        self.assertEqual(errors, [])
        joined = "\n".join(outputs)
        self.assertEqual(joined.count("First turn BTC answer."), 1)
        self.assertIn(EMPTY_RESPONSE_RETRY_MESSAGE, joined)
        self.assertNotIn("HIDDEN_THOUGHT", joined)

    def test_extracts_text_blocks_and_skips_tool_messages(self) -> None:
        messages = [
            HumanMessage(content="Old question"),
            AIMessage(content="Stale answer"),
            HumanMessage(content="Current question"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "crypto_data_tool", "args": {"symbol": "BTC"}, "id": "c1"}
                ],
            ),
            ToolMessage(
                content='{"status": true}', tool_call_id="c1", name="crypto_data_tool"
            ),
            AIMessage(
                content=[
                    {"type": "reasoning", "text": "SECRET_REASONING"},
                    {"type": "output_text", "text": "Summary: BTC is 95000 USD."},
                ]
            ),
        ]
        reply = extract_current_turn_reply(messages)
        self.assertEqual(reply, "Summary: BTC is 95000 USD.")
        self.assertNotIn("Stale answer", reply)
        self.assertNotIn("SECRET_REASONING", reply)

    def test_failed_turn_recovers_and_allows_successful_retry(self) -> None:
        model = _SequenceGraphModel(
            [
                TimeoutError("timed out sk-test-openai-secret"),
                _StatusError("quota exceeded sk-test-openai-secret", 429),
                GraphRecursionError("recursion limit"),
                AIMessage(content="Recovered answer after retry."),
            ]
        )
        graph = _make_memory_graph(model)
        outputs: list[str] = []
        errors: list[str] = []

        code = run_cli(
            input_fn=_ScriptedInput(
                [
                    "Try 1",
                    "Try 2",
                    "Try 3",
                    "Try 4",
                    "exit",
                ]
            ),
            output_fn=outputs.append,
            error_fn=errors.append,
            settings=SYNTHETIC_SETTINGS,
            graph=graph,
        )

        self.assertEqual(code, 0)
        joined_errors = "\n".join(errors)
        joined_outputs = "\n".join(outputs)
        self.assertIn("timed out", joined_errors.lower())
        self.assertIn("rate limit", joined_errors.lower())
        self.assertNotIn("sk-test-openai-secret", joined_errors)
        self.assertIn("Recovered answer after retry.", joined_outputs)

    def test_startup_configuration_error_exits_nonzero(self) -> None:
        outputs: list[str] = []
        errors: list[str] = []

        def failing_loader() -> Settings:
            raise ConfigurationError(("OPENAI_API_KEY",))

        code = run_cli(
            input_fn=_ScriptedInput([]),
            output_fn=outputs.append,
            error_fn=errors.append,
            settings_loader=failing_loader,
        )

        self.assertEqual(code, 1)
        self.assertEqual(outputs, [])
        self.assertTrue(any("OPENAI_API_KEY" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
