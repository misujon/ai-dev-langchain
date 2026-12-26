"""Explicit two-node LangGraph ReAct workflow with loop and tool-call bounds.

Graph contract:
    START -> assistant -> (tools_condition) -> tools -> assistant
                       -> END

Design guarantees:
- ``assistant`` prepends the reusable analyst ``SystemMessage`` at call time
  without ever storing it in ``MessagesState``.
- Tool call IDs (including parallel tool calls) are preserved end-to-end.
- Total tool calls per turn are bounded (default 8, counting parallel calls),
  stopping before excess calls execute and leaving zero unresolved call IDs in
  saved state.
- Invocation uses a configurable ``recursion_limit`` (default 12) and returns
  a friendly assistant message on ``GraphRecursionError``.
- The same builder compiles both stateless (``checkpointer=None``) and stateful
  (``InMemorySaver``) graphs.
- In-memory checkpoints live only in process RAM (disappearing on process exit),
  and starting a new ``thread_id`` isolates future turns without guaranteeing
  deletion of older checkpoints.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from crypto_agent.analyst import AnalystBundle

DEFAULT_RECURSION_LIMIT: int = 12
DEFAULT_MAX_TOOL_CALLS_PER_TURN: int = 8

TOOL_BUDGET_EXCEEDED_MESSAGE: str = (
    "I reached the maximum number of tool calls allowed for this turn "
    "before completing every lookup. Please narrow your question (for example, "
    "focus on one or two coins) and try again."
)

RECURSION_LIMIT_MESSAGE: str = (
    "I reached the maximum reasoning steps allowed for this turn without "
    "finalizing an answer. Please try rephrasing or narrowing your request."
)


def _count_tool_calls_in_current_turn(messages: Sequence[BaseMessage]) -> int:
    """Count tool calls already requested in the current user turn.

    Scans from the most recent ``HumanMessage`` forward so per-turn budgets
    automatically reset on each new user turn without storing counters in
    conversation history.
    """
    start_idx = 0
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            start_idx = idx + 1
            break

    total = 0
    for message in messages[start_idx:]:
        tool_calls = getattr(message, "tool_calls", None)
        if isinstance(tool_calls, list):
            total += len(tool_calls)
    return total


def build_graph(
    analyst: AnalystBundle,
    *,
    max_tool_calls_per_turn: int = DEFAULT_MAX_TOOL_CALLS_PER_TURN,
) -> StateGraph:
    """Build the uncompiled two-node ReAct ``StateGraph(MessagesState)``.

    Args:
        analyst: :class:`AnalystBundle` providing the shared tool registry,
            tool-bound model, and reusable ``SystemMessage``.
        max_tool_calls_per_turn: Maximum total tool calls allowed in a single
            turn, counting parallel tool calls (must be >= 1; default 8).

    Returns:
        An uncompiled :class:`StateGraph` ready for ``.compile(...)``.
    """
    if max_tool_calls_per_turn < 1:
        raise ValueError("max_tool_calls_per_turn must be at least 1.")

    def assistant(state: MessagesState) -> dict[str, list[BaseMessage]]:
        history = state["messages"]
        used_calls = _count_tool_calls_in_current_turn(history)

        # Invoke bound model on [system_message] + state["messages"] without
        # storing the prepended SystemMessage in graph state.
        reply = analyst.invoke(history)

        requested_calls = getattr(reply, "tool_calls", None)
        if (
            isinstance(requested_calls, list)
            and requested_calls
            and used_calls + len(requested_calls) > max_tool_calls_per_turn
        ):
            # Stop before executing excess calls and avoid leaving
            # unresolved tool_call IDs in saved state.
            return {"messages": [AIMessage(content=TOOL_BUDGET_EXCEEDED_MESSAGE)]}

        return {"messages": [reply]}

    tool_node = ToolNode(list(analyst.tools))

    builder = StateGraph(MessagesState)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "assistant")
    builder.add_conditional_edges(
        "assistant",
        tools_condition,
        {"tools": "tools", END: END},
    )
    builder.add_edge("tools", "assistant")
    return builder


def compile_react_graph(
    analyst: AnalystBundle,
    *,
    checkpointer: Any | None = None,
    max_tool_calls_per_turn: int = DEFAULT_MAX_TOOL_CALLS_PER_TURN,
) -> Any:
    """Compile the ReAct workflow in stateless or checkpointed mode.

    Args:
        analyst: :class:`AnalystBundle` with bound model and shared tools.
        checkpointer: Optional LangGraph checkpointer (``None`` for stateless
            execution; ``InMemorySaver`` in Phase 07).
        max_tool_calls_per_turn: Per-turn tool-call ceiling (default 8).

    Returns:
        A compiled LangGraph runnable (``react_graph``).
    """
    builder = build_graph(
        analyst,
        max_tool_calls_per_turn=max_tool_calls_per_turn,
    )
    return builder.compile(checkpointer=checkpointer)


def invoke_graph(
    graph: Any,
    messages: Sequence[BaseMessage],
    *,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke a compiled ReAct graph with a configurable recursion limit.

    Returns a state dictionary with ``messages``. On ``GraphRecursionError``,
    returns a friendly assistant message instead of propagating an unhandled
    graph exception.
    """
    if recursion_limit < 1:
        raise ValueError("recursion_limit must be at least 1.")

    run_config: dict[str, Any] = dict(config) if config is not None else {}
    run_config.setdefault("recursion_limit", recursion_limit)

    input_messages = list(messages)
    try:
        return graph.invoke({"messages": input_messages}, config=run_config)
    except GraphRecursionError:
        return {
            "messages": [
                *input_messages,
                AIMessage(content=RECURSION_LIMIT_MESSAGE),
            ],
            "limit_exceeded": "recursion_limit",
        }


def has_unresolved_tool_calls(messages: Sequence[BaseMessage]) -> bool:
    """Return True if any ``AIMessage`` tool call lacks a matching ``ToolMessage``."""
    requested_ids: set[str] = set()
    resolved_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                call_id = call.get("id")
                if call_id:
                    requested_ids.add(str(call_id))
        elif isinstance(msg, ToolMessage) and msg.tool_call_id:
            resolved_ids.add(str(msg.tool_call_id))
    return requested_ids != resolved_ids


def compile_react_graph_memory(
    analyst: AnalystBundle,
    *,
    checkpointer: InMemorySaver | None = None,
    max_tool_calls_per_turn: int = DEFAULT_MAX_TOOL_CALLS_PER_TURN,
) -> tuple[Any, InMemorySaver]:
    """Compile ``react_graph_memory`` using ``InMemorySaver`` for chat sessions.

    Notes:
        - Checkpoints exist only in process memory and disappear when the
          Python process exits.
        - Creating a new ``thread_id`` isolates conversation history from prior
          threads without guaranteeing deletion of older checkpoints.
    """
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    graph = compile_react_graph(
        analyst,
        checkpointer=saver,
        max_tool_calls_per_turn=max_tool_calls_per_turn,
    )
    return graph, saver


class ChatSession:
    """Thread-scoped session helper for invoking ``react_graph_memory``.

    Submits only the single new ``HumanMessage`` on each turn (never replaying
    prior history as input), keeps per-turn tool-call limits separate from
    session history, and protects against corrupted tool-call sequences after
    failed turns.
    """

    def __init__(
        self,
        graph: Any,
        *,
        thread_id: str | None = None,
        recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    ) -> None:
        if recursion_limit < 1:
            raise ValueError("recursion_limit must be at least 1.")
        self.graph: Any = graph
        self.thread_id: str = (
            thread_id.strip()
            if isinstance(thread_id, str) and thread_id.strip()
            else uuid.uuid4().hex
        )
        self.recursion_limit: int = recursion_limit

    @property
    def config(self) -> dict[str, Any]:
        """Return the LangGraph invocation config for the active thread."""
        return {
            "configurable": {"thread_id": self.thread_id},
            "recursion_limit": self.recursion_limit,
        }

    def new_thread(self, thread_id: str | None = None) -> str:
        """Start a clean, isolated thread ID without deleting prior checkpoints."""
        self.thread_id = (
            thread_id.strip()
            if isinstance(thread_id, str) and thread_id.strip()
            else uuid.uuid4().hex
        )
        return self.thread_id

    def get_history(self) -> list[BaseMessage]:
        """Return the messages currently stored for the active thread."""
        if not hasattr(self.graph, "get_state"):
            return []
        snapshot = self.graph.get_state(self.config)
        values = getattr(snapshot, "values", None)
        if isinstance(values, Mapping):
            stored = values.get("messages")
            if isinstance(stored, list):
                return list(stored)
        return []

    def send(self, user_text: str) -> dict[str, Any]:
        """Send only the new ``HumanMessage`` for this turn on the active thread.

        If a turn hits ``recursion_limit`` or fails in a way that leaves an
        unresolved tool call in the active checkpoint, the session resets to a
        clean thread so subsequent turns never encounter invalid tool-message
        ordering.
        """
        new_message = HumanMessage(content=user_text)
        try:
            return self.graph.invoke(
                {"messages": [new_message]},
                config=self.config,
            )
        except GraphRecursionError:
            thread_reset = False
            if has_unresolved_tool_calls(self.get_history()):
                self.new_thread()
                thread_reset = True
            return {
                "messages": [
                    new_message,
                    AIMessage(content=RECURSION_LIMIT_MESSAGE),
                ],
                "limit_exceeded": "recursion_limit",
                "thread_reset": thread_reset,
            }
        except Exception:
            if has_unresolved_tool_calls(self.get_history()):
                self.new_thread()
            raise
