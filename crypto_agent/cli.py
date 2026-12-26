"""Interactive terminal chat application for the Crypto Market Analysis Agent.

Run via ``python -m crypto_agent``.

Supported interactive commands:
    /help      Show available commands.
    /new       Start a fresh, isolated conversation thread.
    /clear     Clear terminal screen without deleting conversation memory.
    /history   Show sanitized questions and final answers for the active thread.
    /tools     List the registered tools and their purposes.
    /exit      Exit the application cleanly (also ``exit``, ``quit``, Ctrl+C, Ctrl+D).
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import requests
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.errors import GraphRecursionError

from crypto_agent.analyst import build_analyst
from crypto_agent.config import ConfigurationError, Settings, load_settings
from crypto_agent.graph import (
    DEFAULT_RECURSION_LIMIT,
    RECURSION_LIMIT_MESSAGE,
    ChatSession,
    compile_react_graph_memory,
)
from crypto_agent.providers import (
    FreeCryptoClient,
    NewsAPIClientAdapter,
    ProviderError,
)
from crypto_agent.tools import create_crypto_tools

EXIT_COMMANDS = frozenset({"exit", "quit", "/exit"})
HELP_COMMAND: str = "/help"
NEW_THREAD_COMMAND: str = "/new"
CLEAR_COMMAND: str = "/clear"
HISTORY_COMMAND: str = "/history"
TOOLS_COMMAND: str = "/tools"

EMPTY_RESPONSE_RETRY_MESSAGE: str = (
    "I did not receive a final answer for that turn. Please try asking again."
)

WELCOME_BANNER_TEMPLATE: str = (
    "Crypto Market Analysis AI Agent\n"
    "Powered by LangGraph and OpenAI (Model: {model})\n"
    "Market research and cryptocurrency news assistant.\n"
    "Note: NewsAPI Developer data may be delayed up to {delay_hours} hours; "
    "conversation memory lasts until exit.\n"
    "Type /help to view commands. Type exit or quit (or Ctrl+C / Ctrl+D) to close."
)

HELP_TEXT: str = (
    "Available commands:\n"
    "  /help     Show available commands\n"
    "  /new      Start a fresh conversation thread\n"
    "  /clear    Clear terminal output without deleting memory\n"
    "  /history  Show questions and final answers for the active thread\n"
    "  /tools    List registered research tools and their purposes\n"
    "  /exit     Exit the application (also: exit, quit, Ctrl+C, Ctrl+D)"
)

TOOLS_SUMMARY_TEXT: str = (
    "Registered tools:\n"
    "  1. crypto_list_tool  - Discover supported cryptocurrency symbols and names\n"
    "  2. crypto_data_tool  - Retrieve current market metrics for a single ticker\n"
    "  3. crypto_news_tool  - Retrieve recent English crypto news (modes: top, latest, relevant, popular)"
)


def extract_current_turn_reply(messages: Sequence[BaseMessage]) -> str:
    """Extract visible final AI text strictly from the current turn.

    Scans only messages after the most recent ``HumanMessage`` so stale replies
    from earlier turns are never returned. Skips tool-call AI messages,
    ``ToolMessage``s, and non-text / private reasoning content blocks.
    """
    start_idx = 0
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            start_idx = idx + 1
            break

    current_turn = messages[start_idx:]
    for msg in reversed(current_turn):
        if not isinstance(msg, AIMessage):
            continue
        if getattr(msg, "tool_calls", None):
            continue
        text = _extract_visible_text(msg.content)
        if text:
            return text
    return ""


def _extract_visible_text(content: Any) -> str:
    """Extract visible text from a plain string or structured content blocks."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                stripped = block.strip()
                if stripped:
                    parts.append(stripped)
            elif isinstance(block, Mapping):
                block_type = str(block.get("type", "")).lower()
                if block_type in {"reasoning", "thinking", "tool_use", "function_call"}:
                    continue
                if block_type and block_type not in {"text", "output_text"}:
                    continue
                text_val = block.get("text")
                if isinstance(text_val, str) and text_val.strip():
                    parts.append(text_val.strip())
        return "\n".join(parts)
    return ""


def format_thread_history(messages: Sequence[BaseMessage]) -> str:
    """Format sanitized user questions and final assistant answers for one thread."""
    entries: list[str] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            text = _extract_visible_text(msg.content)
            if text:
                entries.append(f"You: {text}")
        elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            text = _extract_visible_text(msg.content)
            if text:
                entries.append(f"Assistant: {text}")
    if not entries:
        return "No conversation history in the active thread yet."
    return "\n".join(entries)


def format_recoverable_error(exc: Exception) -> str:
    """Convert runtime exceptions into safe, user-friendly terminal messages."""
    if isinstance(exc, GraphRecursionError):
        return RECURSION_LIMIT_MESSAGE

    if isinstance(exc, ProviderError):
        if exc.code == "timeout":
            return (
                "The request timed out while contacting a data provider. Please retry."
            )
        if exc.code == "auth_error":
            return (
                "Authentication or access was denied by a provider. "
                "Verify your credentials and plan entitlements."
            )
        if exc.code == "rate_limited":
            return (
                "A provider rate limit or quota was reached. "
                "Wait briefly before trying again."
            )
        if exc.code == "network_error":
            return "A network error occurred while contacting a provider. Please retry."
        return f"Provider error ({exc.code}). Please try again."

    status_code = getattr(exc, "status_code", None)
    exc_name = type(exc).__name__.lower()

    if isinstance(exc, (TimeoutError, requests.Timeout)) or "timeout" in exc_name:
        return "The request timed out. Please try again."
    if (
        status_code in (401, 403)
        or "authentication" in exc_name
        or "permission" in exc_name
    ):
        return (
            "Authentication or access was denied. Check your API keys and model access."
        )
    if status_code == 429 or "ratelimit" in exc_name:
        return "API quota or rate limit was reached. Please wait and try again."
    if (
        isinstance(exc, (ConnectionError, requests.RequestException))
        or "connection" in exc_name
    ):
        return "A network error interrupted the request. Please check connectivity and retry."

    return "Something went wrong during that turn. Please try again."


def build_runtime_graph(settings: Settings) -> Any:
    """Construct providers, tools, analyst, and ``react_graph_memory`` once."""
    freecrypto_client = FreeCryptoClient(
        token=settings.freecrypto_token,
        timeout=settings.http_timeout,
    )
    news_client = NewsAPIClientAdapter(
        api_key=settings.newsapi_key,
        timeout=settings.http_timeout,
    )
    tools = create_crypto_tools(
        freecrypto_client,
        news_client,
        news_max_items_limit=settings.news_max_items,
        news_delay_hours=settings.news_delay_hours,
    )
    analyst = build_analyst(settings, tools)
    react_graph_memory, _ = compile_react_graph_memory(
        analyst,
        max_tool_calls_per_turn=settings.max_tool_calls,
    )
    return react_graph_memory


def _default_clear_screen() -> None:
    """Clear terminal output using ANSI escape codes without touching memory."""
    print("\033[2J\033[H", end="", flush=True)


def run_cli(
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    error_fn: Callable[[str], None] | None = None,
    clear_fn: Callable[[], None] = _default_clear_screen,
    settings: Settings | None = None,
    settings_loader: Callable[[], Settings] = load_settings,
    graph: Any | None = None,
    session: ChatSession | None = None,
    recursion_limit: int | None = None,
) -> int:
    """Run the interactive terminal chat loop.

    Returns:
        ``0`` on clean exit, or ``1`` on startup failure.
    """
    err = error_fn if error_fn is not None else lambda msg: print(msg, file=sys.stderr)

    active_settings = settings
    if active_settings is None and graph is None and session is None:
        try:
            active_settings = settings_loader()
        except ConfigurationError as exc:
            err(f"Startup failed: {exc}")
            return 1
        except Exception:  # noqa: BLE001
            err("Startup failed while loading configuration.")
            return 1

    resolved_recursion_limit = (
        recursion_limit
        if recursion_limit is not None
        else (
            active_settings.graph_recursion_limit
            if active_settings is not None
            else DEFAULT_RECURSION_LIMIT
        )
    )

    active_session = session
    if active_session is None:
        active_graph = graph
        if active_graph is None:
            assert active_settings is not None
            try:
                active_graph = build_runtime_graph(active_settings)
            except Exception as exc:  # noqa: BLE001
                err(f"Startup failed: {format_recoverable_error(exc)}")
                return 1
        active_session = ChatSession(
            active_graph,
            recursion_limit=resolved_recursion_limit,
        )

    model_label = active_settings.model if active_settings is not None else "configured"
    delay_hours = (
        active_settings.news_delay_hours if active_settings is not None else 24
    )
    output_fn(
        WELCOME_BANNER_TEMPLATE.format(
            model=model_label,
            delay_hours=delay_hours,
        )
    )

    while True:
        try:
            raw_line = input_fn("\nYou> ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nGoodbye.")
            return 0

        user_text = raw_line.strip()
        if not user_text:
            continue

        lowered = user_text.lower()
        if lowered in EXIT_COMMANDS:
            output_fn("Goodbye.")
            return 0

        if lowered == HELP_COMMAND:
            output_fn(HELP_TEXT)
            continue

        if lowered == NEW_THREAD_COMMAND:
            active_session.new_thread()
            output_fn("Started a new conversation thread.")
            continue

        if lowered == CLEAR_COMMAND:
            clear_fn()
            continue

        if lowered == HISTORY_COMMAND:
            output_fn(format_thread_history(active_session.get_history()))
            continue

        if lowered == TOOLS_COMMAND:
            output_fn(TOOLS_SUMMARY_TEXT)
            continue

        try:
            result = active_session.send(user_text)
        except KeyboardInterrupt:
            output_fn("\nGoodbye.")
            return 0
        except Exception as exc:  # noqa: BLE001
            err(format_recoverable_error(exc))
            continue

        messages = result.get("messages") if isinstance(result, Mapping) else None
        reply_text = (
            extract_current_turn_reply(messages)
            if isinstance(messages, Sequence)
            else ""
        )
        if not reply_text:
            output_fn(EMPTY_RESPONSE_RETRY_MESSAGE)
        else:
            output_fn(f"\nAssistant>\n{reply_text}")


def main() -> int:
    """Entry point for ``python -m crypto_agent``."""
    return run_cli()
