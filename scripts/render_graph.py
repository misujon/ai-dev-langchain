"""Export the compiled ReAct LangGraph workflow as a local Mermaid diagram.

Usage:
    python -m scripts.render_graph
    python -m scripts.render_graph --output docs/graph.mmd

Design guarantees:
- Uses a non-calling fake model and dummy providers: zero network calls, zero
  ``.env`` reads, and zero remote diagram uploads.
- Optional local PNG rendering (if Mermaid CLI ``mmdc`` is installed locally):
    mmdc -i docs/graph.mmd -o docs/graph.png
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from crypto_agent.analyst import build_analyst
from crypto_agent.config import Settings
from crypto_agent.graph import compile_react_graph
from crypto_agent.tools import create_crypto_tools

DEFAULT_OUTPUT_PATH = Path("docs/graph.mmd")


class _NonCallingProvider:
    """Placeholder provider that refuses any network execution."""

    def get_crypto_list(self) -> Any:
        raise RuntimeError("render_graph must not call providers.")

    def get_crypto_data(self, symbol: str) -> Any:
        raise RuntimeError("render_graph must not call providers.")

    def get_everything(self, query: str, **kwargs: Any) -> Any:
        raise RuntimeError("render_graph must not call providers.")


class _NonCallingModel:
    """Fake model for offline graph compilation and Mermaid export."""

    def bind_tools(self, tools: list[Any]) -> _NonCallingModel:
        return self

    def invoke(self, messages: list[Any]) -> Any:
        raise RuntimeError("render_graph must not invoke the model.")


def render_mermaid_diagram() -> str:
    """Compile the ReAct graph offline and return its Mermaid source."""
    synthetic_settings = Settings(
        openai_api_key="render-only-placeholder",
        freecrypto_token="render-only-placeholder",
        newsapi_key="render-only-placeholder",
        openai_model="gpt-6-luna",
    )
    provider = _NonCallingProvider()
    tools = create_crypto_tools(provider, provider)  # type: ignore[arg-type]
    analyst = build_analyst(
        synthetic_settings,
        tools,
        chat_model=_NonCallingModel(),
    )
    react_graph = compile_react_graph(analyst)
    mermaid_text = react_graph.get_graph(xray=True).draw_mermaid()
    return mermaid_text.rstrip() + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``scripts.render_graph``."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.render_graph",
        description=(
            "Export the LangGraph ReAct workflow as Mermaid text without "
            "calling external APIs or uploading the diagram. For optional "
            "local PNG rendering if mmdc is installed: "
            "mmdc -i docs/graph.mmd -o docs/graph.png"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output Mermaid file path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    out: TextIO | None = None,
) -> int:
    """Generate and save the Mermaid diagram locally."""
    stdout = out if out is not None else sys.stdout
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    mermaid_source = render_mermaid_diagram()
    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(mermaid_source, encoding="utf-8")
    print(f"Wrote Mermaid diagram to {output_path}", file=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
