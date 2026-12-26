"""Package entry point for ``python -m crypto_agent``."""

from __future__ import annotations

from crypto_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
