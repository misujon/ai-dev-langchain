"""Global offline safeguards for pytest collection and test execution.

Guarantees that default ``pytest`` runs:
1. Cannot open outbound network sockets to external providers.
2. Cannot read a local ``.env`` file via ``crypto_agent.config.load_dotenv``.
3. Run with synthetic dummy credentials in ``os.environ`` instead of real keys.
"""

from __future__ import annotations

import socket
from typing import Any

import pytest

from crypto_agent import config as config_module

DUMMY_TEST_ENV: dict[str, str] = {
    "OPENAI_API_KEY": "pytest-dummy-openai-key",
    "FREECRYPTO_TOKEN": "pytest-dummy-freecrypto-token",
    "NEWSAPI_KEY": "pytest-dummy-newsapi-key",
    "OPENAI_MODEL": "gpt-6-luna",
}


def _blocked_network(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("Outbound network access is blocked during offline pytest runs.")


def _noop_load_dotenv(*args: Any, **kwargs: Any) -> bool:
    return False


@pytest.fixture(autouse=True)
def enforce_offline_test_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block network sockets, disable ``.env`` reads, and inject dummy env vars."""
    monkeypatch.setattr(socket, "create_connection", _blocked_network)
    monkeypatch.setattr(socket.socket, "connect", _blocked_network)
    monkeypatch.setattr(config_module, "load_dotenv", _noop_load_dotenv)
    for key, value in DUMMY_TEST_ENV.items():
        monkeypatch.setenv(key, value)
