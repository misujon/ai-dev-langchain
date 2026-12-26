"""Verify that default pytest runs enforce offline network and .env isolation."""

from __future__ import annotations

import os
import socket

import pytest

from crypto_agent import config as config_module


def test_outbound_socket_connection_is_blocked() -> None:
    with pytest.raises(RuntimeError, match="blocked"):
        socket.create_connection(("example.com", 443), timeout=1)


def test_dummy_settings_injected_and_dotenv_disabled() -> None:
    assert os.environ.get("OPENAI_API_KEY") == "pytest-dummy-openai-key"
    assert os.environ.get("FREECRYPTO_TOKEN") == "pytest-dummy-freecrypto-token"
    assert os.environ.get("NEWSAPI_KEY") == "pytest-dummy-newsapi-key"
    assert config_module.load_dotenv() is False
