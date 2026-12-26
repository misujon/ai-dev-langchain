"""Crypto Market Analysis AI Agent package.

This package avoids import-time side effects such as loading ``.env`` files or
instantiating external API clients.
"""

from crypto_agent.config import (
    DEFAULT_OPENAI_MODEL,
    REQUIRED_ENV_VARS,
    ConfigurationError,
    Settings,
    load_settings,
)

__all__ = [
    "DEFAULT_OPENAI_MODEL",
    "REQUIRED_ENV_VARS",
    "ConfigurationError",
    "Settings",
    "load_settings",
]
