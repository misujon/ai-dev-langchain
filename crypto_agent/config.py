"""Runtime configuration and credential validation for the crypto agent.

Design guarantees:
- No ``.env`` files are read and no API clients are created at import time.
- ``load_dotenv(override=False)`` is invoked only at runtime when reading from
  the process environment.
- Settings are injectable for offline testing without touching local files.
- Secret values are redacted from ``repr()``, ``str()``, error messages, and
  CLI output.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from dotenv import load_dotenv

DEFAULT_OPENAI_MODEL: str = "gpt-6-luna"
REQUIRED_ENV_VARS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "FREECRYPTO_TOKEN",
    "NEWSAPI_KEY",
)
_REDACTED: str = "[REDACTED]"


class ConfigurationError(ValueError):
    """Raised when required configuration values are missing or blank.

    Error messages intentionally list only environment variable names and never
    expose secret values.
    """

    def __init__(self, missing_vars: Sequence[str], message: str | None = None) -> None:
        self.missing_vars: tuple[str, ...] = tuple(missing_vars)
        if message is None:
            names = ", ".join(self.missing_vars)
            message = f"Missing or blank required configuration variables: {names}"
        super().__init__(message)


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for the Crypto Market Analysis Agent.

    Secret fields are redacted in ``repr()`` and ``str()`` to prevent accidental
    credential exposure in logs, tracebacks, or terminal output.
    """

    openai_api_key: str = field(repr=False)
    freecrypto_token: str = field(repr=False)
    newsapi_key: str = field(repr=False)
    openai_model: str = DEFAULT_OPENAI_MODEL

    def __post_init__(self) -> None:
        normalized_fields = {
            "openai_api_key": ("OPENAI_API_KEY", self.openai_api_key),
            "freecrypto_token": ("FREECRYPTO_TOKEN", self.freecrypto_token),
            "newsapi_key": ("NEWSAPI_KEY", self.newsapi_key),
            "openai_model": ("OPENAI_MODEL", self.openai_model),
        }
        missing: list[str] = []
        for attr_name, (env_name, raw_value) in normalized_fields.items():
            if not isinstance(raw_value, str) or not raw_value.strip():
                missing.append(env_name)
            else:
                object.__setattr__(self, attr_name, raw_value.strip())

        if missing:
            raise ConfigurationError(missing)

    @property
    def model(self) -> str:
        """Return the configured OpenAI model identifier."""
        return self.openai_model

    def __repr__(self) -> str:
        return (
            "Settings("
            f"openai_api_key={_REDACTED!r}, "
            f"freecrypto_token={_REDACTED!r}, "
            f"newsapi_key={_REDACTED!r}, "
            f"openai_model={self.openai_model!r}"
            ")"
        )

    def __str__(self) -> str:
        return self.__repr__()


def _resolve_source_env(
    env: Mapping[str, str] | None,
    *,
    load_env_file: bool,
    dotenv_path: str | Path | None,
) -> Mapping[str, str]:
    """Return the environment mapping to read from.

    When ``env`` is provided, it is used directly without reading any ``.env``
    file or mutating ``os.environ``.
    """
    if env is not None:
        return env

    if load_env_file:
        load_dotenv(dotenv_path=dotenv_path, override=False)

    return os.environ


def _resolve_model_id(source: Mapping[str, str]) -> str:
    """Resolve ``OPENAI_MODEL`` without silently substituting configured models."""
    raw_model = source.get("OPENAI_MODEL")
    if raw_model is None or not raw_model.strip():
        return DEFAULT_OPENAI_MODEL
    return raw_model.strip()


def check_environment(
    env: Mapping[str, str] | None = None,
    *,
    load_env_file: bool = True,
    dotenv_path: str | Path | None = None,
) -> tuple[dict[str, bool], str, tuple[str, ...]]:
    """Inspect credential presence and model configuration without exposing values.

    Returns:
        A tuple of ``(presence_flags, model_id, missing_var_names)``.
    """
    source = _resolve_source_env(
        env,
        load_env_file=load_env_file,
        dotenv_path=dotenv_path,
    )
    presence: dict[str, bool] = {}
    missing: list[str] = []

    for var_name in REQUIRED_ENV_VARS:
        raw_value = source.get(var_name)
        is_present = isinstance(raw_value, str) and bool(raw_value.strip())
        presence[var_name] = is_present
        if not is_present:
            missing.append(var_name)

    model_id = _resolve_model_id(source)
    return presence, model_id, tuple(missing)


def load_settings(
    env: Mapping[str, str] | None = None,
    *,
    load_env_file: bool = True,
    dotenv_path: str | Path | None = None,
) -> Settings:
    """Load and validate application settings.

    Args:
        env: Optional injected mapping of environment variables. When provided,
            local ``.env`` files are not read.
        load_env_file: When ``env`` is ``None``, whether to call
            ``load_dotenv(override=False)`` before reading ``os.environ``.
        dotenv_path: Optional explicit path to a ``.env`` file when
            ``load_env_file`` is ``True``.

    Returns:
        A validated, immutable :class:`Settings` instance.

    Raises:
        ConfigurationError: If any required credential is missing or blank.
    """
    source = _resolve_source_env(
        env,
        load_env_file=load_env_file,
        dotenv_path=dotenv_path,
    )
    _, model_id, missing = check_environment(env=source, load_env_file=False)
    if missing:
        raise ConfigurationError(missing)

    return Settings(
        openai_api_key=source["OPENAI_API_KEY"],
        freecrypto_token=source["FREECRYPTO_TOKEN"],
        newsapi_key=source["NEWSAPI_KEY"],
        openai_model=model_id,
    )


def format_check_report(presence: Mapping[str, bool], model_id: str) -> str:
    """Format a secret-free status report for CLI output."""
    lines = [
        f"{var_name}: {'present' if presence.get(var_name, False) else 'missing'}"
        for var_name in REQUIRED_ENV_VARS
    ]
    lines.append(f"OPENAI_MODEL: {model_id}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m crypto_agent.config``."""
    parser = argparse.ArgumentParser(
        prog="python -m crypto_agent.config",
        description="Validate crypto_agent configuration without printing secrets.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print credential presence flags and resolved OPENAI_MODEL only.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    load_env_file: bool = True,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Entry point for ``python -m crypto_agent.config``."""
    stdout = out if out is not None else sys.stdout
    stderr = err if err is not None else sys.stderr
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.check:
        parser.print_help(file=stdout)
        return 2

    presence, model_id, missing = check_environment(
        env=env,
        load_env_file=load_env_file,
    )
    print(format_check_report(presence, model_id), file=stdout)

    if missing:
        missing_list = ", ".join(missing)
        print(
            f"Configuration check failed. Missing or blank: {missing_list}",
            file=stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
