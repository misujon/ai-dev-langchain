"""Offline unit tests for ``crypto_agent.config``.

All tests use injected synthetic mappings or mocked ``load_dotenv`` calls and
never read local ``.env`` files or contact external services.
"""

from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

from crypto_agent import config
from crypto_agent.config import (
    DEFAULT_OPENAI_MODEL,
    REQUIRED_ENV_VARS,
    ConfigurationError,
    Settings,
    load_settings,
    main,
)

SYNTHETIC_ENV: dict[str, str] = {
    "OPENAI_API_KEY": "test-openai-secret-123",
    "FREECRYPTO_TOKEN": "test-freecrypto-secret-456",
    "NEWSAPI_KEY": "test-newsapi-secret-789",
}


class TestConfigValidation(unittest.TestCase):
    """Verify settings loading, validation, overrides, and redaction."""

    def test_load_settings_with_valid_injected_env_uses_default_model(self) -> None:
        settings = load_settings(env=SYNTHETIC_ENV)

        self.assertEqual(settings.openai_api_key, "test-openai-secret-123")
        self.assertEqual(settings.freecrypto_token, "test-freecrypto-secret-456")
        self.assertEqual(settings.newsapi_key, "test-newsapi-secret-789")
        self.assertEqual(settings.openai_model, DEFAULT_OPENAI_MODEL)
        self.assertEqual(settings.model, "gpt-6-luna")

    def test_load_settings_strips_surrounding_whitespace(self) -> None:
        padded_env = {
            "OPENAI_API_KEY": "  test-openai-secret-123  ",
            "FREECRYPTO_TOKEN": "\ttest-freecrypto-secret-456\n",
            "NEWSAPI_KEY": " test-newsapi-secret-789 ",
            "OPENAI_MODEL": "  custom-model-v2  ",
        }
        settings = load_settings(env=padded_env)

        self.assertEqual(settings.openai_api_key, "test-openai-secret-123")
        self.assertEqual(settings.freecrypto_token, "test-freecrypto-secret-456")
        self.assertEqual(settings.newsapi_key, "test-newsapi-secret-789")
        self.assertEqual(settings.openai_model, "custom-model-v2")

    def test_load_settings_preserves_model_override_verbatim(self) -> None:
        env = {**SYNTHETIC_ENV, "OPENAI_MODEL": "gpt-4.1-mini"}
        settings = load_settings(env=env)

        self.assertEqual(settings.openai_model, "gpt-4.1-mini")
        self.assertEqual(settings.model, "gpt-4.1-mini")

    def test_blank_model_falls_back_to_default(self) -> None:
        env = {**SYNTHETIC_ENV, "OPENAI_MODEL": "   "}
        settings = load_settings(env=env)

        self.assertEqual(settings.openai_model, DEFAULT_OPENAI_MODEL)

    def test_optional_runtime_settings_parse_and_validate(self) -> None:
        env = {
            **SYNTHETIC_ENV,
            "OPENAI_TIMEOUT": "60",
            "HTTP_TIMEOUT": "20.5",
            "MAX_TOOL_CALLS": "6",
            "GRAPH_RECURSION_LIMIT": "10",
            "NEWS_DEFAULT_LIMIT": "4",
            "NEWS_MAX_ITEMS": "12",
            "NEWS_DELAY_HOURS": "24",
            "DEBUG": "true",
        }
        settings = load_settings(env=env)

        self.assertEqual(settings.openai_timeout, 60.0)
        self.assertEqual(settings.http_timeout, 20.5)
        self.assertEqual(settings.max_tool_calls, 6)
        self.assertEqual(settings.graph_recursion_limit, 10)
        self.assertEqual(settings.news_default_limit, 4)
        self.assertEqual(settings.news_max_items, 12)
        self.assertEqual(settings.news_delay_hours, 24)
        self.assertTrue(settings.debug)

        with self.assertRaises(ConfigurationError) as bad_num:
            load_settings(env={**SYNTHETIC_ENV, "HTTP_TIMEOUT": "not-a-number"})
        self.assertEqual(bad_num.exception.missing_vars, ("HTTP_TIMEOUT",))

        with self.assertRaises(ConfigurationError) as bad_bool:
            load_settings(env={**SYNTHETIC_ENV, "DEBUG": "maybe"})
        self.assertEqual(bad_bool.exception.missing_vars, ("DEBUG",))

    def test_missing_all_required_vars_reports_names_only(self) -> None:
        with self.assertRaises(ConfigurationError) as ctx:
            load_settings(env={})

        self.assertEqual(ctx.exception.missing_vars, REQUIRED_ENV_VARS)
        message = str(ctx.exception)
        for name in REQUIRED_ENV_VARS:
            self.assertIn(name, message)

    def test_missing_single_var_reports_only_missing_name(self) -> None:
        partial_env = {
            "OPENAI_API_KEY": "test-openai-secret-123",
            "NEWSAPI_KEY": "test-newsapi-secret-789",
        }
        with self.assertRaises(ConfigurationError) as ctx:
            load_settings(env=partial_env)

        self.assertEqual(ctx.exception.missing_vars, ("FREECRYPTO_TOKEN",))
        message = str(ctx.exception)
        self.assertIn("FREECRYPTO_TOKEN", message)
        self.assertNotIn("test-openai-secret-123", message)
        self.assertNotIn("test-newsapi-secret-789", message)

    def test_blank_and_whitespace_values_are_rejected(self) -> None:
        blank_env = {
            "OPENAI_API_KEY": "",
            "FREECRYPTO_TOKEN": "   \t\n ",
            "NEWSAPI_KEY": "test-newsapi-secret-789",
        }
        with self.assertRaises(ConfigurationError) as ctx:
            load_settings(env=blank_env)

        self.assertEqual(
            ctx.exception.missing_vars,
            ("OPENAI_API_KEY", "FREECRYPTO_TOKEN"),
        )
        self.assertNotIn("test-newsapi-secret-789", str(ctx.exception))

    def test_direct_settings_instantiation_rejects_blank_values(self) -> None:
        with self.assertRaises(ConfigurationError) as ctx:
            Settings(
                openai_api_key="valid-key",
                freecrypto_token="   ",
                newsapi_key="valid-news",
                openai_model="",
            )

        self.assertEqual(
            ctx.exception.missing_vars,
            ("FREECRYPTO_TOKEN", "OPENAI_MODEL"),
        )
        self.assertNotIn("valid-key", str(ctx.exception))
        self.assertNotIn("valid-news", str(ctx.exception))

    def test_repr_and_str_redact_all_secrets(self) -> None:
        settings = load_settings(env=SYNTHETIC_ENV)
        rendered_repr = repr(settings)
        rendered_str = str(settings)

        for secret in SYNTHETIC_ENV.values():
            self.assertNotIn(secret, rendered_repr)
            self.assertNotIn(secret, rendered_str)

        self.assertIn("[REDACTED]", rendered_repr)
        self.assertIn(DEFAULT_OPENAI_MODEL, rendered_repr)

    def test_injected_env_does_not_call_load_dotenv(self) -> None:
        with patch.object(config, "load_dotenv") as mock_load_dotenv:
            load_settings(env=SYNTHETIC_ENV)
            mock_load_dotenv.assert_not_called()

    def test_runtime_load_dotenv_uses_override_false(self) -> None:
        with (
            patch.object(config, "load_dotenv") as mock_load_dotenv,
            patch.dict(os.environ, SYNTHETIC_ENV, clear=True),
        ):
            settings = load_settings(env=None, load_env_file=True)

            mock_load_dotenv.assert_called_once_with(
                dotenv_path=None,
                override=False,
            )
            self.assertEqual(settings.openai_model, DEFAULT_OPENAI_MODEL)

    def test_runtime_load_env_file_false_skips_load_dotenv(self) -> None:
        with (
            patch.object(config, "load_dotenv") as mock_load_dotenv,
            patch.dict(os.environ, SYNTHETIC_ENV, clear=True),
        ):
            load_settings(env=None, load_env_file=False)
            mock_load_dotenv.assert_not_called()

    def test_shell_env_takes_precedence_with_override_false(self) -> None:
        dotenv_values = {
            "OPENAI_API_KEY": "dotenv-openai-key",
            "FREECRYPTO_TOKEN": "dotenv-crypto-token",
            "NEWSAPI_KEY": "dotenv-news-key",
            "OPENAI_MODEL": "dotenv-model",
        }
        shell_env = {
            "OPENAI_API_KEY": "shell-openai-key",
            "OPENAI_MODEL": "shell-model",
        }

        def fake_load_dotenv(dotenv_path=None, override: bool = False) -> bool:
            for key, value in dotenv_values.items():
                if override or key not in os.environ:
                    os.environ[key] = value
            return True

        with (
            patch.object(config, "load_dotenv", side_effect=fake_load_dotenv),
            patch.dict(os.environ, shell_env, clear=True),
        ):
            settings = load_settings(env=None, load_env_file=True)

            self.assertEqual(settings.openai_api_key, "shell-openai-key")
            self.assertEqual(settings.freecrypto_token, "dotenv-crypto-token")
            self.assertEqual(settings.newsapi_key, "dotenv-news-key")
            self.assertEqual(settings.openai_model, "shell-model")


class TestConfigCliCheck(unittest.TestCase):
    """Verify ``python -m crypto_agent.config --check`` CLI behavior."""

    def test_check_flag_success_prints_presence_and_model_only(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        env = {**SYNTHETIC_ENV, "OPENAI_MODEL": "gpt-6-luna"}

        exit_code = main(["--check"], env=env, out=stdout, err=stderr)

        self.assertEqual(exit_code, 0)
        self.assertEqual(stderr.getvalue(), "")
        output = stdout.getvalue()
        self.assertIn("OPENAI_API_KEY: present", output)
        self.assertIn("FREECRYPTO_TOKEN: present", output)
        self.assertIn("NEWSAPI_KEY: present", output)
        self.assertIn("OPENAI_MODEL: gpt-6-luna", output)
        for secret in SYNTHETIC_ENV.values():
            self.assertNotIn(secret, output)

    def test_check_flag_missing_values_returns_nonzero_and_redacts_secrets(
        self,
    ) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        partial_env = {
            "OPENAI_API_KEY": "test-openai-secret-123",
            "FREECRYPTO_TOKEN": "   ",
        }

        exit_code = main(["--check"], env=partial_env, out=stdout, err=stderr)

        self.assertEqual(exit_code, 1)
        out_text = stdout.getvalue()
        err_text = stderr.getvalue()

        self.assertIn("OPENAI_API_KEY: present", out_text)
        self.assertIn("FREECRYPTO_TOKEN: missing", out_text)
        self.assertIn("NEWSAPI_KEY: missing", out_text)
        self.assertIn(f"OPENAI_MODEL: {DEFAULT_OPENAI_MODEL}", out_text)
        self.assertIn("FREECRYPTO_TOKEN", err_text)
        self.assertIn("NEWSAPI_KEY", err_text)
        self.assertNotIn("test-openai-secret-123", out_text)
        self.assertNotIn("test-openai-secret-123", err_text)

    def test_missing_check_flag_prints_help_and_returns_2(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()

        exit_code = main([], env=SYNTHETIC_ENV, out=stdout, err=stderr)

        self.assertEqual(exit_code, 2)
        self.assertIn("--check", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
