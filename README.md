# Crypto Market Analysis AI Agent

A Python CLI-based AI research assistant built with LangChain, LangGraph, OpenAI, FreeCryptoAPI, and NewsAPI.

## Current Status

- **Phase 01 (Configuration):** Package scaffold, dependency declarations, `.gitignore` rules, `.env.example`, runtime configuration validation (`crypto_agent.config`), and offline tests.

## Environment & Dependencies

Use your existing activated virtual environment from the project root.

Install runtime and development dependencies manually:

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
```

## Configuration

Copy `.env.example` to `.env` locally (never commit `.env`) and set:

- `OPENAI_API_KEY` (required, nonblank)
- `FREECRYPTO_TOKEN` (required, nonblank)
- `NEWSAPI_KEY` (required, nonblank)
- `OPENAI_MODEL` (optional; defaults to `gpt-6-luna`)

At runtime, `crypto_agent.config` loads `.env` using `load_dotenv(override=False)`, meaning already-exported shell environment variables take precedence over `.env`.

Validate configuration without exposing secrets:

```bash
python -m crypto_agent.config --check
```

## Offline Tests

Run the offline test suite (uses injected synthetic settings and never reads `.env` or calls external APIs):

```bash
python -m pytest -q
```
