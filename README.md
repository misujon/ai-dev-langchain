# Crypto Market Analysis AI Agent

A modular, tested Python CLI research assistant built with **LangChain**, **LangGraph**, **OpenAI** (Responses API), **FreeCryptoAPI**, and **NewsAPI**.

## Business Objective

Provide an evidence-based cryptocurrency market research assistant that dynamically selects tools to retrieve supported coin listings, current market metrics, and dated news articles, explains findings clearly (separating factual observations from interpretation), and maintains multi-turn context within a conversation thread.

Price forecasts, trade execution, wallets, and personalized buy/sell recommendations are explicitly out of scope.

---

## Technology Stack & Architecture

- **Orchestration:** Explicit two-node LangGraph ReAct workflow (`StateGraph(MessagesState)`, `START`, `END`, `ToolNode`, `tools_condition`, `InMemorySaver`).
- **LLM & Tools:** `langchain-openai` (`ChatOpenAI`, Responses API) and `langchain-core` (`@tool`, `SystemMessage`, `HumanMessage`).
- **External APIs:** `requests` (FreeCryptoAPI v1) and `newsapi-python` (`NewsApiClient` with timeout-bounded `TimeoutSession`).
- **Config & Quality:** `python-dotenv` (`load_dotenv(override=False)`), `pytest`, and `ruff`.

```text
crypto_agent/
├── __init__.py       # Package exports (no import-time clients or .env reads)
├── __main__.py       # Entry point: python -m crypto_agent
├── config.py         # Settings validation, optional runtime knobs, secret redaction, --check CLI
├── providers.py      # Injectable FreeCryptoAPI, NewsAPI (mode mapping), and OpenAI adapters
├── tools.py          # Three validated @tool wrappers returning strict RFC 8259 JSON
├── analyst.py        # Centralized SystemMessage rules, ChatOpenAI setup, single bind_tools
├── graph.py          # Explicit two-node ReAct graph, bounds, InMemorySaver & ChatSession
└── cli.py            # Resilient interactive terminal chat (/help, /new, /clear, /history, /tools, /exit)
scripts/
├── __init__.py
├── check_apis.py     # Manual live provider probes (list, data, news, model)
├── render_graph.py   # Offline Mermaid export (docs/graph.mmd) & optional local --png
└── demo.py           # One-turn stateless demo (list, data, news, compare, xrp-doge; --trace, --detailed, --live)
tests/
├── conftest.py       # Offline socket block, .env read block, dummy settings
└── test_*.py         # Automated offline unit, scenario, memory, CLI, and guard tests
docs/
├── Antigravity_Guide.md
├── Crypto_Agent_Plan.pdf
├── graph.mmd         # Exported LangGraph Mermaid diagram
└── verification.md   # Requirement-by-requirement verification record
```

---

## Prerequisites & Dependency Installation

Use your existing activated virtual environment from the project root (Python 3.11+ recommended; verified on Python 3.15.2).

**macOS / Linux:**
```bash
source .venv/bin/activate
python -c "import sys; print(sys.executable); print(sys.prefix != sys.base_prefix)"
python -m pip --version
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable); print(sys.prefix != sys.base_prefix)"
python -m pip --version
```

Install runtime and development dependencies manually after reviewing `requirements.txt` and `requirements-dev.txt`:

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
```

### Resolved Tested Versions (Python 3.15.2)
- `langgraph==1.3.6`
- `langchain-core==1.9.6`
- `langchain-openai==1.8.11`
- `requests==2.34.2`
- `python-dotenv==1.2.5`
- `newsapi-python==0.2.7`
- `pytest==9.2.0`
- `ruff==0.17.8`

### Reproducible Lock File (Optional Manual Step)
```bash
# macOS / Linux
python -m venv /tmp/crypto_agent_lock_venv
/tmp/crypto_agent_lock_venv/bin/python -m pip install -r requirements.txt
/tmp/crypto_agent_lock_venv/bin/python -m pip freeze --exclude-editable > requirements.lock.txt
rm -rf /tmp/crypto_agent_lock_venv
```

---

## Environment & OpenAI Model Configuration

Copy `.env.example` to `.env` locally (never commit `.env` to Git):

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `OPENAI_API_KEY` | Yes | — | OpenAI API key for `ChatOpenAI` |
| `FREECRYPTO_TOKEN` | Yes | — | Bearer token for FreeCryptoAPI v1 |
| `NEWSAPI_KEY` | Yes | — | API key for NewsAPI `get_everything` |
| `OPENAI_MODEL` | No | `gpt-6-luna` | OpenAI model ID (never silently substituted) |
| `OPENAI_TIMEOUT` | No | `45` | `ChatOpenAI` request timeout in seconds |
| `HTTP_TIMEOUT` | No | `30` | HTTP timeout in seconds for FreeCryptoAPI and NewsAPI |
| `MAX_TOOL_CALLS` | No | `8` | Per-turn cap on total tool calls (counting parallel calls) |
| `GRAPH_RECURSION_LIMIT` | No | `12` | LangGraph `recursion_limit` per turn |
| `NEWS_DEFAULT_LIMIT` | No | `5` | Default article limit for news queries |
| `NEWS_MAX_ITEMS` | No | `10` | Upper bound on articles returned by `crypto_news_tool` |
| `NEWS_DELAY_HOURS` | No | `24` | Disclosed developer-plan news delay in hours |
| `DEBUG` | No | `false` | Optional debug flag |

Validate your configuration without printing secrets:

```bash
python -m crypto_agent.config --check
```

---

## API Provider Setup & Endpoint Testing

Manual live probes contact external services and may consume API quota:

```bash
python -m scripts.check_apis list
python -m scripts.check_apis data BTC
python -m scripts.check_apis news bitcoin
python -m scripts.check_apis model
```

---

## LangChain Tools

All three `@tool` functions in `crypto_agent/tools.py` return strict RFC 8259 JSON (`allow_nan=False`) with `status`, `provider`, and `retrieved_at_utc` on success, or `{"status": false, "provider": ..., "error_code": ..., "message": ...}` on failure:

1. **`crypto_list_tool(limit: int = 25, randomize: bool = False)`**
   - Supports direct arrays and verified envelopes, alternate keys (`symbol`/`Symbol`/`ticker`, `name`/`Name`), bounds `limit` to `1..100`, deduplicates symbols, and samples before truncation when `randomize=True`.
2. **`crypto_data_tool(symbol: str)`**
   - Normalizes one ticker (`strip().upper()`), preserves original provider field names, values (`0` kept distinct from `null`), currency, available metrics, and source time, and rejects mismatched coins.
3. **`crypto_news_tool(query: str = "crypto", mode: str = "top", max_items: int = 5)`**
   - Maps modes to NewsAPI `sort_by`: `top -> publishedAt` (compatibility alias for latest available articles), `latest -> publishedAt`, `relevant -> relevancy`, `popular -> popularity`. Rejects unsupported modes.
   - Normalizes `title`, `source` (`source.name`), `url`, `publishedAt`, truncated `description` (300 chars), and truncated `content` (500 chars), deduplicates links, reports actual `totalResults`, `returned`, `news_delay_hours`, and shortages.

---

## LangGraph Workflow & Visualization

The explicit two-node ReAct graph (`START -> assistant -> tools_condition -> tools -> assistant` / `END`) is exported locally without remote uploads:

```bash
python -m scripts.render_graph
cat docs/graph.mmd
```

Optional local PNG generation (requires local Mermaid CLI `mmdc`, installed manually via `npm install -g @mermaid-js/mermaid-cli`):

```bash
python -m scripts.render_graph --png
```

---

## Conversation Memory & Interactive CLI

Start the interactive terminal chat:

```bash
python -m crypto_agent
```

### Supported CLI Commands
- `/help` — Show available commands
- `/new` — Start a fresh, isolated conversation thread
- `/clear` — Clear terminal output without deleting conversation memory
- `/history` — Show sanitized user questions and final assistant responses for the active thread
- `/tools` — List the registered tools and their purposes
- `/exit`, `exit`, `quit`, `Ctrl+C`, `Ctrl+D` — Exit cleanly

### Example Multi-Turn Conversation
1. `Compare XRP and DOGE using their available market data and recent news.`
2. `Which one did you say was stronger again? Summarize the main reasons.`
3. `What about Ethereum? Compare it with the previous two.`
4. `/new` -> `Which one was stronger again?` (asks for clarification; no prior context).

Memory is stored in process RAM via `InMemorySaver` and **disappears when the process exits**.

---

## Automated Offline Testing & Live Demo Testing

Default `pytest` runs block outbound sockets, disable `.env` loading, and inject synthetic settings (`tests/conftest.py`):

```bash
python -m pytest -q
python -m ruff check crypto_agent scripts tests
python -m ruff format --check crypto_agent scripts tests
```

Run offline demo scenarios with sanitized traces (no credentials or network required):

```bash
python -m scripts.demo --case list --trace
python -m scripts.demo --case data --trace
python -m scripts.demo --case news --trace
python -m scripts.demo --case compare --trace
python -m scripts.demo --case xrp-doge --trace --detailed
```

Run live demo evaluations manually (requires valid `.env` credentials and consumes API credits):

```bash
python -m scripts.demo --case compare --live --trace
python -m scripts.demo --case xrp-doge --live --trace
```

---

## Token Optimization, API Limitations & Troubleshooting

- **Token & cost optimization:** Clients, models, and compiled graphs are initialized once per process; article `description` (300 chars) and `content` (500 chars) are truncated; list sizes (`1..100`), news counts (`1..10`), tool calls per turn (`8`), and recursion steps (`12`) are bounded; token usage metadata is surfaced when returned by the model without guessing monetary prices.
- **NewsAPI Developer limitation:** Articles may be delayed by up to **24 hours** and should never be described as live breaking news.
- **Troubleshooting:**
  - **HTTP 401 / 403:** Verify credentials in `.env` and provider plan entitlements.
  - **HTTP 429:** Pause requests and respect the provider retry window.
  - **Model errors (404 / Responses API):** Verify account access to `OPENAI_MODEL` (default `gpt-6-luna`) or set an accessible model in `OPENAI_MODEL`.
  - **Missing PNG tool (`mmdc`):** Install `@mermaid-js/mermaid-cli` locally; Mermaid `.mmd` export always works offline with zero extra dependencies.
