# Crypto Market Analysis AI Agent

A modular, tested Python CLI research assistant built with **LangChain**, **LangGraph**, **OpenAI** (Responses API), **FreeCryptoAPI**, and **NewsAPI**.

It retrieves supported coin listings, current market metrics, and dated news articles, synthesizes evidence-backed explanations (clearly separating observations from interpretation), and remembers follow-up questions within a conversation thread. Price forecasts, trade execution, wallets, and personalized buy/sell advice are explicitly out of scope.

---

## Project Structure

```text
crypto_agent/
├── __init__.py       # Package exports (no import-time clients or .env reads)
├── __main__.py       # Entry point: python -m crypto_agent
├── config.py         # Settings validation, secret redaction, --check CLI
├── providers.py      # Injectable FreeCryptoAPI, NewsAPI, and OpenAI adapters
├── tools.py          # Three validated @tool wrappers returning strict JSON
├── analyst.py        # SystemMessage rules, ChatOpenAI setup, single bind_tools
├── graph.py          # Explicit two-node ReAct graph, bounds, InMemorySaver & ChatSession
└── cli.py            # Resilient interactive terminal chat loop
scripts/
├── check_apis.py     # Manual live provider probes (list, data, news, model)
├── render_graph.py   # Offline Mermaid export to docs/graph.mmd
└── demo.py           # One-turn stateless demo (--case, --trace, optional --live)
tests/
├── conftest.py       # Offline socket block, .env read block, dummy settings
└── test_*.py         # Automated offline test suite
docs/
├── Antigravity_Guide.md
├── Crypto_Agent_Plan.pdf
├── graph.mmd         # Exported LangGraph Mermaid diagram
└── verification.md   # Offline & manual live verification record
```

---

## Virtual Environment & Dependencies

Use your existing activated virtual environment from the project root.

### Verify Your Interpreter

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

### Install Dependencies Manually

Review `requirements.txt` and `requirements-dev.txt`, then install:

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

### Creating a Reproducible Lock File (Manual)

To capture a clean project-only lock file (without unrelated global packages or private index URLs) after all tests pass:

```bash
# macOS / Linux
python -m venv /tmp/crypto_agent_lock_venv
/tmp/crypto_agent_lock_venv/bin/python -m pip install -r requirements.txt
/tmp/crypto_agent_lock_venv/bin/python -m pip freeze --exclude-editable > requirements.lock.txt
rm -rf /tmp/crypto_agent_lock_venv
```

```powershell
# Windows (PowerShell)
python -m venv $env:TEMP\crypto_agent_lock_venv
& "$env:TEMP\crypto_agent_lock_venv\Scripts\python.exe" -m pip install -r requirements.txt
& "$env:TEMP\crypto_agent_lock_venv\Scripts\python.exe" -m pip freeze --exclude-editable | Out-File -Encoding ascii requirements.lock.txt
Remove-Item -Recurse -Force $env:TEMP\crypto_agent_lock_venv
```

---

## Configuration & Model Override

Copy `.env.example` to `.env` locally (never commit `.env`):

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `OPENAI_API_KEY` | Yes (nonblank) | — | OpenAI API key for `ChatOpenAI` |
| `FREECRYPTO_TOKEN` | Yes (nonblank) | — | Bearer token for FreeCryptoAPI v1 |
| `NEWSAPI_KEY` | Yes (nonblank) | — | API key for NewsAPI `get_everything` |
| `OPENAI_MODEL` | No | `gpt-6-luna` | OpenAI model ID (never silently substituted) |

At runtime, `crypto_agent.config` calls `load_dotenv(override=False)`, so exported shell variables take precedence over `.env`. To override the model without editing source files, set `OPENAI_MODEL` in `.env` or your shell.

Validate configuration without exposing secrets:

```bash
python -m crypto_agent.config --check
```

---

## Running Offline (No Credentials or Network Required)

Default `pytest` collection and execution block outbound sockets, disable `.env` reads, and inject synthetic settings automatically via `tests/conftest.py`.

```bash
python -m pytest -q
python -m ruff check crypto_agent scripts tests
python -m ruff format --check crypto_agent scripts tests
python -m scripts.render_graph
python -m scripts.demo --case compare --trace
```

---

## Manual Live Provider Probes

These commands contact external APIs and may consume quota:

```bash
python -m scripts.check_apis list
python -m scripts.check_apis data BTC
python -m scripts.check_apis news bitcoin
python -m scripts.check_apis model
```

Each command prints sanitized JSON (field names, counts, and one redacted sample) without exposing credentials or raw exceptions.

---

## Tool Contracts

All three `@tool` functions in `crypto_agent/tools.py` return strict RFC 8259 JSON strings (`allow_nan=False`) with `status`, `provider`, and UTC `retrieved_at_utc` on success, or `{"status": false, "provider": ..., "error_code": ..., "message": ...}` on failure:

1. **`crypto_list_tool(limit: int = 25, randomize: bool = False)`**
   - Bounds `limit` to `1..100`, skips malformed entries, deduplicates symbols, and samples distinct valid entries before truncation when `randomize=True`.
2. **`crypto_data_tool(symbol: str)`**
   - Normalizes one ticker (`strip().upper()`), preserves original provider field names, values (`0` kept distinct from `null`), currency, available metrics, and source time, and rejects mismatched coins.
3. **`crypto_news_tool(query: str, max_items: int = 5)`**
   - Queries English articles sorted by `publishedAt` (page 1), bounds `max_items` to `1..10`, extracts `title`, `source` (`source.name`), `url`, and `publishedAt`, deduplicates links, and reports shortages.

---

## LangGraph Workflow & Diagram

The explicit two-node ReAct graph (`START -> assistant -> tools_condition -> tools -> assistant`, ending when no tool calls remain) is exported locally to [`docs/graph.mmd`](docs/graph.mmd) without uploading to a remote renderer:

```bash
python -m scripts.render_graph
cat docs/graph.mmd
```

Optional local PNG rendering (only if Mermaid CLI `mmdc` is installed locally):

```bash
mmdc -i docs/graph.mmd -o docs/graph.png
```

---

## Sample Questions & Diagnostics

Run any of the four reference scenarios offline (default) or live (`--live`):

1. **`list`:** *"Show me five random cryptocurrencies and their symbols."*
2. **`data`:** *"Give me current data for BTC and explain the key metrics in bullets."*
3. **`news`:** *"Give me five recent articles on Ethereum, including titles and links."*
4. **`compare`:** *"Compare BTC and ETH with current data and three latest headlines each. Which looks stronger short-term? Keep it concise."*

```bash
# Offline fixture mode with sanitized trace
python -m scripts.demo --case compare --trace

# Live mode (uses API credits)
python -m scripts.demo --case compare --live --trace
```

---

## Interactive Terminal Chat, Thread Lifecycle, Limits & Shutdown

Start the interactive CLI:

```bash
python -m crypto_agent
```

- **Thread lifecycle:** Uses LangGraph `InMemorySaver` keyed by a unique `thread_id`. Only the new `HumanMessage` is submitted per turn. Memory lives in process RAM and **disappears on process exit**.
- **Starting fresh (`/new`):** Switches to a clean `thread_id`, isolating future turns from earlier conversation history (without guaranteeing deletion of old checkpoints from RAM).
- **Guardrails & limits:**
  - `recursion_limit = 12` per turn (returns a friendly message on exhaustion).
  - Maximum `8` tool calls per turn (counting parallel calls), stopping before excess calls execute and leaving zero unresolved `tool_call_id`s in saved state.
  - Network timeouts: `30s` for FreeCryptoAPI/NewsAPI, `45s` (`max_retries=1`) for `ChatOpenAI`.
  - **NewsAPI Developer delay:** Articles may be delayed up to **24 hours**; article `publishedAt` dates are kept separate from UTC retrieval time.
- **Costs:** Live probes (`scripts/check_apis.py`), `scripts/demo.py --live`, and `python -m crypto_agent` invoke paid OpenAI and metered FreeCryptoAPI/NewsAPI endpoints.
- **Shutdown:** Type `exit` or `quit` (case-insensitive), or press `Ctrl+C` or `Ctrl+D` to exit cleanly.
