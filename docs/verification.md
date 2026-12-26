# Verification Record

This document separates **automated offline checks** executed during development from **manual live checks** that require your local `.env` credentials and external API quota. Offline fixture runs never count as live evaluation passes.

---

## 1. Automated Offline Checks (Executed by Agent)

| Scenario | Expected Result | Actual Result | Mode | Date | Status |
| --- | --- | --- | --- | --- | --- |
| Phase 01: Config validation, overrides, redaction, `--check` (`tests/test_config.py`) | 16 offline unit tests pass without reading `.env` | 16 passed | Offline (`pytest`) | 2026-12-27 | Pass |
| Phase 02: Provider adapters & `scripts/check_apis.py` mocks (`tests/test_providers.py`) | 17 offline unit tests pass (HTTP errors, `status=false`, bad JSON, timeout, empty, plan restrictions) | 17 passed | Offline (`pytest`) | 2026-12-27 | Pass |
| Phase 03: Three validated LangChain tools (`tests/test_tools.py`) | 9 offline `.invoke` tests pass (strict JSON, bounds, randomize, `0` vs `null`, mismatch, dedupe, shortages) | 9 passed | Offline (`pytest`) | 2026-12-27 | Pass |
| Phase 04: Analyst prompt, single binding, registry equality (`tests/test_analyst.py`) | 5 offline unit tests pass (registry identity, schemas, prompt placement, model override) | 5 passed | Offline (`pytest`) | 2026-12-27 | Pass |
| Phase 05: Bounded ReAct graph & Mermaid export (`tests/test_graph.py`, `scripts/render_graph.py`) | 6 offline graph tests pass; `docs/graph.mmd` exported locally with two working nodes | 6 passed; `docs/graph.mmd` generated | Offline (`pytest` + CLI) | 2026-12-27 | Pass |
| Phase 06: 4 demo scenarios + 9 failure/adversarial cases (`tests/test_scenarios.py`, `scripts/demo.py --case compare --trace`) | 11 offline scenario tests pass; offline demo trace hides reasoning & secrets | 11 passed; offline trace verified | Offline (`pytest` + CLI) | 2026-12-27 | Pass |
| Phase 07: Thread memory, isolation & failed-turn hygiene (`tests/test_memory.py`) | 5 offline memory tests pass (Thread A/B isolation, budget reset, zero unresolved tool calls) | 5 passed | Offline (`pytest`) | 2026-12-27 | Pass |
| Phase 08: Interactive CLI exits, `/new`, empty/stale reply & error recovery (`tests/test_cli.py`) | 7 offline CLI tests pass | 7 passed | Offline (`pytest`) | 2026-12-27 | Pass |
| Phase 09: Global offline network & `.env` guard (`tests/conftest.py`) | Outbound sockets blocked and `.env` disabled during `pytest` | Verified in `tests/test_config.py` & full suite | Offline (`pytest`) | 2026-12-27 | Pass |
| Dependency & style gates (`pip check`, `ruff check`, `ruff format --check`, `git check-ignore .env`, `git diff --check`) | Zero broken deps, zero lint/format errors, `.env` ignored and untracked | All checks passed cleanly | Offline | 2026-12-27 | Pass |

---

## 2. Manual Local & Live Checks (Pending User Execution)

Run these manually from the project root in your activated `.venv` and update the Actual Result / Status columns after execution.

| Scenario | Expected Result | Actual Result | Mode | Date | Status |
| --- | --- | --- | --- | --- | --- |
| Local `.env` presence check (`python -m crypto_agent.config --check`) | Prints `present` for all 3 credentials + configured `OPENAI_MODEL`; exit code `0` | _Pending user run_ | Local (`.env`) | — | Blocked (Manual) |
| Live probe: FreeCryptoAPI list (`python -m scripts.check_apis list`) | `"status": "ok"`, `count > 0`, sanitized schema keys & 1 redacted sample | _Pending user run_ | Live API | — | Blocked (Manual) |
| Live probe: FreeCryptoAPI data (`python -m scripts.check_apis data BTC`) | `"status": "ok"`, `"symbol": "BTC"`, observed fields & 1 redacted sample | _Pending user run_ | Live API | — | Blocked (Manual) |
| Live probe: NewsAPI (`python -m scripts.check_apis news bitcoin`) | `"status": "ok"`, `count > 0`, sanitized article keys & 1 redacted sample | _Pending user run_ | Live API | — | Blocked (Manual) |
| Live probe: OpenAI model (`python -m scripts.check_apis model`) | `"status": "ok"`, `use_responses_api: true`, `tool_call_count: 1`, `stub_executed: false` | _Pending user run_ | Live API | — | Blocked (Manual) |
| Demo 01 — Discovery (`python -m scripts.demo --case list --live --trace`) | 5 distinct valid coins & symbols grounded in `crypto_list_tool` output | _Pending user run_ | Live API | — | Blocked (Manual) |
| Demo 02 — Market metrics (`python -m scripts.demo --case data --live --trace`) | BTC metrics match provider fields, units, dates, and missing values | _Pending user run_ | Live API | — | Blocked (Manual) |
| Demo 03 — News coverage (`python -m scripts.demo --case news --live --trace`) | Up to 5 ETH articles with source, URL, `publishedAt`, shortage & delay disclosure | _Pending user run_ | Live API | — | Blocked (Manual) |
| Demo 04 — Combined analysis (`python -m scripts.demo --case compare --live --trace`) | BTC + ETH metrics & up to 3 headlines each; distinguishes observation from prediction | _Pending user run_ | Live API | — | Blocked (Manual) |
| Interactive CLI memory & exits (`python -m crypto_agent`) | BTC -> `"What about ETH?"` reuses context; `/new` resets; `quit`/`exit`/`Ctrl+C`/`Ctrl+D` exit cleanly | _Pending user run_ | Live CLI | — | Blocked (Manual) |

---

## 3. Exact Rerun Commands for Gaps

### Offline Verification Gate
```bash
python -m pip check
python -m ruff check crypto_agent scripts tests
python -m ruff format --check crypto_agent scripts tests
python -m pytest -q
git status --short
git diff --check
git check-ignore .env
git ls-files .env
```

### Live Provider Probes
```bash
python -m crypto_agent.config --check
python -m scripts.check_apis list
python -m scripts.check_apis data BTC
python -m scripts.check_apis news bitcoin
python -m scripts.check_apis model
```

### Live Demo Scenarios (Page 13 Acceptance)
```bash
python -m scripts.demo --case list --live --trace
python -m scripts.demo --case data --live --trace
python -m scripts.demo --case news --live --trace
python -m scripts.demo --case compare --live --trace
```

### Interactive CLI Session
```bash
python -m crypto_agent
```

### Troubleshooting Live Failures
- **HTTP 401 / 403:** Verify the corresponding key in `.env` and endpoint/plan entitlement locally.
- **HTTP 429:** Stop repeated requests and respect the provider's retry window.
- **Missing or changed provider fields:** Inspect sanitized keys from `scripts/check_apis.py` and update both the offline fixture and parser together.
- **Model errors (404 / unsupported Responses API):** Verify account access to `OPENAI_MODEL` (default `gpt-6-luna`) or set an accessible model in `OPENAI_MODEL` in `.env`.
