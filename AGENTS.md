# AGENTS.md

Guidance for coding agents working in `voice-gateway`.

## Architecture

Python 3.12 + Pipecat 1.17 + FastAPI voice gateway supporting two switchable voice modes (`cascade` and `s2s`) over a single versioned v1 JSON event contract:

- `src/voice_gateway/app.py` — FastAPI HTTP/WebRTC/WebSocket entrypoint, auth/key endpoints, middleware, and lifecycle.
- `src/voice_gateway/config.py` — Typed Pydantic config (`config/gateway.toml`) and `Secrets` (env/`.env`).
- `src/voice_gateway/bridge/` — `AgentBridge` protocol (`base.py`), `InProcessBridge`, `WebSocketBridge`, `HybridBridge`, `AgentHandler`, and `AgentKeyManager`.
- `src/voice_gateway/contract/` — Versioned v1 session events (`events.py`) and WS control messages (`control.py`).
- `src/voice_gateway/pipeline/` — Cascade pipeline (`builder.py`, `agent_processor.py`), Speech-to-Speech pipeline (`s2s.py`), shared Layer 1 guardrails (`guardrails.py`), turn-taking (`backchannel.py`, `turn_stop.py`), and silence trimming (`silence_trim.py`).
- `src/voice_gateway/providers/` — Deepgram, Gemini, NVIDIA Riva, and fake STT/TTS/S2S adapters with failover (`failover.py`, `factory.py`).
- `src/voice_gateway/session/` — `SessionManager`, `SessionAccessManager`, in-memory and Redis `SessionStore`.
- `src/voice_gateway/auth/` — `AuthStore` protocol (`MemoryAuthStore`, `PostgresAuthStore`), console sessions, rate limiting, and optional Supabase Auth client.
- `src/voice_gateway/sdk/` — Python `AgentClient` WebSocket SDK and `LocalTextHarness`.
- `src/voice_gateway/agents/echo.py` — The **only** built-in in-process agent (`echo`).

## Commands

```bash
# Install pinned dependencies (including dev tools)
uv sync --frozen --all-groups

# Static checks (all enforced in CI)
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pyright

# Full test suite (uses fake providers, zero API cost; skips `-m real`)
uv run pytest -q
```

## Conventions & Invariants

- **Built-in agents:** Only `echo` is registered in-process. Do not add references to removed `faq` or `interview` built-in agents in docs, scripts, or tests; define small test-only `AgentHandler` subclasses when tests need a second agent.
- **Protocols over runtime reflection:** Keep `AgentBridge` (`bridge/base.py`) and `AuthStore` (`auth/store.py`) protocols in sync with all implementations (`InProcessBridge`, `WebSocketBridge`, `HybridBridge`, `MemoryAuthStore`, `PostgresAuthStore`). Do not use `inspect.signature` or `getattr` workarounds to bypass protocols.
- **Shared guardrails:** Keep Layer 1 policy enforcement (`SessionPolicyGuard`, `evaluate_user_input_guard`, `start_duration_watchdog`) in `pipeline/guardrails.py` so cascade and S2S paths stay aligned.
- **Exception handling:** Catch `Exception`, never `BaseException` (do not swallow `KeyboardInterrupt` or `asyncio.CancelledError`).
- **Deterministic tests:** When instantiating `Secrets()` in tests to verify default/missing secret behavior, pass `_env_file=None` so a developer's local `.env` does not mask failures.
- **No raw audio persistence:** Never write raw audio to disk, logs, or Redis.
- **Git & CI:** Open pull requests against `main` rather than pushing directly; the `Checks` CI job (`ruff check`, `ruff format --check`, `pyright`, `pytest`) must pass before merging.
