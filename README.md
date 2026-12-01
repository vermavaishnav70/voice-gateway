# Voice Gateway

Model- and agent-agnostic voice gateway built on **Pipecat `1.17.0`**, **Gemini Live STT (`gemini-3.5-transcribe-live`)**, and **Gemini TTS (`gemini-3.8-flash-lite-tts`)** with optional **NVIDIA Riva** fallbacks, WebRTC browser transport, a versioned v1 JSON event contract, a Python WebSocket SDK, Redis session persistence, and per-stage latency tracing.

---

## Quick start

### 1. Environment & secrets (never commit `.env`)

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY (and optionally NVIDIA_API_KEY, GATEWAY_REDIS_URL)
```

### 2. Install pinned dependencies

```bash
uv sync --frozen --all-groups
```

### 3. Run the gateway (in-process + WebSocket hybrid mode)

```bash
uv run python scripts/run_gateway.py
```

Open:
- **Voice client (React):** `http://127.0.0.1:7860/`
- **Bare audio loopback test (Gate 1):** `http://127.0.0.1:7860/loopback`

### 4. Plug in remote agents over the Python SDK (Gate 4)

Run the gateway in WebSocket-only mode (`--no-default-agents`) or hybrid mode, then dial in any agent:

```bash
# Built-in FAQ bot over WebSocket SDK
uv run python scripts/run_agent.py faq --key dev-faq-key

# Built-in mock interview agent over WebSocket SDK
uv run python scripts/run_agent.py interview --key dev-interview-key

# Real Multi-Agent-Interview-Panel backend (running at http://127.0.0.1:8000)
uv run python scripts/run_agent.py interview-panel \
  --key dev-interview-key \
  --panel-url http://127.0.0.1:8000

# Local text-only test mode (no audio, no gateway needed)
uv run python scripts/run_agent.py faq --local
```

---

## Configuration (`config/gateway.toml`)

- **STT:** `[stt]` selects `provider = "gemini" | "nvidia" | "fake"`, `model = "gemini-3.5-transcribe-live"`, `languages`, `vocabulary`, `rotate_after_s = 540.0` (proactive rotation in silence before Gemini's 10-minute Live cap), and `fallbacks = [...]`.
- **TTS:** `[tts]` selects `provider = "gemini" | "nvidia" | "fake"`, `model = "gemini-3.8-flash-lite-tts"`, `voice = "Kore"`, `style`, and `fallbacks = [...]` (e.g. `gemini-3.8-flash-tts` or NVIDIA `magpie-tts-multilingual`).
- **Turn-taking & interruption:** `[turn_taking]` supports:
  - `interruption_strategy = "backchannel_filter"` (default): suppresses `"mm-hmm"`, `"uh-huh"`, `"yeah"`, `"okay"` and coughs while the bot speaks.
  - `interruption_strategy = "vad"`: raw VAD + transcription start for minimum interruption latency (`<300 ms`).
- **Logs:** `logs/turns.jsonl` records per-stage latencies and transcripts (`log_transcripts = true`). **Raw audio is never stored.**

---

## Testing, benchmarks & evals

```bash
# Lint & format check
.venv/bin/ruff check .

# Full automated test suite (Gates 1–5, fake providers, zero API cost)
.venv/bin/pytest -q

# Live Gemini TTS -> STT roundtrip smoke test (requires GOOGLE_API_KEY)
GOOGLE_API_KEY=... .venv/bin/pytest -q -m real

# Concurrency benchmark (1 vs 10 sessions with fake providers)
.venv/bin/python scripts/load_test.py

# Summarize server + client latency logs (p50/p95/p99 + n)
.venv/bin/python scripts/latency_report.py

# FAQ accuracy eval (target >90% including abstentions)
.venv/bin/python evals/faq/run_faq_eval.py

# Transcription WER eval on your local consented clips (evals/data/manifest.jsonl)
.venv/bin/python evals/transcription/run_wer.py
```
