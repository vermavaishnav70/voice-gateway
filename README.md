# Voice Gateway

Model- and agent-agnostic voice gateway built on **Pipecat `1.17.0`**, **Gemini Live STT (`gemini-3.5-transcribe-live`)**, **NVIDIA Riva Magpie TTS (`magpie-tts-multilingual`)** / **Gemini TTS (`gemini-3.8-flash-lite-tts`)**, and **Gemini Live Speech-to-Speech (`models/gemini-3.8-live`)**, with WebRTC browser transport + TURN relay, a versioned v1 JSON event contract, a Python WebSocket SDK, Redis session persistence, Layer 1 guardrails, and per-stage latency tracing.

**Live Railway demo:** `https://voice-gateway-production-b51b9ac1.up.railway.app`

---

## Quick start

### 1. Environment & secrets (never commit `.env`)

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY (and optionally NVIDIA_API_KEY, GATEWAY_REDIS_URL, GATEWAY_TURN_*)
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
- **Voice client (React):** `http://127.0.0.1:7860/` (select both **Agent** and **Voice mode**: `Cascade` or `Speech-to-speech`)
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

## Switchable Voice Modes (Gate 7)

Every agent (`echo`, `faq`, `interview`, or any external WebSocket agent) works unchanged in **both** voice modes. Clients choose per session via `POST /api/sessions`:

```json
{ "agent_id": "interview", "client_id": "browser-1", "voice_mode": "s2s" }
```

| Aspect | Cascade (`"cascade"`, default) | Speech-to-Speech (`"s2s"`) |
| --- | --- | --- |
| **Pipeline** | `WebRTC -> STT -> BackchannelFilter -> SmartTurn + IncompleteGuard -> AgentBridgeProcessor -> TTS -> WebRTC` | `WebRTC -> SileroVAD -> GeminiLiveLLMService (ask_agent tool) -> S2SSessionProcessor -> WebRTC` |
| **Providers** | Primary STT `gemini-3.5-transcribe-live` (`nvidia` fallback), Primary TTS `nvidia/magpie-tts-multilingual` (`gemini` fallback) | `models/gemini-3.8-live` (configured under `[s2s]` in `config/gateway.toml`) |
| **Agent contract** | v1 JSON (`transcript.final`, `speak`, `user.interrupted`, `playback.finished`, `session.ended`) | Identical v1 JSON via `AgentTurnRelay` — **zero agent code changes** |
| **Layer 1 guardrails** | Input hygiene, profanity, exit phrases, output sanitization, char cap, loop breaker | Identical `SessionPolicyGuard` enforcement |
| **Trade-offs** | Separable per-stage metrics, deterministic verbatim TTS, fine-grained SmartTurn / incomplete-utterance control | Single native-audio model with expressive prosody; spoken wording is model-rendered rather than byte-for-byte verbatim, and tool round-trip adds model overhead |

`GET /api/health` exposes `voice_modes` (`default`, `available`, `s2s_model`) and `turn_configured`. `GET /api/metrics` reports `latency` overall and `latency_by_mode` split by `"cascade"` vs `"s2s"`.

---

## Deployment with TURN (Gate 6)

Containerized with `Dockerfile` and `railway.toml`. Because cloud hosts such as Railway drop inbound peer-to-peer UDP, configure STUN + TURN via environment variables:

```bash
GATEWAY_STUN_URL=stun:stun.l.google.com:19302
GATEWAY_TURN_URLS=turn:standard.relay.metered.ca:80?transport=tcp,turns:standard.relay.metered.ca:443?transport=tcp
GATEWAY_TURN_USERNAME=<turn-username>
GATEWAY_TURN_CREDENTIAL=<turn-credential>
```

- `GET /api/ice-servers` serves the configured ICE server list to browser clients.
- `web/app.js` and `web/loopback.html` trickle late ICE candidates via `PATCH /api/offer` and display live `iceConnectionState`.

---

## Published Benchmarks & Test Methodology (Gates 6 & 7)

All numbers below are **measured** on this codebase (`Pipecat 1.17.0`, Python `3.12.12`). Raw audio is never stored; transcripts and timing records are written to `logs/turns.jsonl`.

### 1. Concurrency Load Test: 1 vs 10 Concurrent Sessions (`scripts/load_test.py`)

**Method:** Reproducible local concurrency benchmark (`uv run python scripts/load_test.py --mode both --turns 5`) on macOS `arm64` / Python `3.12.12` using `FAQAgent` over `InProcessBridge` with deterministic fake providers (`20 ms` simulated provider latency) so results measure pure gateway scheduling, framing, guardrail, and tracing overhead without API rate limits or provider cost.

| Mode | Concurrency | Completed Turns | Errors | Wall Time | CPU Time (%) | Max RSS | Agent First p50 / p95 | Total E2E p50 / p95 / p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cascade` | 1 session × 5 turns | 5 | 0 | 0.254 s | 0.029 s (11.4%) | 159.6 MB | 1.22 / 1.56 ms | 23.76 / 25.55 / 25.85 ms |
| `cascade` | 10 sessions × 5 turns | 50 | 0 | 0.263 s | 0.154 s (58.4%) | 162.6 MB | 1.49 / 6.10 ms | 23.91 / 28.73 / 29.76 ms |
| `s2s` | 1 session × 5 turns | 5 | 0 | 0.197 s | 0.009 s (4.8%) | 162.7 MB | 0.19 / 0.21 ms | 21.69 / 21.69 / 21.69 ms |
| `s2s` | 10 sessions × 5 turns | 50 | 0 | 0.203 s | 0.081 s (40.0%) | 164.6 MB | 0.91 / 3.02 ms | 22.46 / 26.32 / 26.81 ms |

- **Load cost (1 → 10 concurrent sessions):** `+0.15 ms` p50 / `+3.18 ms` p95 in `cascade` (`+3.0 MB` RSS); `+0.77 ms` p50 / `+4.63 ms` p95 in `s2s` (`+1.9 MB` RSS); **0 errors** in both modes.

### 2. Live Production Deployment with TURN (Railway, Cascade Mode)

**Method:** Live browser microphone sessions over WebRTC + Metered.ca TURN (`standard.relay.metered.ca`) to `https://voice-gateway-production-b51b9ac1.up.railway.app` using real `gemini-3.5-transcribe-live` STT and `nvidia/magpie-tts-multilingual` TTS (`n = 13` turns, `5` barge-in interruptions, `0` provider failovers, aggregated via `GET /api/metrics`).

| Stage | n | p50 | p95 | p99 | Target |
| --- | ---: | ---: | ---: | ---: | --- |
| Endpointing (`VAD stop -> turn end`) | 13 | 379.8 ms | 3,509.3 ms | — | < 700 ms (p50 met; `smart_turn_stop_secs` tuned `3.5s -> 2.0s` locally) |
| Final transcript (Gemini Live STT) | 13 | 310.5 ms | 351.5 ms | — | ~300 ms |
| Agent first chunk (in-process) | 13 | 5.9 ms | — | — | < 1,000 ms |
| TTS first audio (NVIDIA Magpie) | 13 | 153.3 ms | 4,004.2 ms | 7,971.5 ms | < 300 ms (p50 met; tail from remote TTS cold start) |
| Total E2E (server) | 13 | 627.5 ms | 3,714.1 ms | 3,726.4 ms | < 2,500 ms (p50 well under target) |
| Interruption → silence | 5 | 29.6 ms | — | — | < 300 ms |

### 3. Gate 7 Side-by-Side Comparison: Cascade vs S2S on the Same Conversations (`scripts/compare_modes.py`)

**Method:** Runs the exact same 7-turn scripted suite (`4` FAQ turns + `3` Interview turns) through both `cascade` and `s2s` pipelines against the unmodified `FAQAgent` and `InterviewPanelAgent` (`20 ms` simulated provider latency).

| Agent | Turns | Exact Reply Matches (Cascade vs S2S) | Transcript Entries (Cascade / S2S) |
| --- | ---: | ---: | ---: |
| `faq` | 4 | 4 / 4 (100%) | 8 / 8 |
| `interview` | 3 | 3 / 3 (100%) | 6 / 6 |

| Mode | n | Agent First p50 / p95 | Audio First p50 / p95 | Total E2E p50 / p95 / p99 |
| --- | ---: | ---: | ---: | ---: |
| `cascade` | 7 | 1.10 / 2.09 ms | 21.94 / 23.26 ms | 23.38 / 26.03 / 26.74 ms |
| `s2s` | 7 | 0.56 / 0.73 ms | 1.32 / 1.57 ms | 23.37 / 23.68 / 23.75 ms |

Live Gemini Live (`models/gemini-3.8-live`) WebSocket audio handshake was additionally verified against `GOOGLE_API_KEY` (`Modality.AUDIO` connect OK).

---

## Testing, benchmarks & evals

```bash
# Lint & format check
.venv/bin/ruff check . && .venv/bin/ruff format --check .

# Full automated test suite (Gates 1–7, fake providers, zero API cost)
.venv/bin/pytest -q

# Live Gemini TTS -> STT roundtrip smoke test (requires GOOGLE_API_KEY)
GOOGLE_API_KEY=... .venv/bin/pytest -q -m real

# Gate 6 concurrency benchmark (1 vs 10 sessions, cascade & s2s)
.venv/bin/python scripts/load_test.py --mode both --turns 5

# Gate 7 side-by-side Cascade vs S2S comparison on identical conversations
.venv/bin/python scripts/compare_modes.py

# Summarize server + client latency logs (p50/p95/p99 + n)
.venv/bin/python scripts/latency_report.py

# FAQ accuracy eval (target >90% including abstentions)
.venv/bin/python evals/faq/run_faq_eval.py

# Transcription WER eval on your local consented clips (evals/data/manifest.jsonl)
.venv/bin/python evals/transcription/run_wer.py
```
