# Voice Gateway Latency Analysis & Optimizations

Measured end-to-end latency breakdown across live WebRTC sessions (`my-agent` over local Python SDK `/ws/agent`), separating **our gateway/harness overhead** from **external speech model inference and network RTT**, along with the concrete optimizations applied and their measured impact.

---

## 1. Executive Summary (Before vs. After)

Test setup: local macOS client (India) -> local Voice Gateway (`127.0.0.1:7860`) -> remote WebSocket agent (`my-agent`) -> Deepgram US-East (`nova-3` STT + `aura-2-thalia-en` TTS) for Cascade, and Gemini Live (`models/gemini-3.8-live`) for S2S.

| Metric (Cascade, clean complete turns) | Run 1 (Baseline) | Run 2 (VAD + ICE + Lazy NVIDIA) | Run 3 (+ Silence Trimmer & Barge-In) | Total Improvement |
| --- | --- | --- | --- | --- |
| **Cold-Start Connect** (offer -> pipeline ready) | `10.23 s` | `1.27 s` | `1.27 s` | **`-8.96 s` (`8.0x` faster)** |
| **Client E2E (median, ear-to-ear RMS)** | `1,817 ms` | `1,516 ms` | **`1,250 ms`** | **`-567 ms` (`-31%`)** |
| **Client E2E (best turn)** | `1,750 ms` | `1,283 ms` | **`1,117 ms`** | **`-633 ms` (`-36%`)** |
| **Incomplete-Utterance Hold (client E2E)** | `4,017 ms` | `2,400 ms` | `2,467 ms` | **`-1,550 ms` (`-39%`)** |
| **Our Harness Compute (server)** | `~5–10 ms` | `5.8 ms` | **`5.8 ms`** | **`< 1%` of total E2E** |
| **Barge-In Silence (server / client)** | `—` | `4.3 ms` / `150–251 ms` | `4.3 ms` / `< 30 ms` after 150 ms onset | Instant local mute |

> **Production expectation (`us-east`):** Running from India adds ~220 ms round-trip RTT to Deepgram US-East. Deploying the gateway in `us-east` brings real ear-to-ear client E2E down to **`~850–950 ms`** (with `~550–650 ms` server E2E before adding an external LLM's TTFT).

---

## 2. How Latency Is Measured

We record two independent timing streams per session:

1. **Server-Side Pipeline Trace (`logs/turns.jsonl`, `TurnTracer`):**
   - `endpointing_ms`: VAD stop -> turn released by SmartTurn / `IncompleteUtteranceStopStrategy`.
   - `stt_final_ms`: portion of `endpointing_ms` spent waiting for Deepgram's final transcript after VAD stop.
   - `agent_first_ms`: gateway `transcript.final` -> first `speak` chunk received from the connected `/ws/agent` SDK client.
   - `tts_first_audio_ms`: first agent text chunk -> first PCM audio frame from TTS (`TTFB`).
   - `to_playback_ms`: TTS output frame -> WebRTC output transport handoff.
   - `total_e2e_ms`: full server-side turn duration from VAD stop to WebRTC audio output.
2. **Client-Side Ear-to-Ear (`logs/client_timings.jsonl`, `web/app.js`):**
   - `e2e_ms`: browser Web Audio API `AnalyserNode` RMS detector measuring exact wall-clock time from `micRms <= 0.025` (user stops speaking) to `remRms > 0.015` (first audible bot speech waveform).
   - Because this measures real acoustic energy rather than network packet arrival, it honestly captures VAD silence hangover, Deepgram TTS leading silence, Opus encoding/decoding, and the WebRTC jitter buffer.
   - `interruption_to_silence_ms`: user starts speaking while bot is talking -> remote audio drops silent.

---

## 3. Model Latency vs. Our Harness Latency

### A. Cascade Mode (`deepgram/nova-3` + `deepgram/aura-2-thalia-en`)

Medians across clean complete turns (`sess-cb1e816668f0498157a7706e17b77b44` & `sess-...a9d8e8b7`):

| Layer | Component | Measured Median | Share of Server E2E | Owner |
| --- | --- | --- | --- | --- |
| **Harness Compute** | SmartTurn v3 ONNX + turn-stop glue | `1.9 ms` | `0.3%` | Gateway |
| **Harness Compute** | WebSocket bridge + Python SDK (`my-agent`) | `2.5 ms` | `0.4%` | Gateway + SDK |
| **Harness Compute** | PCM frame -> WebRTC output (`to_playback_ms`) | `1.4 ms` | `0.3%` | Gateway |
| **Subtotal: Harness** | **Total gateway + SDK compute** | **`5.8 ms`** | **`1.0%`** | **Our Code** |
| **External Model** | Deepgram STT final wait (`stt_final_ms`) | `158.2 ms` | `28.3%` | Deepgram (US-East) |
| **External Model** | Deepgram TTS TTFB (`tts_first_audio_ms`) | `372.5 ms` | `66.6%` | Deepgram (US-East) |
| **External Model** | Deepgram TTS leading silence *(trimmed in Run 3)* | `~250 ms` -> `~0 ms` | *(stripped)* | Deepgram Aura-2 |
| **Subtotal: Models** | **External inference + India-US RTT** | **`530.7 ms`** *(post-trim)* | **`99.0%`** | **Provider** |
| **Turn-Taking & RTC** | Silero VAD silence window (`vad_stop_secs`) | `250.0 ms` | — | Configurable |
| **Turn-Taking & RTC** | WebRTC Opus + jitter buffer + RMS detector | `~150–250 ms` | — | WebRTC / Browser |

**Key takeaway:** Our gateway, SmartTurn ONNX inference, and WebSocket SDK add only **`5.8 ms`** total. Over **98% of server latency** is external provider inference and network RTT.

---

### B. Speech-to-Speech Mode (`models/gemini-3.8-live` + `ask_agent` tool)

Medians across 6 completed turns (`sess-13d49423353d5a8badf39c3228a85c55`):

| Layer | Component | Measured Median | Range | Owner |
| --- | --- | --- | --- | --- |
| **Harness Compute** | WS bridge + Python SDK (`agent_first_ms`) | **`3.2 ms`** | `2.3–4.2 ms` | Our Code (`0.2%`) |
| **External Model** | Gemini Live audio -> reasoning -> `ask_agent` call | `686.6 ms` | `0–903.9 ms` | Gemini Live |
| **External Model** | Tool result -> first audio byte (`tts_first_audio_ms`) | `622.6 ms` | `584.9–718.8 ms` | Gemini Live |
| **Server E2E** | Total server turn latency | **`1,349.2 ms`** | `628.5–1,526.8 ms` | 97%+ Gemini Live |
| **Client E2E** | Ear-to-ear browser RMS latency | **`2,050.1 ms`** | `1,933.4–2,116.6 ms` | + Gemini EOS & RTC |
| **Barge-In** | Server interruption-to-silence | **`2.25 ms`** | — | Gateway |

#### Why S2S (`2,050 ms`) Was Slower Than Cascade (`1,250 ms`)
1. **Two model round-trips per turn:** Because the gateway keeps agents text-based and decoupled, Gemini Live must first process audio and emit an `ask_agent` tool call (`~687 ms`), then receive the text reply (`3.2 ms`) and synthesize audio (`~623 ms`).
2. **Reasoning tokens enabled by default:** Logs showed `GeminiLiveLLMService` spending `122` reasoning tokens per turn before invoking `ask_agent` or speaking.
3. **Tradeoff:** Cascade (Deepgram) is **`~800 ms` faster** and produces deterministic verbatim speech of the agent's text. S2S (Gemini Live) excels at native multilingual/code-switched speech (e.g., Hindi/Hinglish `"मेरा नाम"`, `"latency end to end ka"`) and expressive prosody.

---

## 4. Optimizations Implemented

### 1. VAD & Semantic Turn-Taking Tuning (`-650 to -750 ms` per turn, `-1,550 ms` on holds)
- **Files:** `config/gateway.toml`, `src/voice_gateway/config.py`
- **Problem:** `vad_stop_secs = 1.0` added a flat 1-second silence wait before SmartTurn even evaluated the turn, and `incomplete_hold_secs = 2.2` held trailing phrases for over 2 seconds.
- **Fix:** Lowered `vad_stop_secs` from `1.0` to `0.25`, `smart_turn_stop_secs` from `2.0` to `1.2`, and `incomplete_hold_secs` from `2.2` to `1.0`. Silero VAD triggers fast at 250 ms while `LocalSmartTurnAnalyzerV3` + `IncompleteUtteranceStopStrategy` still protect mid-sentence pauses.

### 2. Lazy NVIDIA Riva TTS Fallback Initialization (`-5.0 s` cold-start)
- **File:** `src/voice_gateway/providers/nvidia.py` (`ResilientNvidiaTTSService`)
- **Problem:** Pipecat's `ServiceSwitcher` runs `StartFrame` across all fallback branches in parallel and waits for the slowest one. NVIDIA Riva's `GetRivaSynthesisConfig` gRPC call hit `DEADLINE_EXCEEDED` at `5.0 s` on every session startup even when Deepgram was the active primary TTS.
- **Fix:** Overrode `setup()` to initialize the gRPC client without blocking on `GetRivaSynthesisConfig`, deferring config fetch lazily to the first `run_tts()` call (preserving immediate failover if NVIDIA is actually invoked). Startup dropped from `5,000 ms` to `1 ms`.

### 3. Loopback ICE Fast-Path & Trickle ICE Pre-Offer Cap (`-5.0 s` server + up to `-2.2 s` client cold-start)
- **Files:** `src/voice_gateway/app.py`, `web/app.js`
- **Problem:**
  - Server-side `aiortc` (`SmallWebRTCRequestHandler`) waited `5.005 s` on every local `/api/offer` for an external STUN/TURN candidate timeout.
  - Browser `web/app.js` waited up to `2,500 ms` for `iceGatheringState === "complete"` before sending `POST /api/offer`, despite trickle ICE (`PATCH /api/offer`) already being implemented.
- **Fix:**
  - Pass `ice_servers=None` to `SmallWebRTCRequestHandler` when `config.server.host` is loopback (`127.0.0.1`, `localhost`, `::1`), keeping full TURN/STUN active in production (`0.0.0.0` / Railway). Server ICE gather dropped from `5,005 ms` to `2 ms`.
  - Reduced browser pre-offer gather timeout from `2500 ms` to `250 ms` (late candidates trickle via `PATCH /api/offer`).

### 4. Outbound TTS Leading-Silence Trimmer (`-250 to -300 ms` client E2E every turn)
- **Files:** `src/voice_gateway/pipeline/silence_trim.py`, `src/voice_gateway/pipeline/builder.py`, `tests/test_silence_trim.py`
- **Problem:** Deepgram `aura-2-thalia-en` prepended `238–327 ms` of near-zero PCM silence at the start of every utterance (vocoder warm-up / training lead-in), inflating ear-to-ear TTFA from `370 ms` to `606–693 ms`.
- **Fix:** Added `LeadingSilenceTrimmerProcessor` right after `tts` and before `transport.output()`. At the start of each `TTSStartedFrame` utterance, it drops leading 5 ms PCM windows below `-50 dBFS` (peak `< 110`, capped at `350 ms`) and applies a `5 ms` linear fade-in to prevent clicks/pops, then passes all remaining frames zero-copy. Cut median client E2E from `1,516 ms` to `1,250 ms` (`1,117 ms` best).

### 5. Client-Side Local Barge-In Mute (`150–250 ms` -> instant mute after `150 ms` speech onset)
- **File:** `web/app.js`
- **Problem:** Although server-side interruption stops audio in `2–4 ms`, the browser continued playing `150–250 ms` of buffered WebRTC audio during transit.
- **Fix:** Mutes remote `<audio>` locally once sustained mic energy (`micRms > 0.035`) holds for `150 ms` while the bot is speaking, then auto-unmutes when remote audio stops (or after a `1.2 s` safety fallback if the server's backchannel filter kept the bot speaking).

---

## 5. Next Latency Wins (Production Roadmap)

1. **Co-locate Gateway in `us-east` (`-200 to -250 ms`):** Deploying near Deepgram's US-East endpoints eliminates India-to-US WebSocket RTT, bringing TTS TTFB from `~370 ms` to `~120–150 ms` and real client E2E into the **`~850–950 ms`** range.
2. **Stream First Clause from LLM Agents:** Yield the first clause (`6–10` words) from `AgentHandler.on_turn` as soon as LLM tokens arrive rather than waiting for full response generation.
3. **Disable S2S Thinking Budget (`-300 to -500 ms` on S2S):** Test setting `thinking_budget=0` on `gemini-3.8-live` to eliminate the ~122 reasoning tokens spent before tool calling.
4. **Pre-Warmed Filler Audio Cache:** Pre-synthesize `slow_filler_text` once at startup into raw PCM (zero leading silence) so slow agents (`> 2.0 s`) play instant acknowledgement on frame 1 without a TTS round-trip.
