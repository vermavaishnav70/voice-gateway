# Connecting Your Agent to Voice Gateway

Voice Gateway is model- and agent-agnostic: **the gateway handles WebRTC audio, VAD, turn-taking, STT, TTS, and session persistence, while your agent only sends and receives text**.

There are three ways to connect an agent:

1. **Python SDK over WebSocket (Recommended)** — implement `AgentHandler` and connect with `AgentClient` over `ws://` or `wss://`.
2. **Raw WebSocket Protocol (v1 JSON)** — connect from any language (TypeScript/Node.js, Go, Rust, etc.) directly to `/ws/agent`.
3. **In-process Python registration** — register an `AgentHandler` directly inside the gateway process (useful for local development or single-process deployments).

---

## How It Works

```text
Browser (WebRTC audio)
   │
   ▼
Voice Gateway (STT ──► AgentBridge ──► TTS)
                           ▲
                           │  ws:// or wss:// /ws/agent
                           │  Authorization: Bearer <agent_key>
                           │  (v1 JSON events, multiplexed across sessions)
                           │
                     Your Agent Process
```

- **Agents dial in** to the gateway over WebSocket — your agent does not need a public inbound HTTP endpoint.
- Each API key is strictly bound to one `agent_id`.
- A single WebSocket connection multiplexes all concurrent sessions for that `agent_id`.
- In the default `hybrid` bridge mode (`config/gateway.toml`), a connected WebSocket agent takes priority over any in-process agent with the same `agent_id`.

---

## Step 1: Provision an Agent API Key

Every remote agent needs a bearer key bound to its `agent_id`. You can configure one statically for development or issue one at runtime via the Admin API.

### Option A: Static keys in `.env` (local / dev)

Add your `agent_id:secret_key` pair to `GATEWAY_AGENT_KEYS` (comma-separated):

```dotenv
GATEWAY_AGENT_KEYS=my-agent:dev-my-agent-key,interview:dev-interview-key,faq:dev-faq-key
```

Restart the gateway after editing `.env`:

```bash
uv run python scripts/run_gateway.py
# Or disable built-in in-process echo/interview/faq agents:
uv run python scripts/run_gateway.py --no-default-agents
```

### Option B: Issue a key at runtime (Admin API)

Use your `GATEWAY_ADMIN_API_KEY` (default in `.env.example`: `dev-admin-key-change-me`):

```bash
curl -X POST http://127.0.0.1:7860/api/admin/keys \
  -H "Content-Type: application/json" \
  -H "X-Admin-Key: dev-admin-key-change-me" \
  -d '{"agent_id": "my-agent"}'
```

Response (`201 Created`):

```json
{
  "agent_id": "my-agent",
  "key_id": "a1b2c3d4e5f6",
  "api_key": "vgk_my-agent_...",
  "created_at": "2026-12-01T04:00:00+00:00"
}
```

> **Note:** The gateway only stores the SHA-256 hash of `api_key`, so save it immediately. You can also manage keys via:
> - `GET /api/admin/keys` — list registered key metadata
> - `POST /api/admin/keys/{agent_id}/rotate` — atomically replace an agent's key
> - `DELETE /api/admin/keys/{agent_id}` — revoke an agent's key

---

## Step 2: Connect with the Python SDK

The Python SDK lives in `voice_gateway.sdk` (`src/voice_gateway/sdk/`). Implement `AgentHandler` once and run it over WebSocket with `AgentClient` (or locally with `LocalTextHarness`).

### Minimal Example

```python
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import ClassVar

from voice_gateway.contract.events import (
    PlaybackFinished,
    SessionEnded,
    SessionStarted,
    TranscriptFinal,
    UserInterrupted,
)
from voice_gateway.sdk import AgentClient, AgentHandler, TurnContext


class MyVoiceAgent(AgentHandler):
    # Must match the agent_id bound to your API key
    agent_id: ClassVar[str] = "my-agent"

    def __init__(self) -> None:
        self._history: dict[str, list[dict[str, str]]] = {}
        self._pending_reply: dict[str, str] = {}

    async def on_session_started(self, event: SessionStarted) -> None:
        # Restore state if this session resumed after a reconnect or reload
        if event.resumed and event.checkpoint:
            self._history[event.session_id] = list(event.checkpoint.get("history", []))
        else:
            # Optional per-session parameters passed to POST /api/sessions
            _cfg = event.agent_config
            self._history[event.session_id] = []

    async def on_turn(
        self, ctx: TurnContext, event: TranscriptFinal
    ) -> AsyncIterator[str]:
        history = self._history.setdefault(ctx.session_id, [])
        history.append({"role": "user", "text": event.text})

        # Stream reply sentence-by-sentence for lowest time-to-first-audio.
        # Replace this with your LLM / LangGraph / workflow streaming call.
        sentences = [
            f"You asked: {event.text}.",
            "Here is the second sentence streamed right after.",
        ]

        spoken: list[str] = []
        for sentence in sentences:
            if ctx.cancelled.is_set():
                return
            spoken.append(sentence)
            self._pending_reply[ctx.session_id] = " ".join(spoken)
            yield sentence

        # Persist resumable state (sent on the final `speak` event)
        ctx.set_checkpoint({"history": history[-20:]})

    async def on_user_interrupted(self, event: UserInterrupted) -> None:
        # Keep history accurate to what the user actually heard before barging in
        history = self._history.setdefault(event.session_id, [])
        if event.heard_text.strip():
            history.append({"role": "assistant", "text": event.heard_text.strip()})
        self._pending_reply.pop(event.session_id, None)

    async def on_playback_finished(self, event: PlaybackFinished) -> None:
        reply = self._pending_reply.pop(event.session_id, "")
        if reply:
            self._history.setdefault(event.session_id, []).append(
                {"role": "assistant", "text": reply}
            )

    async def on_session_ended(self, event: SessionEnded) -> None:
        self._history.pop(event.session_id, None)
        self._pending_reply.pop(event.session_id, None)


async def main() -> None:
    client = AgentClient(
        gateway_url="ws://127.0.0.1:7860/ws/agent",  # use wss:// in production
        api_key="dev-my-agent-key",
        handler=MyVoiceAgent(),
    )
    try:
        await client.run_forever()
    except KeyboardInterrupt:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
```

Run it:

```bash
uv run python my_agent.py
```

### `AgentHandler` & `TurnContext` Reference

| Method / Property | Required | Purpose |
| --- | --- | --- |
| `agent_id: ClassVar[str]` | Yes | Unique agent identifier; must match the bearer key's bound `agent_id`. |
| `on_turn(ctx, event) -> AsyncIterator[str]` | Yes | Async generator yielding reply chunks for `event.text`. Yield complete sentences when possible. |
| `on_session_started(event)` | No | Initialize per-session state from `event.agent_config` or restore from `event.checkpoint` when `event.resumed` is `True`. |
| `on_transcript_partial(event)` | No | Receive live interim transcripts (`event.text`) while the user is still speaking. |
| `on_user_interrupted(event)` | No | Called on barge-in. `event.heard_text` contains the exact text spoken before interruption. |
| `on_playback_finished(event)` | No | Called once TTS audio for `event.turn_id` finishes playing. |
| `on_session_ended(event)` | No | Release per-session resources (`event.reason`). |
| `ctx.cancelled` | — | `asyncio.Event` set immediately on interruption (the SDK also cancels the turn task). |
| `ctx.set_checkpoint(dict)` | — | Attaches JSON-serializable state to the final `speak` event for session persistence/resume. |
| `ctx.request_stop_speaking()` | — | Withdraws the current reply by emitting `stop_speaking` for `ctx.turn_id`. |

### What `AgentClient` Handles for You

- Sends `Authorization: Bearer <api_key>` in the HTTP upgrade headers (never inside JSON messages).
- Completes the `agent.hello` / `agent.ready` handshake and protocol version negotiation.
- Replies to `heartbeat.ping` with `heartbeat.pong`.
- Reconnects automatically with exponential backoff (`reconnect_initial_s=0.5`, `reconnect_max_s=8.0`), stopping only on fatal rejections (`unsupported_version`, `agent_id_mismatch`).
- Multiplexes concurrent sessions with isolated per-session bounded queues (`session_queue_maxsize=64`).
- Immediately cancels in-flight turns on `user.interrupted`.
- Streams every yielded chunk as `speak` (`final=False`) with zero lookahead buffering, then sends the terminal `speak` (`text=""`, `final=True`, `checkpoint=ctx.checkpoint`).
- Catches unhandled exceptions in `on_turn` and sends an `error` event (`code="agent_turn_error"`, `retryable=True`) so the session stays alive.

### Wrapping an Existing HTTP/SSE Agent Backend

If your agent already runs as a separate HTTP/SSE service (e.g., FastAPI, LangServe, CrewAI, etc.), see the production reference adapter in `src/voice_gateway/agents/interview_panel_adapter.py`. It demonstrates:

- Buffering streamed LLM tokens into complete sentences before `yield`
- Deduplicating turns using `event.turn_id` as an idempotency key
- Tracking `heard_text` across interruptions
- Saving/restoring upstream session IDs via `ctx.set_checkpoint(...)`

---

## Step 3: Test Locally (No Audio or Gateway Needed)

Before connecting to the gateway, you can test any `AgentHandler` directly in your terminal or pytest suite using `voice_gateway.sdk`:

### Interactive Terminal Chat

```python
import asyncio
from voice_gateway.sdk import run_local_cli

asyncio.run(run_local_cli(MyVoiceAgent()))
```

Built-in agents also support `--local`:

```bash
uv run python scripts/run_agent.py faq --local
```

### Automated Unit Tests with `LocalTextHarness`

```python
import pytest
from voice_gateway.sdk import LocalTextHarness


@pytest.mark.asyncio
async def test_my_agent() -> None:
    harness = LocalTextHarness(MyVoiceAgent(), agent_config={"tone": "concise"})
    await harness.start()

    result = await harness.say("Hello there")
    assert "Hello there" in result.full_text
    assert result.checkpoint is not None

    await harness.close()
```

---

## Step 4: Verify and Start a Voice Session

### 1. Confirm your agent is registered

```bash
curl http://127.0.0.1:7860/api/agents
```

Example response:

```json
{
  "agents": [
    {
      "agent_id": "my-agent",
      "instance_id": "my-agent-3f91ab2c",
      "transport": "websocket",
      "connected": true,
      "active_sessions": 0
    }
  ]
}
```

### 2. Talk to it in the browser

Open `http://127.0.0.1:7860/`. The browser client polls `GET /api/agents` every 5 seconds and automatically adds `my-agent` to the agent dropdown.

### 3. Or create a session programmatically

```bash
curl -X POST http://127.0.0.1:7860/api/sessions \
  -H "Content-Type: application/json" \
  -d '{
    "agent_id": "my-agent",
    "client_id": "web-user-123",
    "agent_config": {"persona": "helpful"},
    "resume_session_id": null
  }'
```

This returns `session_id` and a signed `session_token` used to authorize `POST /api/offer` (WebRTC SDP signaling), `GET /api/sessions/{session_id}`, and `DELETE /api/sessions/{session_id}`. Pass `resume_session_id` to resume a persisted session with its last saved `checkpoint`.

---

## Raw WebSocket Protocol (v1) — Any Language

If you are not using Python, connect directly to the gateway's WebSocket endpoint using standard JSON frames.

### 1. Connection & Authentication

- **URL:** `ws://<host>:<port>/ws/agent` (use `wss://` behind TLS in production)
- **Header:** `Authorization: Bearer <api_key>`

If the token is missing, invalid, or revoked, the gateway immediately closes the WebSocket with code **`4401`**.

### 2. Handshake

Within **10 seconds** of connecting, the agent must send `agent.hello`:

```json
{
  "type": "agent.hello",
  "agent_id": "my-agent",
  "instance_id": "my-agent-worker-1",
  "v": 1,
  "timestamp": "2026-12-01T04:00:00Z"
}
```

On success, the gateway replies with `agent.ready`:

```json
{
  "type": "agent.ready",
  "agent_id": "my-agent",
  "instance_id": "my-agent-worker-1",
  "v": 1,
  "heartbeat_interval_s": 10.0,
  "timestamp": "2026-12-01T04:00:00Z"
}
```

On failure, the gateway sends `agent.rejected` and closes the socket:

```json
{
  "type": "agent.rejected",
  "code": "agent_id_mismatch",
  "message": "Bearer token is bound to agent_id='my-agent', not 'other-agent'",
  "supported_versions": [1],
  "timestamp": "2026-12-01T04:00:00Z"
}
```

| Close Code | Rejection `code` | Meaning |
| --- | --- | --- |
| `4400` | `invalid_hello` | First frame was not a valid `agent.hello` (or timed out after 10s). |
| `4400` | `unsupported_version` | `v` is not in `supported_versions` (currently `[1]`). |
| `4401` | *(closed before accept)* | Missing, invalid, or revoked bearer token. |
| `4403` | `agent_id_mismatch` | `hello.agent_id` does not match the key's bound `agent_id`. |
| `4409` | `already_connected` | Another live instance is already connected for this `agent_id`. |
| `4008` | *(heartbeat eviction)* | Missed heartbeats past `heartbeat_timeout_s` (default `25.0s`). |

### 3. Heartbeats

Every `heartbeat_interval_s` (default `10.0s`), the gateway sends:

```json
{"type": "heartbeat.ping", "nonce": "9f3c1a2b", "timestamp": "2026-12-01T04:00:10Z"}
```

Your agent must reply before `heartbeat_timeout_s` (default `25.0s`):

```json
{"type": "heartbeat.pong", "nonce": "9f3c1a2b", "timestamp": "2026-12-01T04:00:10Z"}
```

*(Agents may also send `heartbeat.ping`; the gateway responds with `heartbeat.pong`.)*

### 4. Session Event Envelope (v1)

Every session event in either direction shares this envelope:

```json
{
  "v": 1,
  "type": "<event_type>",
  "event_id": "<unique-id>",
  "agent_id": "my-agent",
  "session_id": "sess-123456789abc",
  "seq": 1,
  "timestamp": "2026-12-01T04:00:00Z"
}
```

- `seq`: strictly monotonic integer starting at `1`, tracked independently per `(session_id, direction)`.
- Unknown fields are ignored (`extra="ignore"`) for forward compatibility.

#### Gateway → Agent Events

| `type` | Additional Fields | When Sent |
| --- | --- | --- |
| `session.started` | `resumed: bool`, `agent_config: object`, `checkpoint: object \| null` | New session opened, resumed via `resume_session_id`, or restored after agent reconnect. |
| `transcript.partial` | `text: string` | Live interim STT updates while the user is speaking. |
| `transcript.final` | `turn_id: string`, `text: string` | User finished speaking; begin streaming `speak` chunks for `turn_id`. |
| `user.interrupted` | `turn_id: string`, `heard_text: string` | User barged in (or turn timed out). Stop generating for `turn_id` immediately and trim assistant history to `heard_text`. |
| `playback.finished` | `turn_id: string` | TTS audio finished playing for `turn_id`. |
| `error` | `code: string`, `message: string`, `retryable: bool`, `turn_id: string \| null` | Protocol or authorization error (e.g. `invalid_event`, `forbidden_session`). |
| `session.ended` | `reason: string` | Session closed (e.g. `webrtc_closed`, `client_deleted`, `pipeline_ended`). Clean up session state. |

#### Agent → Gateway Events

| `type` | Additional Fields | Purpose |
| --- | --- | --- |
| `speak` | `turn_id: string`, `text: string`, `final: bool`, `checkpoint: object \| null` | Stream reply text to TTS. Send one or more chunks with `final: false`, then mark completion with `final: true` (can carry `text: ""` and optional `checkpoint`). |
| `stop_speaking` | `turn_id: string` | Immediately stop TTS playback and cancel the active reply for `turn_id`. |
| `error` | `code: string`, `message: string`, `retryable: bool`, `turn_id: string \| null` | Report a turn failure; gateway plays a fallback apology and keeps the session open. |
| `session.ended` | `reason: string` | Request that the gateway gracefully end the voice session. |

#### Example Turn Exchange

1. Gateway sends `transcript.final`:
   ```json
   {
     "v": 1,
     "type": "transcript.final",
     "event_id": "e1",
     "agent_id": "my-agent",
     "session_id": "sess-01",
     "seq": 2,
     "timestamp": "2026-12-01T04:01:00Z",
     "turn_id": "turn-a1b2c3d4e5",
     "text": "What is the weather like?"
   }
   ```
2. Agent streams sentence chunks (`final: false`):
   ```json
   {
     "v": 1,
     "type": "speak",
     "event_id": "a1",
     "agent_id": "my-agent",
     "session_id": "sess-01",
     "seq": 1,
     "timestamp": "2026-12-01T04:01:00.3Z",
     "turn_id": "turn-a1b2c3d4e5",
     "text": "It looks sunny and 72 degrees today.",
     "final": false
   }
   ```
3. Agent closes the turn (`final: true`) with an optional checkpoint:
   ```json
   {
     "v": 1,
     "type": "speak",
     "event_id": "a2",
     "agent_id": "my-agent",
     "session_id": "sess-01",
     "seq": 2,
     "timestamp": "2026-12-01T04:01:00.4Z",
     "turn_id": "turn-a1b2c3d4e5",
     "text": "",
     "final": true,
     "checkpoint": {"last_topic": "weather"}
   }
   ```
4. Gateway sends `playback.finished` (or `user.interrupted` if the user spoke over it).

### 5. Minimal Node.js Example (`ws`)

```js
import crypto from "node:crypto";
import WebSocket from "ws";

const AGENT_ID = "my-agent";
const API_KEY = process.env.VOICE_GATEWAY_AGENT_KEY || "dev-my-agent-key";
const URL = process.env.VOICE_GATEWAY_WS_URL || "ws://127.0.0.1:7860/ws/agent";

const seqBySession = new Map();
const nextSeq = (sid) => {
  const n = (seqBySession.get(sid) || 0) + 1;
  seqBySession.set(sid, n);
  return n;
};

const ws = new WebSocket(URL, {
  headers: { Authorization: `Bearer ${API_KEY}` },
});

ws.on("open", () => {
  ws.send(JSON.stringify({
    type: "agent.hello",
    agent_id: AGENT_ID,
    instance_id: `${AGENT_ID}-${crypto.randomBytes(4).toString("hex")}`,
    v: 1,
    timestamp: new Date().toISOString(),
  }));
});

ws.on("message", (raw) => {
  const msg = JSON.parse(raw.toString());

  if (msg.type === "heartbeat.ping") {
    ws.send(JSON.stringify({
      type: "heartbeat.pong",
      nonce: msg.nonce,
      timestamp: new Date().toISOString(),
    }));
    return;
  }

  if (msg.type === "transcript.final") {
    const reply = `You said: ${msg.text}.`;
    ws.send(JSON.stringify({
      v: 1,
      type: "speak",
      event_id: crypto.randomUUID(),
      agent_id: AGENT_ID,
      session_id: msg.session_id,
      seq: nextSeq(msg.session_id),
      timestamp: new Date().toISOString(),
      turn_id: msg.turn_id,
      text: reply,
      final: true,
    }));
  }

  if (msg.type === "session.ended") {
    seqBySession.delete(msg.session_id);
  }
});
```

---

## Optional: Registering an Agent In-Process

If you want to embed an `AgentHandler` directly inside the gateway process (works in `hybrid` and `inprocess` bridge modes):

```python
from voice_gateway.app import create_app

app = create_app(register_default_inprocess_agents=False)
app.state.gateway.registry.register(MyVoiceAgent())
```

---

## Runtime Behavior & Best Practices

Understanding how the gateway schedules turns and handles failures will make your agent feel snappy and reliable:

- **Stream complete sentences for minimum latency:** When a `speak` chunk ends with `.`, `!`, `?`, or `\n`, the gateway forwards it immediately to TTS as an aggregated sentence without waiting for the next chunk.
- **Avoid markdown in spoken output:** Strip bullet symbols, code fences, URLs, and tables — everything in `speak.text` is read aloud verbatim by TTS.
- **Watch the 2-second filler and 15-second turn timeout (`config/gateway.toml` `[bridge]`):**
  - If your agent has not emitted its first `speak` chunk within `slow_filler_s` (default **`2.0s`**), the gateway speaks `slow_filler_text` (`"Just a moment while I think about that."`).
  - If your agent has not emitted `final: true` within `turn_timeout_s` (default **`15.0s`**), the gateway cancels the turn, sends `user.interrupted`, and plays a timeout apology.
- **Handle interruptions cleanly:** As soon as `user.interrupted` arrives, stop streaming for that `turn_id` and record `event.heard_text` (not the full unplayed reply) as the assistant's turn in your conversation history. Any late `speak` frames for a cancelled or stale `turn_id` are dropped by the gateway.
- **Reconnect gracefully:** If your agent disconnects mid-session, the gateway cancels the active turn, plays a brief apology, and waits up to `reconnect_wait_s` (default **`10.0s`**). If your agent reconnects in time, the gateway re-sends `session.started` with `resumed: true` and the last saved `checkpoint`. Otherwise the gateway ends the session.
- **Keep turns idempotent:** Track processed `turn_id` values if your agent performs side effects (DB writes, tool calls, external API mutations).
- **Respect session isolation:** One connection serves one `agent_id`. Emitting an event for a `session_id` that does not belong to your agent returns `error` (`code: "forbidden_session"`).
- **One active instance per `agent_id`:** Connecting a second live process with the same `agent_id` is rejected with close code `4409` (`already_connected`).

---

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| WebSocket closes immediately with `4401` | Invalid, missing, or revoked bearer token | Verify `Authorization: Bearer <key>` matches `GATEWAY_AGENT_KEYS` or an active key from `/api/admin/keys`. |
| Rejected with `4403` (`agent_id_mismatch`) | `agent.hello.agent_id` differs from the key's bound `agent_id` | Ensure `AgentHandler.agent_id` matches the key's `agent_id`. |
| Rejected with `4409` (`already_connected`) | Another live worker is connected for the same `agent_id` | Stop the existing worker, or wait for stale heartbeat eviction (`25s`). |
| `POST /api/sessions` returns `503` | No remote or in-process agent available for `agent_id` | Confirm your agent is connected via `GET /api/agents` and check `[bridge].mode` in `config/gateway.toml`. |
| Gateway says `"Just a moment while I think about that."` | First `speak` chunk took longer than `2.0s` | Stream the first sentence earlier, or tune `[bridge].slow_filler_s` in `config/gateway.toml`. |
| Agent disconnected after ~25s idle | Missing `heartbeat.pong` responses | Reply to every `heartbeat.ping` with a `heartbeat.pong` carrying the same `nonce` (handled automatically by `AgentClient`). |
