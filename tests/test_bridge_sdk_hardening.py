"""Phase 2 hardening regression tests for Bridge, Contract, Hybrid, SDK, and Scripts."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import pytest
import uvicorn
import websockets
from pydantic import ValidationError

from voice_gateway.agents.echo import EchoAgent
from voice_gateway.app import create_app
from voice_gateway.bridge.auth import AgentKeyManager
from voice_gateway.bridge.base import AgentUnavailable
from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.bridge.hybrid import HybridBridge
from voice_gateway.bridge.inprocess import InProcessAgentSession, InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.bridge.websocket import WebSocketBridge
from voice_gateway.config import BridgeConfig, GatewayConfig, LimitsConfig, Secrets
from voice_gateway.contract.control import (
    AgentHello,
    AgentReady,
    HeartbeatPing,
    HeartbeatPong,
    parse_control_message,
)
from voice_gateway.contract.events import (
    MAX_DICT_JSON_BYTES,
    MAX_ID_LENGTH,
    MAX_TEXT_LENGTH,
    ErrorEvent,
    PlaybackFinished,
    SessionEnded,
    SessionStarted,
    Speak,
    TranscriptFinal,
    TranscriptPartial,
    UserInterrupted,
)
from voice_gateway.sdk.client import AgentClient
from voice_gateway.sdk.local_test import LocalTextHarness
from voice_gateway.session.store import MemorySessionStore


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@asynccontextmanager
async def _running_gateway(
    *,
    bridge_cfg: BridgeConfig | None = None,
    agent_keys: str = "faq:key-faq,interview:key-interview,echo:key-echo",
    register_inprocess: bool = False,
    custom_key_manager: Any | None = None,
    max_frame_bytes: int | None = None,
):
    port = _free_port()
    cfg = GatewayConfig(
        bridge=bridge_cfg
        or BridgeConfig(mode="websocket", heartbeat_interval_s=0.25, heartbeat_timeout_s=0.7),
        limits=LimitsConfig(require_session_token=True),
    )
    secrets = Secrets(GATEWAY_AGENT_KEYS=agent_keys)
    app = create_app(
        config=cfg,
        secrets=secrets,
        register_default_inprocess_agents=register_inprocess,
    )
    if custom_key_manager is not None:
        app.state.gateway.ws_bridge._key_manager = custom_key_manager
        app.state.gateway.ws_bridge._keys = custom_key_manager
    if max_frame_bytes is not None:
        app.state.gateway.ws_bridge._max_frame_bytes = max_frame_bytes

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    task = asyncio.create_task(server.serve())
    for _ in range(50):
        if server.started:
            break
        await asyncio.sleep(0.02)
    try:
        yield app, f"http://127.0.0.1:{port}", f"ws://127.0.0.1:{port}/ws/agent"
    finally:
        await app.state.gateway.ws_bridge.shutdown()
        server.should_exit = True
        await task


# ---------------------------------------------------------------------------
# 1. Contract schema bounds
# ---------------------------------------------------------------------------


def test_contract_schema_bounds_reject_blank_oversized_and_invalid_values() -> None:
    # Blank IDs rejected
    for bad_id in ("", "   "):
        with pytest.raises(ValidationError):
            Speak(agent_id=bad_id, session_id="s1", seq=1, turn_id="t1", text="hi")
        with pytest.raises(ValidationError):
            Speak(agent_id="a1", session_id=bad_id, seq=1, turn_id="t1", text="hi")
        with pytest.raises(ValidationError):
            Speak(agent_id="a1", session_id="s1", seq=1, turn_id=bad_id, text="hi")
        with pytest.raises(ValidationError):
            AgentHello(agent_id=bad_id, instance_id="i1", v=1)
        with pytest.raises(ValidationError):
            AgentHello(agent_id="a1", instance_id=bad_id, v=1)
        with pytest.raises(ValidationError):
            HeartbeatPing(nonce=bad_id)
        with pytest.raises(ValidationError):
            HeartbeatPong(nonce=bad_id)

    # Oversized IDs and text rejected
    with pytest.raises(ValidationError):
        Speak(agent_id="a" * (MAX_ID_LENGTH + 1), session_id="s1", seq=1, turn_id="t1", text="hi")
    with pytest.raises(ValidationError):
        Speak(agent_id="a1", session_id="s1", seq=1, turn_id="t1", text="x" * (MAX_TEXT_LENGTH + 1))

    # Empty final speak text MUST still be allowed
    empty_final = Speak(agent_id="a1", session_id="s1", seq=1, turn_id="t1", text="", final=True)
    assert empty_final.final is True

    # Oversized checkpoint & agent_config rejected
    huge = {"blob": "x" * (MAX_DICT_JSON_BYTES + 100)}
    with pytest.raises(ValidationError):
        Speak(agent_id="a1", session_id="s1", seq=1, turn_id="t1", text="", checkpoint=huge)
    with pytest.raises(ValidationError):
        SessionStarted(agent_id="a1", session_id="s1", seq=1, agent_config=huge)
    with pytest.raises(ValidationError):
        SessionStarted(agent_id="a1", session_id="s1", seq=1, checkpoint=huge)

    # Control numeric bounds: AgentHello.v >= 1, AgentReady.heartbeat_interval_s > 0
    with pytest.raises(ValidationError):
        AgentHello(agent_id="a1", instance_id="i1", v=0)
    with pytest.raises(ValidationError):
        AgentReady(agent_id="a1", instance_id="i1", v=1, heartbeat_interval_s=0.0)
    with pytest.raises(ValidationError):
        AgentReady(agent_id="a1", instance_id="i1", v=1, heartbeat_interval_s=-1.0)
    with pytest.raises(ValidationError):
        AgentReady(agent_id="a1", instance_id="i1", v=1, heartbeat_interval_s=float("inf"))


# ---------------------------------------------------------------------------
# 2. Queue-full non-deadlock & InProcess hardening
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inprocess_full_queue_emit_and_close_never_deadlock() -> None:
    session = InProcessAgentSession(handler=EchoAgent(), session_id="s-full", queue_maxsize=4)
    # Flood 20 non-terminal Speak events without any consumer draining the queue
    for i in range(1, 21):
        await asyncio.wait_for(
            session._emit(
                Speak(
                    agent_id="echo",
                    session_id="s-full",
                    seq=i,
                    turn_id="t1",
                    text=f"chunk-{i}",
                    final=False,
                )
            ),
            timeout=0.5,
        )
    assert session.dropped_events == 16

    # close() MUST complete immediately even while the queue is completely full
    await asyncio.wait_for(session.close("done"), timeout=0.5)

    # Drain remaining items cleanly until None sentinel ends the stream
    drained = [ev async for ev in session.events()]
    assert len(drained) == 3  # 1 slot evicted to enqueue None sentinel


@pytest.mark.asyncio
async def test_inprocess_empty_yield_turn_emits_terminal_final_speak() -> None:
    class _SilentAgent(AgentHandler):
        agent_id: ClassVar[str] = "silent"

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            if False:
                yield ""

    reg = AgentRegistry()
    reg.register(_SilentAgent())
    bridge = InProcessBridge(reg)
    sess = await bridge.open_session(agent_id="silent", session_id="s-silent")

    await sess.send(
        TranscriptFinal(agent_id="silent", session_id="s-silent", seq=2, turn_id="t-1", text="hi")
    )
    ev = await asyncio.wait_for(sess.events().__anext__(), timeout=1.0)
    assert isinstance(ev, Speak)
    assert ev.final is True
    assert ev.text == ""
    assert ev.turn_id == "t-1"
    await sess.close()

    # Also works cleanly via LocalTextHarness without hanging
    harness = LocalTextHarness(_SilentAgent())
    res = await harness.say("hi", timeout_s=1.0)
    assert res.full_text == ""
    await harness.close()


@pytest.mark.asyncio
async def test_inprocess_pre_cancelled_turn_skips_on_turn_and_aclosing_runs() -> None:
    on_turn_calls = 0
    cleanup_ran = asyncio.Event()

    class _TrackedAgent(AgentHandler):
        agent_id: ClassVar[str] = "tracked"

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            nonlocal on_turn_calls
            on_turn_calls += 1
            try:
                yield "first"
                await asyncio.sleep(5.0)
                yield "never"
            finally:
                cleanup_ran.set()

    reg = AgentRegistry()
    reg.register(_TrackedAgent())
    bridge = InProcessBridge(reg)
    sess = await bridge.open_session(agent_id="tracked", session_id="s-tr")

    # Pre-cancel turn-pre before TranscriptFinal arrives -> on_turn MUST NOT be called
    await sess.send(
        UserInterrupted(
            agent_id="tracked", session_id="s-tr", seq=2, turn_id="turn-pre", heard_text=""
        )
    )
    await sess.send(
        TranscriptFinal(
            agent_id="tracked", session_id="s-tr", seq=3, turn_id="turn-pre", text="hello"
        )
    )
    await asyncio.sleep(0.05)
    assert on_turn_calls == 0

    # Active turn cancelled mid-stream -> aclosing deterministically runs generator finally:
    await sess.send(
        TranscriptFinal(
            agent_id="tracked", session_id="s-tr", seq=4, turn_id="turn-live", text="go"
        )
    )
    ev = await asyncio.wait_for(sess.events().__anext__(), timeout=1.0)
    assert isinstance(ev, Speak) and ev.text == "first"

    await sess.send(
        UserInterrupted(
            agent_id="tracked", session_id="s-tr", seq=5, turn_id="turn-live", heard_text="first"
        )
    )
    await asyncio.wait_for(cleanup_ran.wait(), timeout=1.0)
    assert on_turn_calls == 1

    # Bounded _cancelled_turns never grows past 256
    for i in range(400):
        sess._cancelled_turns.add(f"turn-cap-{i}")
    assert len(sess._cancelled_turns) <= 256
    await sess.close()


@pytest.mark.asyncio
async def test_inprocess_callback_exceptions_are_isolated_and_session_ended_closes() -> None:
    class _FlakyCallbacksAgent(AgentHandler):
        agent_id: ClassVar[str] = "flaky"

        async def on_session_started(self, event: SessionStarted) -> None:
            raise RuntimeError("boom start")

        async def on_transcript_partial(self, event: TranscriptPartial) -> None:
            raise RuntimeError("boom partial")

        async def on_user_interrupted(self, event: UserInterrupted) -> None:
            raise RuntimeError("boom interrupt")

        async def on_playback_finished(self, event: PlaybackFinished) -> None:
            raise RuntimeError("boom playback")

        async def on_session_ended(self, event: SessionEnded) -> None:
            raise RuntimeError("boom ended")

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            yield f"ok: {event.text}"

    reg = AgentRegistry()
    reg.register(_FlakyCallbacksAgent())
    bridge = InProcessBridge(reg)
    sess = await bridge.open_session(agent_id="flaky", session_id="s-flaky")

    # on_session_started error emitted as ErrorEvent instead of crashing open_session
    err_ev = await asyncio.wait_for(sess.events().__anext__(), timeout=1.0)
    assert isinstance(err_ev, ErrorEvent)
    assert err_ev.code == "agent_callback_error"

    # Partial/interrupt/playback errors don't crash session
    await sess.send(TranscriptPartial(agent_id="flaky", session_id="s-flaky", seq=2, text="hel"))
    await sess.send(
        UserInterrupted(agent_id="flaky", session_id="s-flaky", seq=3, turn_id="t0", heard_text="")
    )
    await sess.send(PlaybackFinished(agent_id="flaky", session_id="s-flaky", seq=4, turn_id="t0"))

    # Turn still works normally
    await sess.send(
        TranscriptFinal(agent_id="flaky", session_id="s-flaky", seq=5, turn_id="t1", text="hi")
    )
    ev1 = await asyncio.wait_for(sess.events().__anext__(), timeout=1.0)
    assert isinstance(ev1, Speak) and ev1.text == "ok: hi"
    ev2 = await asyncio.wait_for(sess.events().__anext__(), timeout=1.0)
    assert isinstance(ev2, Speak) and ev2.final is True

    # on_session_ended raises, yet session STILL closes cleanly in finally
    await sess.send(SessionEnded(agent_id="flaky", session_id="s-flaky", seq=6, reason="done"))
    assert sess.is_connected is False


# ---------------------------------------------------------------------------
# 3. LocalTextHarness hardening (StopSpeaking, turn_id ErrorEvent, timeout)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_local_harness_stop_speaking_and_turn_id_error_filtering() -> None:
    class _StopAgent(AgentHandler):
        agent_id: ClassVar[str] = "stopper"

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            if event.text == "stop":
                ctx.request_stop_speaking()
                yield "withdrawn"
                return
            yield "ok"

    harness = LocalTextHarness(_StopAgent())
    await harness.start()

    # Inject a stale ErrorEvent for an unrelated turn_id -> say() must ignore it
    await harness._session._emit(
        ErrorEvent(
            agent_id="stopper",
            session_id=harness.session_id,
            seq=999,
            code="stale_err",
            message="old turn failed",
            turn_id="turn-unrelated",
        )
    )
    res_stop = await harness.say("stop", timeout_s=2.0)
    assert res_stop.stopped is True

    res_ok = await harness.say("hello", timeout_s=2.0)
    assert res_ok.stopped is False
    assert res_ok.full_text == "ok"
    await harness.close()


# ---------------------------------------------------------------------------
# 4. HybridBridge & AgentRegistry hardening
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hybrid_bridge_validation_fallback_and_registry_guards() -> None:
    reg = AgentRegistry()

    class _BlankAgent(AgentHandler):
        agent_id: ClassVar[str] = "   "

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            yield ""

    with pytest.raises(ValueError):
        reg.register(_BlankAgent())

    reg.register(EchoAgent())
    reg.register(EchoAgent())  # Re-registering logs warning and overwrites cleanly
    assert reg.has("echo")

    store = MemorySessionStore()
    km = AgentKeyManager({"echo": "k1"})
    ws_bridge = WebSocketBridge(key_manager=km, store=store, config=BridgeConfig())
    inproc = InProcessBridge(reg)

    with pytest.raises(ValueError, match="Invalid bridge mode"):
        HybridBridge(ws_bridge=ws_bridge, inprocess_bridge=inproc, mode="bogus")

    hybrid = HybridBridge(ws_bridge=ws_bridge, inprocess_bridge=inproc, mode="hybrid")
    ws_only = HybridBridge(ws_bridge=ws_bridge, inprocess_bridge=inproc, mode="websocket")

    # Simulate WS reporting has_agent=True then raising AgentUnavailable during open_session
    async def _failing_ws_open(**kwargs):
        raise AgentUnavailable(kwargs["agent_id"], "dropped mid-open")

    with (
        patch.object(ws_bridge, "has_agent", return_value=True),
        patch.object(ws_bridge, "open_session", side_effect=_failing_ws_open),
    ):
        # Hybrid falls back cleanly to in-process
        sess = await hybrid.open_session(agent_id="echo", session_id="s-fb")
        assert isinstance(sess, InProcessAgentSession)
        await sess.close()

        # WebSocket-only mode propagates AgentUnavailable
        with pytest.raises(AgentUnavailable):
            await ws_only.open_session(agent_id="echo", session_id="s-ws-only")


# ---------------------------------------------------------------------------
# 5. WebSocketBridge live loopback hardening tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ws_queue_full_no_hol_blocking_and_close_never_deadlocks() -> None:
    async with _running_gateway(
        bridge_cfg=BridgeConfig(
            mode="websocket",
            heartbeat_interval_s=0.2,
            heartbeat_timeout_s=0.8,
            session_queue_maxsize=8,
        )
    ) as (app, _http_url, ws_url):
        ws_bridge: WebSocketBridge = app.state.gateway.ws_bridge
        async with websockets.connect(
            ws_url,
            additional_headers={"Authorization": "Bearer key-faq"},
            ping_interval=None,
        ) as ws:
            await ws.send(AgentHello(agent_id="faq", instance_id="hol-1", v=1).model_dump_json())
            ready = parse_control_message(await ws.recv())
            assert isinstance(ready, AgentReady)

            sess_a = await ws_bridge.open_session(agent_id="faq", session_id="sess-A")
            sess_b = await ws_bridge.open_session(agent_id="faq", session_id="sess-B")
            # Consume SessionStarted messages
            await asyncio.wait_for(ws.recv(), timeout=2.0)
            await asyncio.wait_for(ws.recv(), timeout=2.0)

            # Flood sess-A past queue_maxsize=8 without draining sess-A
            for seq in range(1, 35):
                await ws.send(
                    Speak(
                        agent_id="faq",
                        session_id="sess-A",
                        seq=seq,
                        turn_id="t-flood",
                        text=f"chunk-{seq}",
                        final=False,
                    ).model_dump_json()
                )

            # Immediately send a valid reply to sess-B -> MUST NOT be HOL-blocked by sess-A!
            await ws.send(
                Speak(
                    agent_id="faq",
                    session_id="sess-B",
                    seq=1,
                    turn_id="t-b",
                    text="fast-b",
                    final=True,
                ).model_dump_json()
            )
            ev_b = await asyncio.wait_for(sess_b.events().__anext__(), timeout=2.0)
            assert isinstance(ev_b, Speak)
            assert ev_b.text == "fast-b"
            assert sess_a.dropped_events > 0

            # mark_disconnected and close() on full sess-A MUST complete immediately (no deadlock!)
            await asyncio.wait_for(sess_a.mark_disconnected(), timeout=0.5)
            await asyncio.wait_for(sess_a.close("test_done"), timeout=0.5)
            await asyncio.wait_for(sess_b.close("test_done"), timeout=0.5)


@pytest.mark.asyncio
async def test_ws_malformed_frames_binary_oversized_and_spoofed_disconnect() -> None:
    async with _running_gateway(max_frame_bytes=1024) as (app, _http_url, ws_url):
        ws_bridge: WebSocketBridge = app.state.gateway.ws_bridge

        # 0. Disconnect before agent.hello must not crash server
        async with websockets.connect(
            ws_url, additional_headers={"Authorization": "Bearer key-faq"}
        ):
            pass
        await asyncio.sleep(0.05)

        async with websockets.connect(
            ws_url,
            additional_headers={"Authorization": "Bearer key-faq"},
            ping_interval=None,
        ) as ws:
            await ws.send(AgentHello(agent_id="faq", instance_id="fuzz-1", v=1).model_dump_json())
            ready = parse_control_message(await ws.recv())
            assert isinstance(ready, AgentReady)

            sess = await ws_bridge.open_session(agent_id="faq", session_id="sess-fuzz")
            _started = await asyncio.wait_for(ws.recv(), timeout=2.0)

            async def _recv_next_error() -> dict[str, Any]:
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                    msg = json.loads(raw)
                    if msg.get("type") == "heartbeat.ping":
                        await ws.send(HeartbeatPong(nonce=msg["nonce"]).model_dump_json())
                        continue
                    return msg

            # Non-dict JSON payloads, bad JSON, malformed heartbeats, binary frame, oversized frame
            bad_payloads: list[str | bytes] = [
                "null",
                "[]",
                "123",
                '"hello"',
                "{not-json",
                json.dumps({"type": "heartbeat.pong"}),  # missing nonce
                json.dumps({"type": "heartbeat.ping"}),  # missing nonce
                b"\x00\x01\x02\x03",  # binary frame
                json.dumps({"type": "speak", "pad": "x" * 2048}),  # oversized (> 1024)
            ]
            for payload in bad_payloads:
                await ws.send(payload)
                err = await _recv_next_error()
                assert err["type"] == "error"
                assert err["code"] == "invalid_event"

            # Spoofed gateway-internal `agent_disconnected` error code rejected!
            await ws.send(
                ErrorEvent(
                    agent_id="faq",
                    session_id="sess-fuzz",
                    seq=1,
                    code="agent_disconnected",
                    message="spoofed disconnect",
                ).model_dump_json()
            )
            err_spoof = await _recv_next_error()
            assert err_spoof["type"] == "error"
            assert err_spoof["code"] == "invalid_event"

            # Socket is STILL alive and delivers valid Speak with monotonic seq!
            valid_speak = Speak(
                agent_id="faq",
                session_id="sess-fuzz",
                seq=1,
                turn_id="t-1",
                text="still alive",
                final=True,
            )
            await ws.send(valid_speak.model_dump_json())
            delivered = await asyncio.wait_for(sess.events().__anext__(), timeout=2.0)
            assert isinstance(delivered, Speak)
            assert delivered.text == "still alive"

            # Replay same event_id OR non-monotonic seq -> rejected with invalid_event
            await ws.send(valid_speak.model_dump_json())
            err_dup = await _recv_next_error()
            assert err_dup["type"] == "error"
            assert err_dup["code"] == "invalid_event"

            await ws.send(
                Speak(
                    agent_id="faq",
                    session_id="sess-fuzz",
                    seq=1,
                    turn_id="t-2",
                    text="non-monotonic",
                    final=True,
                ).model_dump_json()
            )
            err_seq = await _recv_next_error()
            assert err_seq["type"] == "error"
            assert err_seq["code"] == "invalid_event"

            await sess.close()


class _StubFAQAgent(AgentHandler):
    agent_id: ClassVar[str] = "faq"

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        yield f"faq:{event.text}"


@pytest.mark.asyncio
async def test_ws_disconnect_by_key_id_scope_enforcement_and_shutdown() -> None:
    @dataclass
    class _FakeRecord:
        agent_id: str
        key_id: str
        scope: str

    class _ScopedKeyManager:
        def __init__(self) -> None:
            self.seen_scopes: list[str] = []

        async def verify_bearer_record_async(
            self,
            auth_header: str | None,
            *,
            required_scope: str = "agent_ws",
        ) -> _FakeRecord | None:
            self.seen_scopes.append(required_scope)
            if auth_header == "Bearer ws-key-1" and required_scope == "agent_ws":
                return _FakeRecord(agent_id="faq", key_id="kid_faq_1", scope="agent_ws")
            if auth_header == "Bearer ws-key-2" and required_scope == "agent_ws":
                return _FakeRecord(agent_id="echo", key_id="kid_echo_1", scope="agent_ws")
            # Session-scoped key must be rejected for required_scope="agent_ws"
            return None

    km = _ScopedKeyManager()
    async with _running_gateway(custom_key_manager=km) as (app, _http_url, ws_url):
        ws_bridge: WebSocketBridge = app.state.gateway.ws_bridge

        # Session-scoped / invalid key rejected pre-accept
        with pytest.raises(websockets.exceptions.WebSocketException):
            async with websockets.connect(
                ws_url, additional_headers={"Authorization": "Bearer session-only-key"}
            ):
                pass
        assert "agent_ws" in km.seen_scopes

        # Connect SDK with valid agent_ws key
        sdk = AgentClient(gateway_url=ws_url, api_key="ws-key-1", handler=_StubFAQAgent())
        t_sdk = asyncio.create_task(sdk.run_forever())
        assert await sdk.wait_connected(timeout_s=3.0)
        assert ws_bridge._connections["faq"].key_id == "kid_faq_1"

        sess = await ws_bridge.open_session(agent_id="faq", session_id="sess-revoke")

        # Unknown key_id returns 0
        assert await ws_bridge.disconnect_by_key_id("kid_missing") == 0

        # Revoking active key_id actively disconnects the WS, triggers agent_disconnected,
        # and SDK stops retrying on 4401!
        disconnected = await ws_bridge.disconnect_by_key_id(
            "kid_faq_1", code=4401, reason="key_revoked"
        )
        assert disconnected == 1
        assert not ws_bridge.has_agent("faq")

        disc_ev = await asyncio.wait_for(sess.events().__anext__(), timeout=2.0)
        assert isinstance(disc_ev, ErrorEvent)
        assert disc_ev.code == "agent_disconnected"

        # SDK must exit cleanly on 4401 without looping forever
        await asyncio.wait_for(t_sdk, timeout=3.0)
        assert sdk.last_rejection is not None
        assert sdk.last_rejection.code == "unauthorized"
        await sess.close()

        # Connect echo and verify shutdown() closes with 1001 Going Away
        async with websockets.connect(
            ws_url,
            additional_headers={"Authorization": "Bearer ws-key-2"},
            ping_interval=None,
        ) as ws_echo:
            await ws_echo.send(
                AgentHello(agent_id="echo", instance_id="e-1", v=1).model_dump_json()
            )
            ready = parse_control_message(await ws_echo.recv())
            assert isinstance(ready, AgentReady)
            assert ws_bridge.has_agent("echo")

            await ws_bridge.shutdown()
            assert not ws_bridge.has_agent("echo")
            with pytest.raises(websockets.exceptions.ConnectionClosed) as exc_info:
                await asyncio.wait_for(ws_echo.recv(), timeout=2.0)
            assert exc_info.value.rcvd is not None
            assert exc_info.value.rcvd.code == 1001


@pytest.mark.asyncio
async def test_ws_heartbeat_nonce_check_and_ping_send_failure_eviction() -> None:
    async with _running_gateway(
        bridge_cfg=BridgeConfig(
            mode="websocket",
            heartbeat_interval_s=0.12,
            heartbeat_timeout_s=0.30,
        )
    ) as (app, _http_url, ws_url):
        ws_bridge: WebSocketBridge = app.state.gateway.ws_bridge

        # 1. Wrong pong nonce MUST NOT refresh last_pong_at -> evicted on heartbeat timeout
        async with websockets.connect(
            ws_url,
            additional_headers={"Authorization": "Bearer key-faq"},
            ping_interval=None,
        ) as ws:
            await ws.send(AgentHello(agent_id="faq", instance_id="bad-pong", v=1).model_dump_json())
            _ready = parse_control_message(await ws.recv())
            sess = await ws_bridge.open_session(agent_id="faq", session_id="sess-hb")
            _started = await asyncio.wait_for(ws.recv(), timeout=1.0)

            # Reply to pings with a forged/mismatched nonce
            deadline = time.monotonic() + 0.65
            while time.monotonic() < deadline and ws_bridge.has_agent("faq"):
                with contextlib.suppress(TimeoutError, websockets.exceptions.ConnectionClosed):
                    raw = await asyncio.wait_for(ws.recv(), timeout=0.15)
                    data = json.loads(raw)
                    if data.get("type") == "heartbeat.ping":
                        await ws.send(HeartbeatPong(nonce="wrong-nonce").model_dump_json())

            assert not ws_bridge.has_agent("faq")
            disc_ev = await asyncio.wait_for(sess.events().__anext__(), timeout=1.0)
            assert isinstance(disc_ev, ErrorEvent)
            assert disc_ev.code == "agent_disconnected"
            await sess.close()

        # 2. Ping send failure immediately evicts dead connection and notifies sessions
        async with websockets.connect(
            ws_url,
            additional_headers={"Authorization": "Bearer key-echo"},
            ping_interval=None,
        ) as ws2:
            await ws2.send(
                AgentHello(agent_id="echo", instance_id="ping-fail", v=1).model_dump_json()
            )
            _ready2 = parse_control_message(await ws2.recv())
            sess2 = await ws_bridge.open_session(agent_id="echo", session_id="sess-pf")
            _started2 = await asyncio.wait_for(ws2.recv(), timeout=1.0)

            conn = ws_bridge._connections["echo"]

            async def _broken_send_text(_text: str) -> None:
                raise RuntimeError("broken pipe")

            conn.websocket.send_text = _broken_send_text  # type: ignore[method-assign]

            disc2 = await asyncio.wait_for(sess2.events().__anext__(), timeout=1.0)
            assert isinstance(disc2, ErrorEvent)
            assert disc2.code == "agent_disconnected"
            assert not ws_bridge.has_agent("echo")
            assert conn.closed is True
            await sess2.close()


@pytest.mark.asyncio
async def test_ws_duplicate_agent_concurrent_eviction_and_open_session_cleanup() -> None:
    async with _running_gateway(
        bridge_cfg=BridgeConfig(
            mode="websocket",
            heartbeat_interval_s=5.0,
            heartbeat_timeout_s=0.2,
        )
    ) as (app, _http_url, ws_url):
        ws_bridge: WebSocketBridge = app.state.gateway.ws_bridge

        # Connect initial stale instance
        async with websockets.connect(
            ws_url,
            additional_headers={"Authorization": "Bearer key-faq"},
            ping_interval=None,
        ) as stale_ws:
            await stale_ws.send(
                AgentHello(agent_id="faq", instance_id="stale-0", v=1).model_dump_json()
            )
            _ready = parse_control_message(await stale_ws.recv())
            # Force connection to look stale
            ws_bridge._connections["faq"].last_pong_at = time.monotonic() - 10.0

            # Race 3 concurrent replacement handshakes -> strictly 1 succeeds, 2 get rejected
            async def _attempt(idx: int) -> tuple[str, Any]:
                ws = await websockets.connect(
                    ws_url,
                    additional_headers={"Authorization": "Bearer key-faq"},
                    ping_interval=None,
                )
                await ws.send(
                    AgentHello(agent_id="faq", instance_id=f"racer-{idx}", v=1).model_dump_json()
                )
                reply = parse_control_message(await asyncio.wait_for(ws.recv(), timeout=2.0))
                return reply.type, ws

            outcomes = await asyncio.gather(_attempt(1), _attempt(2), _attempt(3))
            ready_ws = [ws for rtype, ws in outcomes if rtype == "agent.ready"]
            rejected_ws = [ws for rtype, ws in outcomes if rtype == "agent.rejected"]
            assert len(ready_ws) == 1
            assert len(rejected_ws) == 2

            # Verify open_session duplicate replacement & identity-checked unregister
            s1 = await ws_bridge.open_session(agent_id="faq", session_id="dup-sess")
            s2 = await ws_bridge.open_session(agent_id="faq", session_id="dup-sess")
            assert ws_bridge._sessions["faq"]["dup-sess"] is s2
            # Calling _unregister_session with stale s1 MUST NOT remove live s2
            ws_bridge._unregister_session("faq", "dup-sess", s1)
            assert ws_bridge._sessions["faq"]["dup-sess"] is s2
            await s2.close()
            assert "faq" not in ws_bridge._sessions
            assert "dup-sess" not in ws_bridge._session_owners

            # Verify failed open_session cleans up _sessions and _session_owners
            live_conn = ws_bridge._connections["faq"]

            async def _fail_send(_text: str) -> None:
                raise RuntimeError("socket gone")

            live_conn.websocket.send_text = _fail_send  # type: ignore[method-assign]
            with pytest.raises(AgentUnavailable):
                await ws_bridge.open_session(agent_id="faq", session_id="ghost-sess")
            assert "ghost-sess" not in ws_bridge._session_owners
            assert "faq" not in ws_bridge._sessions

            for _rtype, ws in outcomes:
                with contextlib.suppress(Exception):
                    await ws.close()


# ---------------------------------------------------------------------------
# 6. SDK hardening: fatal 401/403, dead-peer detection, callback isolation,
#    non-blocking interrupt, ErrorEvent no-orphan, empty-yield, close()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sdk_fatal_403_stops_retrying_and_sets_last_rejection() -> None:
    async with _running_gateway() as (_app, _http_url, ws_url):
        sdk = AgentClient(
            gateway_url=ws_url,
            api_key="invalid-secret-key",
            handler=_StubFAQAgent(),
            reconnect_initial_s=0.05,
        )
        # Must terminate quickly on HTTP 403 without infinite retries
        await asyncio.wait_for(sdk.run_forever(), timeout=3.0)
        assert sdk.last_rejection is not None
        assert sdk.last_rejection.code in ("unauthorized", "forbidden")


@pytest.mark.asyncio
async def test_sdk_already_connected_backs_off_without_resetting() -> None:
    async with _running_gateway() as (_app, _http_url, ws_url):
        sdk1 = AgentClient(gateway_url=ws_url, api_key="key-faq", handler=_StubFAQAgent())
        t1 = asyncio.create_task(sdk1.run_forever())
        assert await sdk1.wait_connected(timeout_s=3.0)

        attempts = 0
        sdk2 = AgentClient(
            gateway_url=ws_url,
            api_key="key-faq",
            handler=_StubFAQAgent(),
            reconnect_initial_s=0.08,
            reconnect_max_s=0.64,
        )
        orig_connect = sdk2._connect_once

        async def _counted_connect() -> bool:
            nonlocal attempts
            attempts += 1
            return await orig_connect()

        sdk2._connect_once = _counted_connect  # type: ignore[method-assign]
        t2 = asyncio.create_task(sdk2.run_forever())
        await asyncio.sleep(0.45)
        await sdk2.close()
        await asyncio.wait_for(t2, timeout=2.0)

        assert sdk2.last_rejection is not None
        assert sdk2.last_rejection.code == "already_connected"
        # With exponential backoff (0.08 -> 0.16 -> 0.32), attempts in 0.45s must be bounded
        assert 2 <= attempts <= 5

        await sdk1.close()
        await t1


@pytest.mark.asyncio
async def test_sdk_dead_peer_timeout_error_event_no_orphan_and_callback_isolation() -> None:
    ended_sessions: list[str] = []

    class _ResilientAgent(AgentHandler):
        agent_id: ClassVar[str] = "faq"

        async def on_session_started(self, event: SessionStarted) -> None:
            if event.session_id == "sess-boom":
                raise RuntimeError("callback crash")

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            if event.text == "empty":
                if False:
                    yield ""
                return
            yield f"reply:{event.text}"

        async def on_session_ended(self, event: SessionEnded) -> None:
            ended_sessions.append(event.session_id)

    # 1. Dead-peer detection against a silent mock WS server (no heartbeats sent)
    connections_seen = 0
    reconnected = asyncio.Event()

    async def _silent_server(ws) -> None:
        nonlocal connections_seen
        connections_seen += 1
        _hello = await ws.recv()
        await ws.send(
            AgentReady(
                agent_id="faq",
                instance_id="srv",
                v=1,
                heartbeat_interval_s=0.06,
            ).model_dump_json()
        )
        if connections_seen == 1:
            # Stay completely silent until SDK dead-peer timeout triggers reconnect
            with contextlib.suppress(Exception):
                await asyncio.sleep(5.0)
        else:
            # Send gateway ErrorEvent(session_id="unknown") -> SDK must NOT create orphan task
            await ws.send(
                ErrorEvent(
                    agent_id="faq",
                    session_id="unknown",
                    seq=1,
                    code="invalid_event",
                    message="test",
                ).model_dump_json()
            )
            # Also send non-dict JSON & malformed heartbeat -> must not crash SDK
            await ws.send("null")
            await ws.send(json.dumps({"type": "heartbeat.ping"}))
            reconnected.set()
            with contextlib.suppress(Exception):
                await asyncio.sleep(5.0)

    port = _free_port()
    async with websockets.serve(_silent_server, "127.0.0.1", port):
        sdk = AgentClient(
            gateway_url=f"ws://127.0.0.1:{port}",
            api_key="k",
            handler=_ResilientAgent(),
            reconnect_initial_s=0.05,
        )
        task = asyncio.create_task(sdk.run_forever())
        await asyncio.wait_for(reconnected.wait(), timeout=2.5)
        await asyncio.sleep(0.05)
        assert "unknown" not in sdk._sessions
        assert connections_seen >= 2
        await sdk.close()
        await asyncio.wait_for(task, timeout=2.0)

    # 2. Callback isolation, empty-yield turn, and close() invoking on_session_ended
    async with _running_gateway() as (app, _http_url, ws_url):
        ws_bridge: WebSocketBridge = app.state.gateway.ws_bridge
        sdk2 = AgentClient(gateway_url=ws_url, api_key="key-faq", handler=_ResilientAgent())
        t2 = asyncio.create_task(sdk2.run_forever())
        assert await sdk2.wait_connected(timeout_s=3.0)

        sess = await ws_bridge.open_session(agent_id="faq", session_id="sess-boom")
        # on_session_started raised -> emits ErrorEvent(code="agent_callback_error")
        err_ev = await asyncio.wait_for(sess.events().__anext__(), timeout=2.0)
        assert isinstance(err_ev, ErrorEvent)
        assert err_ev.code == "agent_callback_error"

        # Session loop is STILL alive -> empty-yield turn completes immediately!
        await sess.send(
            TranscriptFinal(
                agent_id="faq", session_id="sess-boom", seq=2, turn_id="t-empty", text="empty"
            )
        )
        empty_ev = await asyncio.wait_for(sess.events().__anext__(), timeout=2.0)
        assert isinstance(empty_ev, Speak)
        assert empty_ev.final is True and empty_ev.text == ""

        # Next normal turn also succeeds!
        await sess.send(
            TranscriptFinal(
                agent_id="faq", session_id="sess-boom", seq=3, turn_id="t-ok", text="works"
            )
        )
        ok_ev = await asyncio.wait_for(sess.events().__anext__(), timeout=2.0)
        assert isinstance(ok_ev, Speak) and ok_ev.text == "reply:works"
        fin_ev = await asyncio.wait_for(sess.events().__anext__(), timeout=2.0)
        assert isinstance(fin_ev, Speak) and fin_ev.final is True

        # Closing SDK invokes on_session_ended for active sessions
        await sdk2.close()
        await asyncio.wait_for(t2, timeout=2.0)
        assert "sess-boom" in ended_sessions
        await sess.close()


@pytest.mark.asyncio
async def test_sdk_unresumed_session_expires_after_reconnect_and_monotonic_resume_seq() -> None:
    ended: list[str] = []
    started_seqs: list[int] = []

    class _SpyAgent(AgentHandler):
        agent_id: ClassVar[str] = "faq"

        async def on_session_started(self, event: SessionStarted) -> None:
            started_seqs.append(event.seq)

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            yield "ok"

        async def on_session_ended(self, event: SessionEnded) -> None:
            ended.append(event.session_id)

    async with _running_gateway(
        bridge_cfg=BridgeConfig(mode="websocket", reconnect_wait_s=3.0)
    ) as (app, _http_url, ws_url):
        ws_bridge: WebSocketBridge = app.state.gateway.ws_bridge
        sdk = AgentClient(
            gateway_url=ws_url,
            api_key="key-faq",
            handler=_SpyAgent(),
            reconnect_initial_s=0.05,
            resume_grace_s=0.2,
        )
        t_sdk = asyncio.create_task(sdk.run_forever())
        assert await sdk.wait_connected(timeout_s=3.0)

        s_keep = await ws_bridge.open_session(agent_id="faq", session_id="sess-keep")
        s_drop = await ws_bridge.open_session(agent_id="faq", session_id="sess-drop")
        await asyncio.sleep(0.05)

        # Close s_drop on gateway before disconnect so gateway won't resume it
        await s_drop.close("gone")
        assert sdk._ws is not None
        await sdk._ws.close()

        # s_keep gets agent_disconnected with seq >= 1, then resumes with seq > 1 (monotonic!)
        disc = await asyncio.wait_for(s_keep.events().__anext__(), timeout=2.0)
        assert isinstance(disc, ErrorEvent) and disc.code == "agent_disconnected"
        assert await s_keep.wait_reconnected(timeout_s=3.0) is True
        await asyncio.sleep(0.35)

        # Unresumed sess-drop expired and called on_session_ended; resumed seq was > 1
        assert "sess-drop" in ended
        assert "sess-drop" not in sdk._sessions
        assert "sess-keep" in sdk._sessions
        assert any(seq > 1 for seq in started_seqs)

        await s_keep.close()
        await sdk.close()
        await asyncio.wait_for(t_sdk, timeout=2.0)


@pytest.mark.asyncio
async def test_sdk_interrupt_does_not_block_concurrent_session_hol() -> None:
    slow_cleanup_started = asyncio.Event()

    class _SlowCleanupAgent(AgentHandler):
        agent_id: ClassVar[str] = "faq"

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            if event.session_id == "sess-slow":
                try:
                    yield "starting"
                    await asyncio.sleep(5.0)
                finally:
                    slow_cleanup_started.set()
                    await asyncio.sleep(0.3)
            else:
                yield "fast-reply"

    async with _running_gateway() as (app, _http_url, ws_url):
        ws_bridge: WebSocketBridge = app.state.gateway.ws_bridge
        sdk = AgentClient(gateway_url=ws_url, api_key="key-faq", handler=_SlowCleanupAgent())
        t_sdk = asyncio.create_task(sdk.run_forever())
        assert await sdk.wait_connected(timeout_s=3.0)

        s_slow = await ws_bridge.open_session(agent_id="faq", session_id="sess-slow")
        s_fast = await ws_bridge.open_session(agent_id="faq", session_id="sess-fast")

        await s_slow.send(
            TranscriptFinal(agent_id="faq", session_id="sess-slow", seq=2, turn_id="t-s", text="go")
        )
        ev_start = await asyncio.wait_for(s_slow.events().__anext__(), timeout=2.0)
        assert isinstance(ev_start, Speak) and ev_start.text == "starting"

        # Interrupt sess-slow (0.3s cleanup) AND immediately send turn to sess-fast
        t0 = time.monotonic()
        await s_slow.send(
            UserInterrupted(
                agent_id="faq", session_id="sess-slow", seq=3, turn_id="t-s", heard_text="starting"
            )
        )
        await s_fast.send(
            TranscriptFinal(agent_id="faq", session_id="sess-fast", seq=2, turn_id="t-f", text="hi")
        )

        ev_fast = await asyncio.wait_for(s_fast.events().__anext__(), timeout=1.0)
        elapsed = time.monotonic() - t0
        assert isinstance(ev_fast, Speak) and ev_fast.text == "fast-reply"
        # Fast session MUST NOT have waited for sess-slow's 0.3s teardown!
        assert elapsed < 0.25

        await slow_cleanup_started.wait()
        await s_slow.close()
        await s_fast.close()
        await sdk.close()
        await asyncio.wait_for(t_sdk, timeout=2.0)


# ---------------------------------------------------------------------------
# 7. Script hardening checks
# ---------------------------------------------------------------------------


def test_scripts_latency_report_corrupt_jsonl_and_run_gateway_missing_config(
    tmp_path: Path,
) -> None:
    turns_file = tmp_path / "turns.jsonl"
    turns_file.write_text(
        "\n".join(
            [
                json.dumps({"voice_mode": "cascade", "total_e2e_ms": 25.0}),
                "{corrupt-line",
                json.dumps(["not-a-dict"]),
                json.dumps({"voice_mode": "s2s", "total_e2e_ms": 18.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    client_file = tmp_path / "client.jsonl"
    client_file.write_text(
        "\n".join(
            [
                json.dumps({"metric": "e2e_ms", "value_ms": 40.0}),
                json.dumps({"metric": "e2e_ms"}),  # missing value_ms
                "{bad-client-json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/latency_report.py",
            "--turns",
            str(turns_file),
            "--client",
            str(client_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "[cascade]" in proc.stdout
    assert "[s2s]" in proc.stdout
    assert "e2e_ms" in proc.stdout
    assert "WARNING:" in proc.stderr

    # run_gateway.py fails fast if explicit --config does not exist
    missing_cfg = tmp_path / "does_not_exist.toml"
    gw_proc = subprocess.run(
        [sys.executable, "scripts/run_gateway.py", "--config", str(missing_cfg)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gw_proc.returncode != 0
    assert "Config file not found" in gw_proc.stderr


@pytest.mark.asyncio
async def test_sdk_close_aborts_inflight_connect_and_run_agent_warns_plaintext_ws() -> None:
    import importlib.util

    # 1. AgentClient.close() cancels a hanging websockets.connect() handshake promptly
    connect_started = asyncio.Event()

    class _HangingConnectCM:
        async def __aenter__(self):
            connect_started.set()
            await asyncio.sleep(30.0)

        async def __aexit__(self, *args):
            return False

    with patch("voice_gateway.sdk.client.websockets.connect", return_value=_HangingConnectCM()):
        sdk = AgentClient(
            gateway_url="ws://127.0.0.1:9999/ws/agent",
            api_key="k",
            handler=EchoAgent(),
        )
        run_task = asyncio.create_task(sdk.run_forever())
        await asyncio.wait_for(connect_started.wait(), timeout=1.0)
        t0 = time.monotonic()
        await asyncio.wait_for(sdk.close(), timeout=1.0)
        await asyncio.wait_for(run_task, timeout=1.0)
        assert (time.monotonic() - t0) < 0.5

    # 2. scripts/run_agent.py warns on plaintext ws:// to non-loopback host
    spec = importlib.util.spec_from_file_location("run_agent_mod", Path("scripts/run_agent.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    warnings: list[str] = []
    with patch.object(mod.logger, "warning", side_effect=warnings.append):
        mod._warn_if_plaintext_non_loopback("ws://127.0.0.1:7860/ws/agent")
        mod._warn_if_plaintext_non_loopback("wss://gateway.example.com/ws/agent")
        assert len(warnings) == 0
        mod._warn_if_plaintext_non_loopback("ws://gateway.example.com/ws/agent")
        assert len(warnings) == 1
        assert "plaintext ws://" in warnings[0]
