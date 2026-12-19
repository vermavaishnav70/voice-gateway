"""Gate 4 WebSocket bridge, Python SDK, handshake, keys, isolation, and failure-rule tests."""

from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import ClassVar

import httpx
import pytest
import uvicorn
import websockets

from voice_gateway.agents.faq import FAQAgent
from voice_gateway.agents.interview import InterviewPanelAgent
from voice_gateway.app import create_app
from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.config import BridgeConfig, GatewayConfig, LimitsConfig, Secrets
from voice_gateway.contract.control import AgentHello, parse_control_message
from voice_gateway.contract.events import (
    ErrorEvent,
    SessionStarted,
    Speak,
    TranscriptFinal,
)
from voice_gateway.sdk.client import AgentClient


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
):
    port = _free_port()
    cfg = GatewayConfig(
        bridge=bridge_cfg
        or BridgeConfig(mode="websocket", heartbeat_interval_s=0.3, heartbeat_timeout_s=0.8),
        limits=LimitsConfig(require_session_token=True),
    )
    secrets = Secrets(GATEWAY_AGENT_KEYS=agent_keys)
    app = create_app(
        config=cfg,
        secrets=secrets,
        register_default_inprocess_agents=register_inprocess,
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    task = asyncio.create_task(server.serve())
    # Wait for server startup
    for _ in range(50):
        if server.started:
            break
        await asyncio.sleep(0.02)
    try:
        yield app, f"http://127.0.0.1:{port}", f"ws://127.0.0.1:{port}/ws/agent"
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_ws_handshake_auth_version_and_duplicate_rejection() -> None:
    async with _running_gateway() as (_app, http_url, ws_url):
        # 1. No agent connected -> authenticated POST /api/sessions refused with 503
        async with httpx.AsyncClient(base_url=http_url) as client:
            resp = await client.post(
                "/api/sessions",
                json={"agent_id": "faq"},
                headers={"Authorization": "Bearer key-faq"},
            )
            assert resp.status_code == 503

        # 2. Invalid bearer key rejected
        with pytest.raises(websockets.exceptions.WebSocketException):
            async with websockets.connect(
                ws_url, additional_headers={"Authorization": "Bearer wrong-key"}
            ) as ws:
                await ws.recv()

        # 3. Unsupported protocol version rejected with clear AgentRejected
        async with websockets.connect(
            ws_url, additional_headers={"Authorization": "Bearer key-faq"}
        ) as ws:
            await ws.send(AgentHello(agent_id="faq", instance_id="bad-v", v=99).model_dump_json())
            reply = parse_control_message(await ws.recv())
            assert reply.type == "agent.rejected"
            assert reply.code == "unsupported_version"

        # 4. Connect valid SDK client for FAQ
        sdk1 = AgentClient(gateway_url=ws_url, api_key="key-faq", handler=FAQAgent())
        t1 = asyncio.create_task(sdk1.run_forever())
        assert await sdk1.wait_connected(timeout_s=3.0)

        # 5. Second connection for the same agent_id is rejected
        async with websockets.connect(
            ws_url, additional_headers={"Authorization": "Bearer key-faq"}
        ) as ws2:
            await ws2.send(AgentHello(agent_id="faq", instance_id="dup-2", v=1).model_dump_json())
            reply2 = parse_control_message(await ws2.recv())
            assert reply2.type == "agent.rejected"
            assert reply2.code == "already_connected"

        await sdk1.close()
        await t1


@pytest.mark.asyncio
async def test_ws_session_isolation_and_cross_session_block() -> None:
    async with _running_gateway() as (app, _http_url, ws_url):
        # Connect FAQ via SDK and Interview via raw WS so we can try a spoofing attack
        faq_sdk = AgentClient(gateway_url=ws_url, api_key="key-faq", handler=FAQAgent())
        t_faq = asyncio.create_task(faq_sdk.run_forever())
        assert await faq_sdk.wait_connected(timeout_s=3.0)

        ws_bridge = app.state.gateway.ws_bridge
        s1 = await ws_bridge.open_session(agent_id="faq", session_id="sess-A")
        s2 = await ws_bridge.open_session(agent_id="faq", session_id="sess-B")

        # Send two distinct questions simultaneously to two sessions on ONE connection
        await s1.send(
            TranscriptFinal(
                agent_id="faq",
                session_id="sess-A",
                seq=2,
                turn_id="turn-A",
                text="What are your support hours?",
            )
        )
        await s2.send(
            TranscriptFinal(
                agent_id="faq",
                session_id="sess-B",
                seq=2,
                turn_id="turn-B",
                text="How much does the Pro pricing plan cost?",
            )
        )

        async def _collect_turn(sess) -> str:
            parts = []
            async for ev in sess.events():
                if isinstance(ev, Speak):
                    parts.append(ev.text)
                    if ev.final:
                        break
            return " ".join(parts)

        ans_a, ans_b = await asyncio.gather(_collect_turn(s1), _collect_turn(s2))
        assert "Monday through Friday" in ans_a
        assert "49 dollars" not in ans_a
        assert "49 dollars" in ans_b
        assert "Monday through Friday" not in ans_b

        # Rogue `interview` agent attempts to inject a `speak` into `sess-A` (owned by `faq`)
        async with websockets.connect(
            ws_url, additional_headers={"Authorization": "Bearer key-interview"}
        ) as rogue_ws:
            await rogue_ws.send(
                AgentHello(agent_id="interview", instance_id="rogue", v=1).model_dump_json()
            )
            _ready = parse_control_message(await rogue_ws.recv())
            await rogue_ws.send(
                Speak(
                    agent_id="interview",
                    session_id="sess-A",
                    seq=1,
                    turn_id="turn-spoof",
                    text="INJECTED CROSS SESSION",
                    final=True,
                ).model_dump_json()
            )
            err_raw = await asyncio.wait_for(rogue_ws.recv(), timeout=2.0)
            err_data = json.loads(err_raw)
            assert err_data["type"] == "error"
            assert err_data["code"] == "forbidden_session"

        await s1.close()
        await s2.close()
        await faq_sdk.close()
        await t_faq


@pytest.mark.asyncio
async def test_ws_mid_turn_disconnect_reconnects_and_resumes_from_checkpoint() -> None:
    resumed_checkpoints: list[dict | None] = []

    class _CheckpointAgent(AgentHandler):
        agent_id: ClassVar[str] = "interview"

        async def on_session_started(self, event: SessionStarted) -> None:
            if event.resumed:
                resumed_checkpoints.append(event.checkpoint)

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            ctx.set_checkpoint({"step": 2, "last_text": event.text})
            yield f"Processed: {event.text}"

    async with _running_gateway(
        bridge_cfg=BridgeConfig(mode="websocket", reconnect_wait_s=3.0)
    ) as (app, _http_url, ws_url):
        gw = app.state.gateway
        agent = _CheckpointAgent()
        sdk = AgentClient(
            gateway_url=ws_url,
            api_key="key-interview",
            handler=agent,
            reconnect_initial_s=0.1,
        )
        t_sdk = asyncio.create_task(sdk.run_forever())
        assert await sdk.wait_connected(timeout_s=3.0)

        # Create session record in store so checkpoint persists
        created = await gw.sessions.create_session(agent_id="interview")
        sess = await gw.sessions.open_agent_channel(created.session_id)

        # Complete turn 1 and persist checkpoint
        await sess.send(
            TranscriptFinal(
                agent_id="interview",
                session_id=created.session_id,
                seq=2,
                turn_id="t-1",
                text="first answer",
            )
        )
        async for ev in sess.events():
            if isinstance(ev, Speak) and ev.final:
                if ev.checkpoint:
                    await gw.store.set_checkpoint(created.session_id, ev.checkpoint)
                break

        # Force drop the agent socket mid-session
        assert sdk._ws is not None
        await sdk._ws.close()

        # Session receives `agent_disconnected` event
        disc_ev = await asyncio.wait_for(sess.events().__anext__(), timeout=2.0)
        assert isinstance(disc_ev, ErrorEvent)
        assert disc_ev.code == "agent_disconnected"

        # SDK automatically reconnects within 3s and receives resumed checkpoint
        assert await sess.wait_reconnected(timeout_s=3.0) is True
        await asyncio.sleep(0.1)
        assert len(resumed_checkpoints) == 1
        assert resumed_checkpoints[0] == {"step": 2, "last_text": "first answer"}

        await sess.close()
        await sdk.close()
        await t_sdk


@pytest.mark.asyncio
async def test_ws_heartbeat_evicts_dead_connection_allowing_restart() -> None:
    """If an agent stops responding to heartbeat pings, gateway clears it so restart gets in."""
    async with (
        _running_gateway(
            bridge_cfg=BridgeConfig(
                mode="websocket",
                heartbeat_interval_s=0.15,
                heartbeat_timeout_s=0.35,
            )
        ) as (_app, _http_url, ws_url),
        websockets.connect(
            ws_url,
            additional_headers={"Authorization": "Bearer key-interview"},
            ping_interval=None,
        ) as silent_ws,
    ):
        await silent_ws.send(
            AgentHello(agent_id="interview", instance_id="hung-1", v=1).model_dump_json()
        )
        ready = parse_control_message(await silent_ws.recv())
        assert ready.type == "agent.ready"

        # Wait past heartbeat_timeout_s so gateway evicts hung-1
        await asyncio.sleep(0.55)

        # Restarted instance can now connect cleanly
        sdk = AgentClient(
            gateway_url=ws_url,
            api_key="key-interview",
            handler=InterviewPanelAgent(),
        )
        t = asyncio.create_task(sdk.run_forever())
        assert await sdk.wait_connected(timeout_s=2.0)
        await sdk.close()
        await t
