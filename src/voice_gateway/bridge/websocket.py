"""WebSocket AgentBridge (Gate 4): inbound `wss://` agent connections & failure rules."""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger

from voice_gateway.bridge.auth import AgentKeyManager
from voice_gateway.bridge.base import AgentUnavailable
from voice_gateway.config import BridgeConfig
from voice_gateway.contract.control import (
    SUPPORTED_PROTOCOL_VERSIONS,
    AgentHello,
    AgentReady,
    AgentRejected,
    HeartbeatPing,
    HeartbeatPong,
    parse_control_message,
)
from voice_gateway.contract.events import (
    AgentToGateway,
    ErrorEvent,
    GatewayToAgent,
    SequenceGenerator,
    SessionStarted,
    parse_agent_event,
)
from voice_gateway.session.store import SessionStore


class WebSocketAgentSession:
    """Per-session channel multiplexed onto an agent's WebSocket connection."""

    def __init__(
        self,
        *,
        bridge: WebSocketBridge,
        agent_id: str,
        session_id: str,
        queue_maxsize: int = 64,
    ) -> None:
        self._bridge = bridge
        self.agent_id = agent_id
        self.session_id = session_id
        self._queue: asyncio.Queue[AgentToGateway | None] = asyncio.Queue(maxsize=queue_maxsize)
        self._reconnected_event = asyncio.Event()
        self._reconnected_event.set()
        self._connected = True
        self._closed = False

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed

    async def send(self, event: GatewayToAgent) -> None:
        if self._closed:
            return
        await self._bridge._send_to_agent(self.agent_id, event.model_dump(mode="json"))

    async def deliver_from_agent(self, event: AgentToGateway) -> None:
        if self._closed:
            return
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            logger.warning(
                f"WebSocketAgentSession({self.session_id}): queue full, applying backpressure"
            )
            await self._queue.put(event)

    async def mark_disconnected(self) -> None:
        if self._closed:
            return
        self._connected = False
        self._reconnected_event.clear()
        await self.deliver_from_agent(
            ErrorEvent(
                agent_id=self.agent_id,
                session_id=self.session_id,
                seq=1,
                code="agent_disconnected",
                message="Agent WebSocket disconnected mid-session",
                retryable=True,
            )
        )

    def mark_reconnected(self) -> None:
        if self._closed:
            return
        self._connected = True
        self._reconnected_event.set()

    async def wait_reconnected(self, timeout_s: float) -> bool:
        if self._closed:
            return False
        if self._connected:
            return True
        try:
            await asyncio.wait_for(self._reconnected_event.wait(), timeout=timeout_s)
            return self._connected and not self._closed
        except TimeoutError:
            return False

    async def events(self) -> AsyncIterator[AgentToGateway]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item

    async def close(self, reason: str = "normal") -> None:
        if self._closed:
            return
        self._closed = True
        self._connected = False
        self._reconnected_event.set()
        self._bridge._unregister_session(self.agent_id, self.session_id)
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            await self._queue.put(None)


@dataclass
class _AgentConnection:
    agent_id: str
    instance_id: str
    protocol_version: int
    websocket: WebSocket
    last_pong_at: float = field(default_factory=time.monotonic)
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    heartbeat_task: asyncio.Task[None] | None = None
    closed: bool = False


class WebSocketBridge:
    """Manages inbound agent WebSocket connections, heartbeats, isolation, and reconnects."""

    def __init__(
        self,
        *,
        key_manager: AgentKeyManager,
        store: SessionStore,
        config: BridgeConfig,
    ) -> None:
        self._keys = key_manager
        self._store = store
        self._cfg = config
        self._connections: dict[str, _AgentConnection] = {}
        # agent_id -> {session_id -> WebSocketAgentSession}
        self._sessions: dict[str, dict[str, WebSocketAgentSession]] = {}
        # session_id -> owning agent_id (for strict cross-session isolation checks)
        self._session_owners: dict[str, str] = {}

    def has_agent(self, agent_id: str) -> bool:
        conn = self._connections.get(agent_id)
        return conn is not None and not conn.closed

    def list_agents(self) -> list[dict[str, Any]]:
        return [
            {
                "agent_id": conn.agent_id,
                "instance_id": conn.instance_id,
                "transport": "websocket",
                "connected": not conn.closed,
                "active_sessions": len(self._sessions.get(conn.agent_id, {})),
            }
            for conn in self._connections.values()
            if not conn.closed
        ]

    async def open_session(
        self,
        *,
        agent_id: str,
        session_id: str,
        resumed: bool = False,
        agent_config: dict[str, Any] | None = None,
        checkpoint: dict[str, Any] | None = None,
    ) -> WebSocketAgentSession:
        if not self.has_agent(agent_id):
            raise AgentUnavailable(agent_id, "No remote agent WebSocket connected")

        session = WebSocketAgentSession(
            bridge=self,
            agent_id=agent_id,
            session_id=session_id,
            queue_maxsize=self._cfg.session_queue_maxsize,
        )
        self._sessions.setdefault(agent_id, {})[session_id] = session
        self._session_owners[session_id] = agent_id

        await session.send(
            SessionStarted(
                agent_id=agent_id,
                session_id=session_id,
                seq=1,
                resumed=resumed,
                agent_config=agent_config or {},
                checkpoint=checkpoint,
            )
        )
        return session

    def _unregister_session(self, agent_id: str, session_id: str) -> None:
        agent_map = self._sessions.get(agent_id)
        if agent_map is not None:
            agent_map.pop(session_id, None)
        if self._session_owners.get(session_id) == agent_id:
            self._session_owners.pop(session_id, None)

    async def _send_raw(self, conn: _AgentConnection, payload: dict[str, Any]) -> None:
        if conn.closed:
            return
        async with conn.send_lock:
            await conn.websocket.send_text(json.dumps(payload))

    async def _send_to_agent(self, agent_id: str, payload: dict[str, Any]) -> None:
        conn = self._connections.get(agent_id)
        if conn is None or conn.closed:
            raise AgentUnavailable(agent_id, "Agent connection is offline")
        await self._send_raw(conn, payload)

    async def _heartbeat_loop(self, conn: _AgentConnection) -> None:
        try:
            while not conn.closed:
                await asyncio.sleep(self._cfg.heartbeat_interval_s)
                if conn.closed:
                    return
                if (time.monotonic() - conn.last_pong_at) > self._cfg.heartbeat_timeout_s:
                    logger.warning(
                        f"Agent '{conn.agent_id}' ({conn.instance_id}) missed heartbeats; "
                        "evicting dead connection"
                    )
                    conn.closed = True
                    with contextlib.suppress(Exception):
                        await conn.websocket.close(code=4008, reason="Heartbeat timeout")
                    return
                ping = HeartbeatPing(nonce=secrets.token_hex(4))
                try:
                    await self._send_raw(conn, ping.model_dump(mode="json"))
                except Exception:
                    return
        except asyncio.CancelledError:
            return

    async def _resume_existing_sessions(self, conn: _AgentConnection) -> None:
        """Resume any sessions waiting for this `agent_id` to reconnect."""
        waiting = list(self._sessions.get(conn.agent_id, {}).values())
        for session in waiting:
            if session.is_connected:
                continue
            rec = await self._store.get(session.session_id)
            checkpoint = rec.agent_checkpoint if rec is not None else None
            agent_config = rec.agent_config if rec is not None else {}
            try:
                await self._send_raw(
                    conn,
                    SessionStarted(
                        agent_id=conn.agent_id,
                        session_id=session.session_id,
                        seq=1,
                        resumed=True,
                        agent_config=agent_config,
                        checkpoint=checkpoint,
                    ).model_dump(mode="json"),
                )
                session.mark_reconnected()
                logger.info(
                    f"Resumed session {session.session_id} on reconnected agent '{conn.agent_id}'"
                )
            except Exception as exc:
                logger.warning(f"Failed to resume session {session.session_id}: {exc}")

    async def handle_websocket(self, websocket: WebSocket) -> None:
        """FastAPI WebSocket handler for `/ws/agent`."""
        auth_header = websocket.headers.get("authorization")
        bound_agent_id = await self._keys.verify_bearer_async(auth_header)
        if bound_agent_id is None:
            await websocket.close(code=4401, reason="Invalid or revoked bearer token")
            return

        await websocket.accept()

        # 1. Expect `agent.hello` handshake first
        try:
            raw_hello = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
            hello = parse_control_message(raw_hello)
        except Exception as exc:
            rej = AgentRejected(
                code="invalid_hello",
                message=f"Expected agent.hello handshake: {exc}",
            )
            await websocket.send_text(rej.model_dump_json())
            await websocket.close(code=4400, reason="Invalid handshake")
            return

        if not isinstance(hello, AgentHello):
            rej = AgentRejected(
                code="invalid_hello",
                message=f"Expected agent.hello, got {hello.type}",
            )
            await websocket.send_text(rej.model_dump_json())
            await websocket.close(code=4400, reason="Expected agent.hello")
            return

        if hello.agent_id != bound_agent_id:
            rej = AgentRejected(
                code="agent_id_mismatch",
                message=(
                    f"Bearer token is bound to agent_id='{bound_agent_id}', not '{hello.agent_id}'"
                ),
            )
            await websocket.send_text(rej.model_dump_json())
            await websocket.close(code=4403, reason="Agent ID mismatch")
            return

        if hello.v not in SUPPORTED_PROTOCOL_VERSIONS:
            rej = AgentRejected(
                code="unsupported_version",
                message=(
                    f"Unsupported protocol version v={hello.v}. "
                    f"Supported: {sorted(SUPPORTED_PROTOCOL_VERSIONS)}"
                ),
            )
            await websocket.send_text(rej.model_dump_json())
            await websocket.close(code=4400, reason="Unsupported protocol version")
            return

        # 2. Enforce 1 active connection per agent_id (evict stale dead ones via heartbeat check)
        existing = self._connections.get(bound_agent_id)
        if existing is not None and not existing.closed:
            if (time.monotonic() - existing.last_pong_at) > self._cfg.heartbeat_timeout_s:
                logger.warning(f"Evicting stale connection for '{bound_agent_id}' on new hello")
                existing.closed = True
                if existing.heartbeat_task:
                    existing.heartbeat_task.cancel()
                with contextlib.suppress(Exception):
                    await existing.websocket.close(code=4008, reason="Stale connection evicted")
            else:
                rej = AgentRejected(
                    code="already_connected",
                    message=(
                        f"An active instance ('{existing.instance_id}') is already connected "
                        f"for agent_id='{bound_agent_id}'"
                    ),
                )
                await websocket.send_text(rej.model_dump_json())
                await websocket.close(code=4409, reason="Duplicate agent connection")
                return

        conn = _AgentConnection(
            agent_id=bound_agent_id,
            instance_id=hello.instance_id,
            protocol_version=hello.v,
            websocket=websocket,
        )
        self._connections[bound_agent_id] = conn

        ready = AgentReady(
            agent_id=conn.agent_id,
            instance_id=conn.instance_id,
            v=conn.protocol_version,
            heartbeat_interval_s=self._cfg.heartbeat_interval_s,
        )
        await self._send_raw(conn, ready.model_dump(mode="json"))
        logger.info(f"Agent connected: agent_id={conn.agent_id} instance_id={conn.instance_id}")

        conn.heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(conn),
            name=f"agent-hb-{conn.agent_id}",
        )

        # Resume any sessions waiting for reconnect
        await self._resume_existing_sessions(conn)

        err_seq = SequenceGenerator()
        try:
            while not conn.closed:
                raw_text = await websocket.receive_text()
                try:
                    payload = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue

                msg_type = payload.get("type")
                if msg_type == "heartbeat.pong":
                    _pong = parse_control_message(payload)
                    if isinstance(_pong, HeartbeatPong):
                        conn.last_pong_at = time.monotonic()
                    continue
                if msg_type == "heartbeat.ping":
                    ping = parse_control_message(payload)
                    if isinstance(ping, HeartbeatPing):
                        conn.last_pong_at = time.monotonic()
                        await self._send_raw(
                            conn,
                            HeartbeatPong(nonce=ping.nonce).model_dump(mode="json"),
                        )
                    continue

                try:
                    event = parse_agent_event(payload)
                except Exception as exc:
                    logger.warning(f"Invalid event from agent '{conn.agent_id}': {exc}")
                    await self._send_raw(
                        conn,
                        ErrorEvent(
                            agent_id=conn.agent_id,
                            session_id=str(payload.get("session_id", "unknown")),
                            seq=err_seq.next(),
                            code="invalid_event",
                            message=str(exc),
                            retryable=False,
                        ).model_dump(mode="json"),
                    )
                    continue

                # Strict isolation: agent may only emit events for its own active sessions
                owner = self._session_owners.get(event.session_id)
                if event.agent_id != conn.agent_id or owner != conn.agent_id:
                    logger.warning(
                        f"Isolation violation: agent '{conn.agent_id}' attempted to send "
                        f"'{event.type}' for session '{event.session_id}' (owner='{owner}')"
                    )
                    await self._send_raw(
                        conn,
                        ErrorEvent(
                            agent_id=conn.agent_id,
                            session_id=event.session_id,
                            seq=err_seq.next(),
                            code="forbidden_session",
                            message="Agent is not authorized to send events for this session",
                            retryable=False,
                        ).model_dump(mode="json"),
                    )
                    continue

                target_session = self._sessions.get(conn.agent_id, {}).get(event.session_id)
                if target_session is not None:
                    await target_session.deliver_from_agent(event)
        except WebSocketDisconnect:
            logger.warning(f"Agent disconnected: agent_id={conn.agent_id}")
        except Exception as exc:
            logger.warning(f"Agent WebSocket error ({conn.agent_id}): {exc}")
        finally:
            conn.closed = True
            if conn.heartbeat_task is not None and not conn.heartbeat_task.done():
                conn.heartbeat_task.cancel()
            if self._connections.get(conn.agent_id) is conn:
                self._connections.pop(conn.agent_id, None)
                # Notify active sessions so they cancel in-flight turn & wait up to 10s
                for sess in list(self._sessions.get(conn.agent_id, {}).values()):
                    await sess.mark_disconnected()
