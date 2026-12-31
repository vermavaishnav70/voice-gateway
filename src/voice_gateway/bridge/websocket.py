"""WebSocket AgentBridge (Gate 4): inbound `wss://` agent connections & failure rules."""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger

from voice_gateway.bridge.auth import (
    USER_KEY_AGENT_WILDCARD,
    AgentKeyManager,
    validate_agent_id,
)
from voice_gateway.bridge.base import AgentUnavailable
from voice_gateway.config import BridgeConfig
from voice_gateway.contract.control import (
    MAX_CONTROL_MESSAGE_LENGTH,
    SUPPORTED_PROTOCOL_VERSIONS,
    AgentHello,
    AgentReady,
    AgentRejected,
    HeartbeatPing,
    HeartbeatPong,
    parse_control_message,
)
from voice_gateway.contract.events import (
    MAX_ID_LENGTH,
    MAX_MESSAGE_LENGTH,
    RESERVED_GATEWAY_ERROR_CODES,
    AgentToGateway,
    ErrorEvent,
    GatewayToAgent,
    SequenceGenerator,
    SessionStarted,
    Speak,
    parse_agent_event,
)
from voice_gateway.session.store import SessionStore

DEFAULT_MAX_WS_FRAME_BYTES = 262_144  # 256 KiB
_MAX_SEEN_EVENT_IDS = 1024
_SEND_TIMEOUT_S = 5.0
_CLOSE_TIMEOUT_S = 2.0


def _is_non_terminal_agent_event(item: AgentToGateway | None) -> bool:
    return isinstance(item, Speak) and not item.final


def _put_nonblocking(
    queue: asyncio.Queue[AgentToGateway | None],
    item: AgentToGateway | None,
) -> bool:
    """Enqueue without blocking. If full, evicts oldest non-terminal item (or oldest item).

    Returns True if an older item was evicted to make room.
    """
    try:
        queue.put_nowait(item)
        return False
    except asyncio.QueueFull:
        pass

    buffered: list[AgentToGateway | None] = []
    while True:
        try:
            buffered.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            break

    if item is None and any(existing is None for existing in buffered):
        for existing in buffered:
            queue.put_nowait(existing)
        return False

    evict_idx: int | None = None
    for idx, existing in enumerate(buffered):
        if _is_non_terminal_agent_event(existing):
            evict_idx = idx
            break
    if evict_idx is not None:
        del buffered[evict_idx]
    elif buffered:
        buffered.pop(0)

    for existing in buffered:
        queue.put_nowait(existing)
    queue.put_nowait(item)
    return True


class WebSocketAgentSession:
    """Per-session channel multiplexed onto an agent's WebSocket connection."""

    def __init__(
        self,
        *,
        bridge: WebSocketBridge,
        agent_id: str,
        session_id: str,
        route_key: str | None = None,
        queue_maxsize: int = 64,
    ) -> None:
        self._bridge = bridge
        self.agent_id = agent_id
        self.route_key = route_key or agent_id
        self.session_id = session_id
        self._queue: asyncio.Queue[AgentToGateway | None] = asyncio.Queue(maxsize=queue_maxsize)
        self._reconnected_event = asyncio.Event()
        self._reconnected_event.set()
        self._connected = True
        self._closed = False

        self._out_seq = SequenceGenerator(start=0)
        self._in_synthetic_seq = SequenceGenerator(start=0)
        self._last_agent_seq = 0
        self._seen_event_ids: OrderedDict[str, None] = OrderedDict()
        self.dropped_events = 0

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed

    @property
    def last_agent_seq(self) -> int:
        return self._last_agent_seq

    def next_outbound_seq(self) -> int:
        return self._out_seq.next()

    def _next_synthetic_inbound_seq(self) -> int:
        self._in_synthetic_seq.advance_to(self._last_agent_seq)
        return self._in_synthetic_seq.next()

    def validate_inbound(self, event: AgentToGateway) -> str | None:
        """Validate per-session monotonic seq and event_id uniqueness from remote agent."""
        if event.event_id in self._seen_event_ids:
            return f"Duplicate event_id '{event.event_id}'"
        if event.seq <= self._last_agent_seq:
            return (
                f"Non-monotonic seq {event.seq} for session '{self.session_id}' "
                f"(last={self._last_agent_seq})"
            )
        self._seen_event_ids[event.event_id] = None
        while len(self._seen_event_ids) > _MAX_SEEN_EVENT_IDS:
            self._seen_event_ids.popitem(last=False)
        self._last_agent_seq = event.seq
        self._in_synthetic_seq.advance_to(event.seq)
        return None

    async def send(self, event: GatewayToAgent) -> None:
        if self._closed:
            return
        if event.seq <= self._out_seq.current:
            event = event.model_copy(update={"seq": self._out_seq.next()})
        else:
            self._out_seq.advance_to(event.seq)
        await self._bridge._send_to_route(self.route_key, event.model_dump(mode="json"))

    async def deliver_from_agent(self, event: AgentToGateway) -> None:
        if self._closed:
            return
        if _put_nonblocking(self._queue, event):
            self.dropped_events += 1
            logger.warning(
                f"WebSocketAgentSession({self.session_id}): queue full, evicted oldest "
                f"event (total dropped={self.dropped_events})"
            )

    async def mark_disconnected(self) -> None:
        if self._closed:
            return
        self._connected = False
        self._reconnected_event.clear()
        disc_event = ErrorEvent(
            agent_id=self.agent_id,
            session_id=self.session_id,
            seq=self._next_synthetic_inbound_seq(),
            code="agent_disconnected",
            message="Agent WebSocket disconnected mid-session",
            retryable=True,
        )
        if _put_nonblocking(self._queue, disc_event):
            self.dropped_events += 1
            logger.warning(
                f"WebSocketAgentSession({self.session_id}): queue full on disconnect, "
                f"evicted oldest event for agent_disconnected (dropped={self.dropped_events})"
            )

    def mark_reconnected(self) -> None:
        if self._closed:
            return
        self._connected = True
        # Reset inbound agent seq check so a restarted remote process can resume from seq=1
        self._last_agent_seq = 0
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
        self._bridge._unregister_session(self.route_key, self.session_id, self)
        _put_nonblocking(self._queue, None)


@dataclass
class _AgentConnection:
    agent_id: str
    instance_id: str
    protocol_version: int
    websocket: WebSocket
    route_key: str = ""
    owner_id: str | None = None
    key_id: str | None = None
    last_pong_at: float = field(default_factory=time.monotonic)
    pending_ping_nonces: deque[str] = field(default_factory=lambda: deque(maxlen=4))
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    heartbeat_task: asyncio.Task[None] | None = None
    closed: bool = False
    disconnect_notified: bool = False

    def __post_init__(self) -> None:
        if not self.route_key:
            self.route_key = self.agent_id


class WebSocketBridge:
    """Manages inbound agent WebSocket connections, heartbeats, isolation, and reconnects."""

    def __init__(
        self,
        *,
        key_manager: AgentKeyManager,
        store: SessionStore,
        config: BridgeConfig,
        max_frame_bytes: int = DEFAULT_MAX_WS_FRAME_BYTES,
    ) -> None:
        self._key_manager = key_manager
        self._keys = key_manager
        self._store = store
        self._cfg = config
        self._max_frame_bytes = max_frame_bytes
        self._connections: dict[str, _AgentConnection] = {}
        # agent_id -> {session_id -> WebSocketAgentSession}
        self._sessions: dict[str, dict[str, WebSocketAgentSession]] = {}
        # session_id -> owning agent_id (for strict cross-session isolation checks)
        self._session_owners: dict[str, str] = {}
        # Per-agent registration/eviction lock to prevent TOCTOU duplicate connections
        self._agent_locks: dict[str, asyncio.Lock] = {}

    @staticmethod
    def _route_key(agent_id: str, owner_id: str | None = None) -> str:
        if owner_id:
            return f"{owner_id}/{agent_id}"
        return agent_id

    def _resolve_route_key(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        include_global: bool = True,
    ) -> str | None:
        if owner_id:
            scoped = self._route_key(agent_id, owner_id)
            conn = self._connections.get(scoped)
            if conn is not None and not conn.closed:
                return scoped
        if include_global or owner_id is None:
            conn = self._connections.get(agent_id)
            if conn is not None and not conn.closed:
                return agent_id
        return None

    def _get_agent_lock(self, route_key: str) -> asyncio.Lock:
        lock = self._agent_locks.get(route_key)
        if lock is None:
            lock = asyncio.Lock()
            self._agent_locks[route_key] = lock
        return lock

    def has_agent(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
        include_global: bool | None = None,
    ) -> bool:
        del allow_inprocess
        effective_global = include_global_ws if include_global is None else include_global
        return (
            self._resolve_route_key(
                agent_id,
                owner_id=owner_id,
                include_global=effective_global,
            )
            is not None
        )

    def list_agents(
        self,
        *,
        owner_id: str | None = None,
        include_inprocess: bool = True,
        include_global_ws: bool = True,
        include_global: bool | None = None,
    ) -> list[dict[str, Any]]:
        del include_inprocess
        effective_global = include_global_ws if include_global is None else include_global
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        # User's own private WS agents come first so they shadow global agents of the same name.
        if owner_id:
            for conn in self._connections.values():
                if conn.closed or conn.owner_id != owner_id:
                    continue
                seen_ids.add(conn.agent_id)
                results.append(
                    {
                        "agent_id": conn.agent_id,
                        "instance_id": conn.instance_id,
                        "transport": "websocket",
                        "connected": True,
                        "private": True,
                        "active_sessions": len(self._sessions.get(conn.route_key, {})),
                    }
                )
        if effective_global or owner_id is None:
            for conn in self._connections.values():
                if conn.closed or conn.owner_id is not None or conn.agent_id in seen_ids:
                    continue
                results.append(
                    {
                        "agent_id": conn.agent_id,
                        "instance_id": conn.instance_id,
                        "transport": "websocket",
                        "connected": True,
                        "private": False,
                        "active_sessions": len(self._sessions.get(conn.route_key, {})),
                    }
                )
        return results

    async def open_session(
        self,
        *,
        agent_id: str,
        session_id: str,
        resumed: bool = False,
        agent_config: dict[str, Any] | None = None,
        checkpoint: dict[str, Any] | None = None,
        owner_id: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
        include_global: bool | None = None,
    ) -> WebSocketAgentSession:
        del allow_inprocess
        effective_global = include_global_ws if include_global is None else include_global
        route_key = self._resolve_route_key(
            agent_id,
            owner_id=owner_id,
            include_global=effective_global,
        )
        if route_key is None:
            raise AgentUnavailable(agent_id, "No remote agent WebSocket connected")

        # Cleanly close any existing session using the same session_id before replacing it
        existing_owner = self._session_owners.get(session_id)
        if existing_owner is not None:
            existing_sess = self._sessions.get(existing_owner, {}).get(session_id)
            if existing_sess is not None:
                logger.warning(
                    f"Replacing existing WebSocketAgentSession '{session_id}' "
                    f"(previous owner='{existing_owner}', new owner='{route_key}')"
                )
                await existing_sess.close(reason="replaced")

        session = WebSocketAgentSession(
            bridge=self,
            agent_id=agent_id,
            route_key=route_key,
            session_id=session_id,
            queue_maxsize=self._cfg.session_queue_maxsize,
        )
        self._sessions.setdefault(route_key, {})[session_id] = session
        self._session_owners[session_id] = route_key

        try:
            await session.send(
                SessionStarted(
                    agent_id=agent_id,
                    session_id=session_id,
                    seq=session.next_outbound_seq(),
                    resumed=resumed,
                    agent_config=agent_config or {},
                    checkpoint=checkpoint,
                )
            )
        except Exception:
            self._unregister_session(route_key, session_id, session)
            await session.close(reason="open_failed")
            raise
        return session

    def _unregister_session(
        self,
        route_key: str,
        session_id: str,
        session: WebSocketAgentSession | None = None,
    ) -> None:
        agent_map = self._sessions.get(route_key)
        if agent_map is not None:
            current = agent_map.get(session_id)
            if session is None or current is session:
                agent_map.pop(session_id, None)
                if not agent_map:
                    self._sessions.pop(route_key, None)
                if self._session_owners.get(session_id) == route_key:
                    self._session_owners.pop(session_id, None)
        elif session is None and self._session_owners.get(session_id) == route_key:
            self._session_owners.pop(session_id, None)

    async def _close_ws_safely(
        self,
        conn: _AgentConnection,
        *,
        code: int,
        reason: str,
        timeout_s: float = _CLOSE_TIMEOUT_S,
    ) -> None:
        acquired = False
        try:
            await asyncio.wait_for(conn.send_lock.acquire(), timeout=timeout_s)
            acquired = True
        except TimeoutError:
            pass
        try:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    conn.websocket.close(code=code, reason=reason),
                    timeout=timeout_s,
                )
        finally:
            if acquired:
                conn.send_lock.release()

    async def _evict_connection(
        self,
        conn: _AgentConnection,
        *,
        code: int = 4008,
        reason: str = "Connection closed",
        notify_sessions: bool = True,
        close_timeout_s: float = _CLOSE_TIMEOUT_S,
    ) -> None:
        conn.closed = True
        if (
            conn.heartbeat_task is not None
            and not conn.heartbeat_task.done()
            and asyncio.current_task() is not conn.heartbeat_task
        ):
            conn.heartbeat_task.cancel()

        removed = False
        if self._connections.get(conn.route_key) is conn:
            self._connections.pop(conn.route_key, None)
            removed = True

        if notify_sessions and removed and not conn.disconnect_notified:
            conn.disconnect_notified = True
            for sess in list(self._sessions.get(conn.route_key, {}).values()):
                await sess.mark_disconnected()

        await self._close_ws_safely(conn, code=code, reason=reason, timeout_s=close_timeout_s)

    async def disconnect_by_key_id(
        self,
        key_id: str,
        code: int = 4401,
        reason: str = "key_revoked",
    ) -> int:
        """Actively disconnect any live WS agent authenticated with `key_id`."""
        matches = [
            conn
            for conn in list(self._connections.values())
            if not conn.closed and conn.key_id == key_id
        ]
        for conn in matches:
            logger.info(
                f"Disconnecting agent '{conn.agent_id}' ({conn.instance_id}) "
                f"due to key '{key_id}' ({reason})"
            )
            await self._evict_connection(conn, code=code, reason=reason)
        return len(matches)

    async def disconnect_agent(
        self,
        agent_id: str,
        code: int = 4401,
        reason: str = "key_revoked",
    ) -> bool:
        """Actively disconnect the live WS connection for `agent_id`, if any."""
        conn = self._connections.get(agent_id)
        if conn is None or conn.closed:
            return False
        logger.info(f"Disconnecting agent '{agent_id}' ({conn.instance_id}): {reason}")
        await self._evict_connection(conn, code=code, reason=reason)
        return True

    async def shutdown(self) -> None:
        """Cancel all heartbeat tasks and close all active agent WS connections cleanly."""
        conns = list(self._connections.values())
        if not conns:
            return
        await asyncio.gather(
            *(
                self._evict_connection(
                    conn,
                    code=1001,
                    reason="Going Away",
                    notify_sessions=True,
                    close_timeout_s=_CLOSE_TIMEOUT_S,
                )
                for conn in conns
            ),
            return_exceptions=True,
        )
        hb_tasks = [
            conn.heartbeat_task
            for conn in conns
            if conn.heartbeat_task is not None and not conn.heartbeat_task.done()
        ]
        for task in hb_tasks:
            task.cancel()
        if hb_tasks:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    asyncio.gather(*hb_tasks, return_exceptions=True),
                    timeout=_CLOSE_TIMEOUT_S,
                )

    async def _send_raw(self, conn: _AgentConnection, payload: dict[str, Any]) -> None:
        if conn.closed:
            raise AgentUnavailable(conn.agent_id, "Agent connection is closed")
        send_err: Exception | None = None
        try:
            async with conn.send_lock:
                if conn.closed:
                    raise AgentUnavailable(conn.agent_id, "Agent connection is closed")
                await asyncio.wait_for(
                    conn.websocket.send_text(json.dumps(payload)),
                    timeout=_SEND_TIMEOUT_S,
                )
        except AgentUnavailable:
            raise
        except Exception as exc:
            conn.closed = True
            send_err = exc

        if send_err is not None:
            await self._evict_connection(conn, code=1011, reason="Transport send failed")
            raise AgentUnavailable(
                conn.agent_id, f"WebSocket send failed: {send_err}"
            ) from send_err

    async def _send_to_route(self, route_key: str, payload: dict[str, Any]) -> None:
        conn = self._connections.get(route_key)
        if conn is None or conn.closed:
            raise AgentUnavailable(route_key, "Agent connection is offline")
        await self._send_raw(conn, payload)

    async def _send_to_agent(self, agent_id: str, payload: dict[str, Any]) -> None:
        await self._send_to_route(agent_id, payload)

    async def _send_error(
        self,
        conn: _AgentConnection,
        *,
        session_id: str,
        code: str,
        message: str,
        err_seq: SequenceGenerator,
    ) -> None:
        safe_sid = (
            session_id
            if isinstance(session_id, str)
            and session_id.strip()
            and len(session_id) <= MAX_ID_LENGTH
            else "unknown"
        )
        target_session = self._sessions.get(conn.route_key, {}).get(safe_sid)
        seq = target_session.next_outbound_seq() if target_session is not None else err_seq.next()
        await self._send_raw(
            conn,
            ErrorEvent(
                agent_id=conn.agent_id,
                session_id=safe_sid,
                seq=seq,
                code=code,
                message=message[:MAX_MESSAGE_LENGTH],
                retryable=False,
            ).model_dump(mode="json"),
        )

    async def _safe_reject(
        self,
        websocket: WebSocket,
        rej: AgentRejected,
        *,
        code: int,
        reason: str,
    ) -> None:
        with contextlib.suppress(WebSocketDisconnect, RuntimeError, Exception):
            await asyncio.wait_for(websocket.send_text(rej.model_dump_json()), timeout=2.0)
        with contextlib.suppress(WebSocketDisconnect, RuntimeError, Exception):
            await asyncio.wait_for(websocket.close(code=code, reason=reason), timeout=2.0)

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
                    await self._evict_connection(conn, code=4008, reason="Heartbeat timeout")
                    return
                nonce = secrets.token_hex(4)
                conn.pending_ping_nonces.append(nonce)
                ping = HeartbeatPing(nonce=nonce)
                try:
                    await self._send_raw(conn, ping.model_dump(mode="json"))
                except Exception as exc:
                    logger.warning(
                        f"Heartbeat ping send failed for agent '{conn.agent_id}' "
                        f"({conn.instance_id}): {exc}; evicting dead connection"
                    )
                    await self._evict_connection(conn, code=4008, reason="Heartbeat send failed")
                    return
        except asyncio.CancelledError:
            return

    async def _resume_existing_sessions(self, conn: _AgentConnection) -> None:
        """Resume any sessions waiting for this `route_key` to reconnect."""
        waiting = list(self._sessions.get(conn.route_key, {}).values())
        for session in waiting:
            if conn.closed:
                break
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
                        seq=session.next_outbound_seq(),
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

    async def _authenticate_ws(
        self, auth_header: str | None
    ) -> tuple[str | None, str | None, str | None]:
        """Return `(bound_agent_id, key_id, owner_scope)` for an inbound `/ws/agent` token."""
        verify_rec = getattr(self._key_manager, "verify_bearer_record_async", None)
        if verify_rec is not None:
            rec = await verify_rec(auth_header, required_scope="agent_ws")
            if rec is None:
                return None, None, None
            raw_owner = getattr(rec, "owner_id", None)
            owner_scope = f"user:{raw_owner}" if raw_owner else None
            return rec.agent_id, getattr(rec, "key_id", None), owner_scope

        verify_async = getattr(self._key_manager, "verify_bearer_async", None)
        if verify_async is not None:
            return await verify_async(auth_header), None, None
        return self._key_manager.verify_bearer(auth_header), None, None

    async def handle_websocket(self, websocket: WebSocket) -> None:
        """FastAPI WebSocket handler for `/ws/agent`."""
        auth_header = websocket.headers.get("authorization")
        bound_agent_id, bound_key_id, bound_owner_id = await self._authenticate_ws(auth_header)
        if bound_agent_id is None:
            with contextlib.suppress(WebSocketDisconnect, RuntimeError, Exception):
                await websocket.close(code=4401, reason="Invalid or revoked bearer token")
            return

        await websocket.accept()

        # 1. Expect `agent.hello` handshake first
        try:
            msg = await asyncio.wait_for(websocket.receive(), timeout=10.0)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            rej = AgentRejected(
                code="invalid_hello",
                message=f"Expected agent.hello handshake: {exc}"[:MAX_CONTROL_MESSAGE_LENGTH],
            )
            await self._safe_reject(websocket, rej, code=4400, reason="Invalid handshake")
            return

        if msg.get("type") == "websocket.disconnect":
            return

        if msg.get("bytes") is not None:
            rej = AgentRejected(
                code="invalid_hello",
                message="Expected UTF-8 JSON text for agent.hello handshake, got binary frame",
            )
            await self._safe_reject(websocket, rej, code=4400, reason="Binary frame not supported")
            return

        raw_hello = msg.get("text")
        if not isinstance(raw_hello, str):
            rej = AgentRejected(
                code="invalid_hello",
                message="Expected text agent.hello handshake",
            )
            await self._safe_reject(websocket, rej, code=4400, reason="Invalid handshake")
            return

        if len(raw_hello.encode("utf-8")) > self._max_frame_bytes:
            rej = AgentRejected(
                code="invalid_hello",
                message=f"Handshake frame exceeds maximum size ({self._max_frame_bytes} bytes)",
            )
            await self._safe_reject(websocket, rej, code=1009, reason="Frame too large")
            return

        try:
            hello = parse_control_message(raw_hello)
        except Exception as exc:
            rej = AgentRejected(
                code="invalid_hello",
                message=f"Expected agent.hello handshake: {exc}"[:MAX_CONTROL_MESSAGE_LENGTH],
            )
            await self._safe_reject(websocket, rej, code=4400, reason="Invalid handshake")
            return

        if not isinstance(hello, AgentHello):
            rej = AgentRejected(
                code="invalid_hello",
                message=f"Expected agent.hello, got {hello.type}",
            )
            await self._safe_reject(websocket, rej, code=4400, reason="Expected agent.hello")
            return

        if bound_agent_id == USER_KEY_AGENT_WILDCARD:
            try:
                resolved_agent_id = validate_agent_id(hello.agent_id)
            except ValueError as exc:
                rej = AgentRejected(
                    code="invalid_hello",
                    message=str(exc)[:MAX_CONTROL_MESSAGE_LENGTH],
                )
                await self._safe_reject(websocket, rej, code=4400, reason="Invalid agent_id")
                return
        elif hello.agent_id != bound_agent_id:
            rej = AgentRejected(
                code="agent_id_mismatch",
                message=(
                    f"Bearer token is bound to agent_id='{bound_agent_id}', not '{hello.agent_id}'"
                ),
            )
            await self._safe_reject(websocket, rej, code=4403, reason="Agent ID mismatch")
            return
        else:
            resolved_agent_id = bound_agent_id

        route_key = self._route_key(resolved_agent_id, bound_owner_id)

        if hello.v not in SUPPORTED_PROTOCOL_VERSIONS:
            rej = AgentRejected(
                code="unsupported_version",
                message=(
                    f"Unsupported protocol version v={hello.v}. "
                    f"Supported: {sorted(SUPPORTED_PROTOCOL_VERSIONS)}"
                ),
            )
            await self._safe_reject(
                websocket, rej, code=4400, reason="Unsupported protocol version"
            )
            return

        # 2. Enforce 1 active connection per route_key under per-route lock, swapping atomically
        stale_to_close: _AgentConnection | None = None
        duplicate_rej: AgentRejected | None = None
        conn: _AgentConnection | None = None
        async with self._get_agent_lock(route_key):
            existing = self._connections.get(route_key)
            if existing is not None and not existing.closed:
                if (time.monotonic() - existing.last_pong_at) > self._cfg.heartbeat_timeout_s:
                    logger.warning(f"Evicting stale connection for '{route_key}' on new hello")
                    existing.closed = True
                    if existing.heartbeat_task is not None and not existing.heartbeat_task.done():
                        existing.heartbeat_task.cancel()
                    stale_to_close = existing
                else:
                    duplicate_rej = AgentRejected(
                        code="already_connected",
                        message=(
                            f"An active instance ('{existing.instance_id}') is already connected "
                            f"for agent_id='{resolved_agent_id}'"
                        ),
                    )
            if duplicate_rej is None:
                conn = _AgentConnection(
                    agent_id=resolved_agent_id,
                    route_key=route_key,
                    owner_id=bound_owner_id,
                    instance_id=hello.instance_id,
                    protocol_version=hello.v,
                    websocket=websocket,
                    key_id=bound_key_id,
                )
                self._connections[route_key] = conn

        if duplicate_rej is not None:
            await self._safe_reject(
                websocket, duplicate_rej, code=4409, reason="Duplicate agent connection"
            )
            return

        assert conn is not None

        if stale_to_close is not None:
            for sess in list(self._sessions.get(route_key, {}).values()):
                if sess.is_connected:
                    await sess.mark_disconnected()
            await self._close_ws_safely(
                stale_to_close, code=4008, reason="Stale connection evicted"
            )

        err_seq = SequenceGenerator()
        try:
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

            while not conn.closed:
                ws_msg = await websocket.receive()
                if ws_msg.get("type") == "websocket.disconnect":
                    raise WebSocketDisconnect(code=int(ws_msg.get("code", 1000)))

                if ws_msg.get("bytes") is not None:
                    logger.warning(f"Rejecting binary WebSocket frame from agent '{conn.agent_id}'")
                    await self._send_error(
                        conn,
                        session_id="unknown",
                        code="invalid_event",
                        message="Binary WebSocket frames are not supported; expected UTF-8 JSON",
                        err_seq=err_seq,
                    )
                    continue

                raw_text = ws_msg.get("text")
                if not isinstance(raw_text, str):
                    continue

                if len(raw_text.encode("utf-8")) > self._max_frame_bytes:
                    logger.warning(
                        f"Rejecting oversized frame from agent '{conn.agent_id}' "
                        f"(limit={self._max_frame_bytes} bytes)"
                    )
                    await self._send_error(
                        conn,
                        session_id="unknown",
                        code="invalid_event",
                        message=(
                            f"Frame exceeds maximum allowed size ({self._max_frame_bytes} bytes)"
                        ),
                        err_seq=err_seq,
                    )
                    continue

                try:
                    payload = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    logger.warning(f"Malformed JSON from agent '{conn.agent_id}': {exc}")
                    await self._send_error(
                        conn,
                        session_id="unknown",
                        code="invalid_event",
                        message=f"Malformed JSON payload: {exc}",
                        err_seq=err_seq,
                    )
                    continue

                if not isinstance(payload, dict):
                    logger.warning(
                        f"Non-object JSON payload ({type(payload).__name__}) from agent "
                        f"'{conn.agent_id}'"
                    )
                    await self._send_error(
                        conn,
                        session_id="unknown",
                        code="invalid_event",
                        message=f"Expected JSON object payload, got {type(payload).__name__}",
                        err_seq=err_seq,
                    )
                    continue

                msg_type = payload.get("type")
                if msg_type == "heartbeat.pong":
                    try:
                        pong = parse_control_message(payload)
                    except Exception as exc:
                        logger.warning(
                            f"Malformed heartbeat.pong from agent '{conn.agent_id}': {exc}"
                        )
                        await self._send_error(
                            conn,
                            session_id="unknown",
                            code="invalid_event",
                            message=f"Invalid heartbeat.pong: {exc}",
                            err_seq=err_seq,
                        )
                        continue
                    if isinstance(pong, HeartbeatPong):
                        if pong.nonce in conn.pending_ping_nonces:
                            while conn.pending_ping_nonces:
                                popped = conn.pending_ping_nonces.popleft()
                                if popped == pong.nonce:
                                    break
                            conn.last_pong_at = time.monotonic()
                        else:
                            logger.warning(
                                f"Ignoring heartbeat.pong with unexpected nonce from agent "
                                f"'{conn.agent_id}'"
                            )
                    continue

                if msg_type == "heartbeat.ping":
                    try:
                        ping = parse_control_message(payload)
                    except Exception as exc:
                        logger.warning(
                            f"Malformed heartbeat.ping from agent '{conn.agent_id}': {exc}"
                        )
                        await self._send_error(
                            conn,
                            session_id="unknown",
                            code="invalid_event",
                            message=f"Invalid heartbeat.ping: {exc}",
                            err_seq=err_seq,
                        )
                        continue
                    if isinstance(ping, HeartbeatPing):
                        await self._send_raw(
                            conn,
                            HeartbeatPong(nonce=ping.nonce).model_dump(mode="json"),
                        )
                    continue

                try:
                    event = parse_agent_event(payload)
                except Exception as exc:
                    logger.warning(f"Invalid event from agent '{conn.agent_id}': {exc}")
                    await self._send_error(
                        conn,
                        session_id=str(payload.get("session_id", "unknown")),
                        code="invalid_event",
                        message=str(exc),
                        err_seq=err_seq,
                    )
                    continue

                # Reject spoofed gateway-internal error codes sent over the wire
                if isinstance(event, ErrorEvent) and event.code in RESERVED_GATEWAY_ERROR_CODES:
                    logger.warning(
                        f"Rejected reserved error code '{event.code}' from agent '{conn.agent_id}'"
                    )
                    await self._send_error(
                        conn,
                        session_id=event.session_id,
                        code="invalid_event",
                        message=f"Error code '{event.code}' is reserved for gateway internal use",
                        err_seq=err_seq,
                    )
                    continue

                # Strict isolation: agent may only emit events for its own active sessions
                owner = self._session_owners.get(event.session_id)
                if event.agent_id != conn.agent_id or owner != conn.route_key:
                    logger.warning(
                        f"Isolation violation: agent '{conn.route_key}' attempted to send "
                        f"'{event.type}' for session '{event.session_id}' (owner='{owner}')"
                    )
                    await self._send_error(
                        conn,
                        session_id=event.session_id,
                        code="forbidden_session",
                        message="Agent is not authorized to send events for this session",
                        err_seq=err_seq,
                    )
                    continue

                target_session = self._sessions.get(conn.route_key, {}).get(event.session_id)
                if target_session is not None:
                    validation_err = target_session.validate_inbound(event)
                    if validation_err is not None:
                        logger.warning(
                            f"Rejected out-of-order/duplicate event from agent "
                            f"'{conn.route_key}': {validation_err}"
                        )
                        await self._send_error(
                            conn,
                            session_id=event.session_id,
                            code="invalid_event",
                            message=validation_err,
                            err_seq=err_seq,
                        )
                        continue
                    await target_session.deliver_from_agent(event)
        except WebSocketDisconnect:
            logger.warning(f"Agent disconnected: agent_id={conn.route_key}")
        except AgentUnavailable:
            logger.warning(f"Agent connection closed during send: agent_id={conn.route_key}")
        except Exception as exc:
            logger.warning(f"Agent WebSocket error ({conn.route_key}): {exc}")
        finally:
            conn.closed = True
            if conn.heartbeat_task is not None and not conn.heartbeat_task.done():
                conn.heartbeat_task.cancel()
            if self._connections.get(conn.route_key) is conn:
                self._connections.pop(conn.route_key, None)
                if not conn.disconnect_notified:
                    conn.disconnect_notified = True
                    # Notify active sessions so they cancel in-flight turn & wait up to 10s
                    for sess in list(self._sessions.get(conn.route_key, {}).values()):
                        await sess.mark_disconnected()
