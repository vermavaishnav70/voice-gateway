"""SessionManager: enforces limits, ownership, PC binding, pending-offer reaping, and lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger

from voice_gateway.bridge.base import AgentBridge, AgentSession, AgentUnavailable
from voice_gateway.config import GatewayConfig
from voice_gateway.session.access import (
    SessionAccessError,
    SessionAccessManager,
    SessionConflictError,
    SessionLimitError,
    SessionTokenClaims,
)
from voice_gateway.session.models import SessionRecord
from voice_gateway.session.store import SessionStore


@dataclass
class CreatedSession:
    session_id: str
    agent_id: str
    client_id: str
    session_token: str
    expires_at: int
    resumed: bool
    voice_mode: str = "cascade"


class SessionManager:
    """Coordinates SessionStore, SessionAccessManager, AgentBridge, and active pipeline tasks."""

    def __init__(
        self,
        *,
        bridge: AgentBridge,
        store: SessionStore,
        access: SessionAccessManager,
        config: GatewayConfig,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._bridge = bridge
        self._store = store
        self._access = access
        self._config = config
        self._clock = clock or time.monotonic
        self._lock = asyncio.Lock()
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._active_sessions: dict[str, AgentSession] = {}
        self._session_clients: dict[str, str] = {}
        self._pending_offers: dict[str, float] = {}
        self._session_pc_ids: dict[str, str] = {}
        self._pc_to_session: dict[str, str] = {}
        self._offering_sessions: set[str] = set()
        self._reaper_task: asyncio.Task[None] | None = None

    @property
    def active_session_count(self) -> int:
        return len(self._session_clients)

    def _check_limits(self, limit_key: str) -> None:
        limits = self._config.limits
        if len(self._session_clients) >= limits.max_concurrent_sessions:
            raise SessionLimitError(
                f"Gateway capacity reached ({limits.max_concurrent_sessions} concurrent sessions)"
            )
        client_count = sum(1 for cid in self._session_clients.values() if cid == limit_key)
        if client_count >= limits.max_sessions_per_client:
            raise SessionLimitError(
                f"Client session limit reached ({limits.max_sessions_per_client} max)"
            )

    def _bridge_has_agent(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> bool:
        params = inspect.signature(self._bridge.has_agent).parameters
        kwargs: dict[str, Any] = {}
        if "owner_id" in params:
            kwargs["owner_id"] = owner_id
        if "allow_inprocess" in params:
            kwargs["allow_inprocess"] = allow_inprocess
        if "include_global_ws" in params:
            kwargs["include_global_ws"] = include_global_ws
        elif "include_global" in params:
            kwargs["include_global"] = include_global_ws
        if "allow_inprocess" not in params and "owner_id" not in params and not allow_inprocess:
            return False
        return bool(self._bridge.has_agent(agent_id, **kwargs))

    async def _bridge_open_session(
        self,
        *,
        agent_id: str,
        session_id: str,
        resumed: bool,
        agent_config: dict[str, Any],
        checkpoint: dict[str, Any] | None,
        owner_id: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> AgentSession:
        params = inspect.signature(self._bridge.open_session).parameters
        kwargs: dict[str, Any] = {}
        if "owner_id" in params:
            kwargs["owner_id"] = owner_id
        if "allow_inprocess" in params:
            kwargs["allow_inprocess"] = allow_inprocess
        if "include_global_ws" in params:
            kwargs["include_global_ws"] = include_global_ws
        elif "include_global" in params:
            kwargs["include_global"] = include_global_ws
        if "allow_inprocess" not in params and "owner_id" not in params and not allow_inprocess:
            raise AgentUnavailable(
                agent_id,
                "Built-in demo agents are only available in the Console",
            )
        return await self._bridge.open_session(
            agent_id=agent_id,
            session_id=session_id,
            resumed=resumed,
            agent_config=agent_config,
            checkpoint=checkpoint,
            **kwargs,
        )

    async def create_session(
        self,
        *,
        agent_id: str,
        client_id: str = "anonymous",
        owner_id: str | None = None,
        agent_config: dict[str, Any] | None = None,
        resume_session_id: str | None = None,
        voice_mode: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> CreatedSession:
        mode = voice_mode or self._config.voice.default_mode
        if mode not in ("cascade", "s2s"):
            raise ValueError(f"Unknown voice_mode '{mode}' (expected 'cascade' or 's2s')")
        if mode == "s2s" and not self._config.voice.allow_s2s:
            raise SessionAccessError("Speech-to-speech mode is disabled on this gateway")
        bridge_owner = owner_id if (owner_id and owner_id.startswith("user:")) else None
        if not self._bridge_has_agent(
            agent_id,
            owner_id=bridge_owner,
            allow_inprocess=allow_inprocess,
            include_global_ws=include_global_ws,
        ):
            if not allow_inprocess:
                raise AgentUnavailable(
                    agent_id,
                    f"No remote agent connected under your account for agent_id='{agent_id}'. "
                    "Built-in demo agents are only available in the Console; connect your own "
                    "agent via /ws/agent with your API key.",
                )
            raise AgentUnavailable(
                agent_id,
                f"No agent connected or registered for agent_id='{agent_id}'",
            )

        limit_key = owner_id if owner_id is not None else client_id

        async with self._lock:
            resumed = False
            existing: SessionRecord | None = None
            if resume_session_id:
                existing = await self._store.get(resume_session_id)
                if existing is None:
                    raise KeyError(f"Session '{resume_session_id}' not found for resume")
                if existing.agent_id != agent_id:
                    raise SessionAccessError("Cannot resume session under a different agent_id")
                if existing.owner_id is not None:
                    if owner_id != existing.owner_id:
                        raise SessionAccessError("Cannot resume a session owned by another caller")
                elif existing.client_id != client_id:
                    raise SessionAccessError("Cannot resume a session owned by another client")
                if existing.status == "active" or existing.session_id in self._active_tasks:
                    raise SessionConflictError("Cannot resume a session that is still active")
                session_id = existing.session_id
                resumed = True
            else:
                session_id = f"sess-{secrets.token_hex(16)}"

            reserved = False
            if session_id not in self._session_clients:
                self._check_limits(limit_key)
                self._session_clients[session_id] = limit_key
                self._pending_offers[session_id] = self._clock()
                reserved = True

            try:
                if not resumed:
                    rec = SessionRecord(
                        session_id=session_id,
                        agent_id=agent_id,
                        client_id=client_id,
                        owner_id=owner_id,
                        allow_inprocess_fallback=allow_inprocess,
                        agent_config=agent_config or {},
                        voice_mode=mode,  # type: ignore[arg-type]
                    )
                    await self._store.create(rec)
                else:
                    assert existing is not None
                    existing.status = "active"
                    existing.end_reason = None
                    existing.allow_inprocess_fallback = allow_inprocess
                    if voice_mode:
                        existing.voice_mode = mode  # type: ignore[assignment]
                    mode = existing.voice_mode
                    await self._store.create(existing)
            except Exception:
                if reserved:
                    self._session_clients.pop(session_id, None)
                    self._pending_offers.pop(session_id, None)
                raise

        token, exp = self._access.issue(
            session_id=session_id,
            agent_id=agent_id,
            client_id=client_id,
        )
        return CreatedSession(
            session_id=session_id,
            agent_id=agent_id,
            client_id=client_id,
            session_token=token,
            expires_at=exp,
            resumed=resumed,
            voice_mode=mode,
        )

    def authorize(self, token: str | None, *, session_id: str) -> SessionTokenClaims | None:
        if not self._config.limits.require_session_token:
            return None
        return self._access.verify(token, expected_session_id=session_id)

    def authorize_token(self, token: str | None) -> SessionTokenClaims | None:
        """Verify any valid session token without pinning a specific `session_id`."""
        if not self._config.limits.require_session_token:
            return None
        return self._access.verify(token)

    def is_session_running(self, session_id: str) -> bool:
        task = self._active_tasks.get(session_id)
        return task is not None and not task.done()

    def get_bound_pc_id(self, session_id: str) -> str | None:
        return self._session_pc_ids.get(session_id)

    def get_session_for_pc(self, pc_id: str) -> str | None:
        return self._pc_to_session.get(pc_id)

    async def begin_offer(self, session_id: str, pc_id: str | None) -> None:
        """Validate WebRTC pc_id binding & prevent duplicate offers on one session."""
        async with self._lock:
            if session_id in self._offering_sessions:
                raise SessionConflictError("A WebRTC offer is already in progress for this session")
            if pc_id is not None:
                owner_sid = self._pc_to_session.get(pc_id)
                if owner_sid != session_id:
                    raise SessionAccessError("Peer connection does not belong to this session")
                bound_pc = self._session_pc_ids.get(session_id)
                if bound_pc is not None and bound_pc != pc_id:
                    raise SessionAccessError("Session is already bound to another peer connection")
            else:
                if self.is_session_running(session_id) or session_id in self._session_pc_ids:
                    raise SessionConflictError("Session already has an active WebRTC connection")
            self._offering_sessions.add(session_id)

    def finish_offer(self, session_id: str) -> None:
        self._offering_sessions.discard(session_id)

    def bind_peer_connection(self, session_id: str, pc_id: str) -> None:
        self._session_pc_ids[session_id] = pc_id
        self._pc_to_session[pc_id] = session_id
        self._pending_offers.pop(session_id, None)

    def unbind_peer_connection(self, session_id: str) -> None:
        pc_id = self._session_pc_ids.pop(session_id, None)
        if pc_id is not None and self._pc_to_session.get(pc_id) == session_id:
            self._pc_to_session.pop(pc_id, None)

    async def open_agent_channel(self, session_id: str) -> AgentSession:
        rec = await self._store.get(session_id)
        if rec is None:
            raise KeyError(f"Unknown session_id '{session_id}'")
        resumed = rec.agent_checkpoint is not None or len(rec.transcript) > 0
        bridge_owner = rec.owner_id if (rec.owner_id and rec.owner_id.startswith("user:")) else None
        agent_session = await self._bridge_open_session(
            agent_id=rec.agent_id,
            session_id=session_id,
            resumed=resumed,
            agent_config=rec.agent_config,
            checkpoint=rec.agent_checkpoint,
            owner_id=bridge_owner,
            allow_inprocess=rec.allow_inprocess_fallback,
            include_global_ws=rec.allow_inprocess_fallback,
        )
        self._active_sessions[session_id] = agent_session
        return agent_session

    def register_task(self, session_id: str, task: asyncio.Task[Any]) -> None:
        self._active_tasks[session_id] = task
        self._pending_offers.pop(session_id, None)

        def _cleanup(_t: asyncio.Task[Any]) -> None:
            if self._active_tasks.get(session_id) is _t:
                self._active_tasks.pop(session_id, None)
                self._active_sessions.pop(session_id, None)
                self._session_clients.pop(session_id, None)
                self._pending_offers.pop(session_id, None)
                self.unbind_peer_connection(session_id)

        task.add_done_callback(_cleanup)

    async def get_session(self, session_id: str) -> SessionRecord | None:
        return await self._store.get(session_id)

    async def reap_pending_offers(self) -> int:
        """Reclaim sessions created via POST /api/sessions that never received /api/offer."""
        ttl_s = self._config.limits.pending_offer_ttl_s
        if ttl_s <= 0:
            return 0
        now = self._clock()
        stale = [
            sid
            for sid, created_at in list(self._pending_offers.items())
            if (now - created_at) >= ttl_s and not self.is_session_running(sid)
        ]
        for sid in stale:
            logger.info(f"Reaping unattached pending-offer session {sid} (ttl={ttl_s}s)")
            await self.end_session(sid, reason="offer_timeout")
        return len(stale)

    def start_background_tasks(self) -> None:
        """Start periodic background pending-offer reaper and expired store cleanup."""
        if self._reaper_task is not None and not self._reaper_task.done():
            return
        ttl_s = self._config.limits.pending_offer_ttl_s
        interval_s = min(15.0, max(1.0, ttl_s / 4.0)) if ttl_s > 0 else 60.0

        async def _reaper_loop() -> None:
            try:
                while True:
                    await asyncio.sleep(interval_s)
                    try:
                        await self.reap_pending_offers()
                    except Exception as exc:
                        logger.warning(f"Pending-offer reaper error: {exc}")
                    try:
                        await self._store.purge_expired()
                    except Exception as exc:
                        logger.warning(f"SessionStore purge_expired error: {exc}")
            except asyncio.CancelledError:
                return

        self._reaper_task = asyncio.create_task(_reaper_loop(), name="session-reaper")

    async def stop_background_tasks(self) -> None:
        task = self._reaper_task
        self._reaper_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def end_session(self, session_id: str, reason: str = "user_ended") -> None:
        task = self._active_tasks.pop(session_id, None)
        agent_session = self._active_sessions.pop(session_id, None)
        self._session_clients.pop(session_id, None)
        self._pending_offers.pop(session_id, None)
        self._offering_sessions.discard(session_id)
        self.unbind_peer_connection(session_id)

        try:
            if agent_session is not None:
                try:
                    await agent_session.close(reason)
                except Exception as exc:
                    logger.warning(f"Error closing agent session {session_id}: {exc}")

            # Guard against self-cancellation when end_session() is called from inside the task!
            if task is not None and task is not asyncio.current_task() and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        finally:
            try:
                await self._store.end(session_id, reason)
            except Exception as exc:
                logger.warning(f"Error marking session {session_id} ended in store: {exc}")

    async def shutdown(self, *, timeout_s: float = 10.0) -> None:
        await self.stop_background_tasks()
        sids = list(
            set(self._session_clients)
            | set(self._active_tasks)
            | set(self._active_sessions)
            | set(self._pending_offers)
        )
        if not sids:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(
                    *(self.end_session(sid, reason="gateway_shutdown") for sid in sids),
                    return_exceptions=True,
                ),
                timeout=timeout_s,
            )
        except TimeoutError:
            logger.warning(
                f"SessionManager.shutdown timed out after {timeout_s}s closing {len(sids)} sessions"
            )
