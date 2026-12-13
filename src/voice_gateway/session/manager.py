"""SessionManager: enforces limits, access tokens, agent availability, and lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from dataclasses import dataclass
from typing import Any

from loguru import logger

from voice_gateway.bridge.base import AgentBridge, AgentSession, AgentUnavailable
from voice_gateway.config import GatewayConfig
from voice_gateway.session.access import (
    SessionAccessError,
    SessionAccessManager,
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
    ) -> None:
        self._bridge = bridge
        self._store = store
        self._access = access
        self._config = config
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._active_sessions: dict[str, AgentSession] = {}
        self._session_clients: dict[str, str] = {}

    @property
    def active_session_count(self) -> int:
        return len(self._session_clients)

    def _check_limits(self, client_id: str) -> None:
        limits = self._config.limits
        if len(self._session_clients) >= limits.max_concurrent_sessions:
            raise SessionLimitError(
                f"Gateway capacity reached ({limits.max_concurrent_sessions} concurrent sessions)"
            )
        client_count = sum(1 for cid in self._session_clients.values() if cid == client_id)
        if client_count >= limits.max_sessions_per_client:
            raise SessionLimitError(
                f"Client session limit reached ({limits.max_sessions_per_client} max)"
            )

    async def create_session(
        self,
        *,
        agent_id: str,
        client_id: str = "anonymous",
        agent_config: dict[str, Any] | None = None,
        resume_session_id: str | None = None,
        voice_mode: str | None = None,
    ) -> CreatedSession:
        mode = voice_mode or self._config.voice.default_mode
        if mode not in ("cascade", "s2s"):
            raise ValueError(f"Unknown voice_mode '{mode}' (expected 'cascade' or 's2s')")
        if mode == "s2s" and not self._config.voice.allow_s2s:
            raise SessionAccessError("Speech-to-speech mode is disabled on this gateway")
        if not self._bridge.has_agent(agent_id):
            raise AgentUnavailable(
                agent_id,
                f"No agent connected or registered for agent_id='{agent_id}'",
            )

        resumed = False
        existing: SessionRecord | None = None
        if resume_session_id:
            existing = await self._store.get(resume_session_id)
            if existing is None:
                raise KeyError(f"Session '{resume_session_id}' not found for resume")
            if existing.agent_id != agent_id:
                raise SessionAccessError("Cannot resume session under a different agent_id")
            session_id = existing.session_id
            resumed = True
        else:
            session_id = f"sess-{uuid.uuid4().hex[:12]}"

        if session_id not in self._session_clients:
            self._check_limits(client_id)

        if not resumed:
            rec = SessionRecord(
                session_id=session_id,
                agent_id=agent_id,
                client_id=client_id,
                agent_config=agent_config or {},
                voice_mode=mode,  # type: ignore[arg-type]
            )
            await self._store.create(rec)
        else:
            assert existing is not None
            existing.status = "active"
            existing.end_reason = None
            if voice_mode:
                existing.voice_mode = mode  # type: ignore[assignment]
            mode = existing.voice_mode
            await self._store.create(existing)

        self._session_clients[session_id] = client_id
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

    async def open_agent_channel(self, session_id: str) -> AgentSession:
        rec = await self._store.get(session_id)
        if rec is None:
            raise KeyError(f"Unknown session_id '{session_id}'")
        resumed = rec.agent_checkpoint is not None or len(rec.transcript) > 0
        agent_session = await self._bridge.open_session(
            agent_id=rec.agent_id,
            session_id=session_id,
            resumed=resumed,
            agent_config=rec.agent_config,
            checkpoint=rec.agent_checkpoint,
        )
        self._active_sessions[session_id] = agent_session
        return agent_session

    def register_task(self, session_id: str, task: asyncio.Task[Any]) -> None:
        self._active_tasks[session_id] = task

        def _cleanup(_t: asyncio.Task[Any]) -> None:
            self._active_tasks.pop(session_id, None)
            self._active_sessions.pop(session_id, None)
            self._session_clients.pop(session_id, None)

        task.add_done_callback(_cleanup)

    async def get_session(self, session_id: str) -> SessionRecord | None:
        return await self._store.get(session_id)

    async def end_session(self, session_id: str, reason: str = "user_ended") -> None:
        task = self._active_tasks.pop(session_id, None)
        agent_session = self._active_sessions.pop(session_id, None)
        self._session_clients.pop(session_id, None)

        if agent_session is not None:
            try:
                await agent_session.close(reason)
            except Exception as exc:
                logger.warning(f"Error closing agent session {session_id}: {exc}")

        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        await self._store.end(session_id, reason)

    async def shutdown(self) -> None:
        for sid in list(self._session_clients.keys()):
            await self.end_session(sid, reason="gateway_shutdown")
