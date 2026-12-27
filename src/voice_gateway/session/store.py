"""SessionStore protocol and MemorySessionStore with TTL transcript retention."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from voice_gateway.session.models import SessionRecord, TranscriptEntry


@runtime_checkable
class SessionStore(Protocol):
    async def create(self, rec: SessionRecord) -> None: ...
    async def get(self, session_id: str) -> SessionRecord | None: ...
    async def append_transcript(self, session_id: str, entry: TranscriptEntry) -> None: ...
    async def set_checkpoint(self, session_id: str, checkpoint: dict[str, Any]) -> None: ...
    async def end(self, session_id: str, reason: str) -> None: ...
    async def delete(self, session_id: str) -> None: ...
    async def list_active(self) -> list[SessionRecord]: ...
    async def purge_expired(self) -> int: ...


class MemorySessionStore:
    """In-memory SessionStore (Gate 1-3, also default when Redis is unconfigured).

    Supports TTL-based transcript retention so expired records are purged cleanly.
    """

    def __init__(
        self,
        *,
        transcript_ttl_s: int = 86400,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._records: dict[str, SessionRecord] = {}
        self._expires_at: dict[str, float] = {}
        self._ttl_s = transcript_ttl_s
        self._clock = clock or time.monotonic

    def _is_expired(self, session_id: str) -> bool:
        exp = self._expires_at.get(session_id)
        return exp is not None and self._clock() >= exp

    def _touch_expiry(self, session_id: str) -> None:
        if self._ttl_s > 0:
            self._expires_at[session_id] = self._clock() + self._ttl_s

    async def create(self, rec: SessionRecord) -> None:
        self._records[rec.session_id] = rec.model_copy(deep=True)
        self._touch_expiry(rec.session_id)

    async def get(self, session_id: str) -> SessionRecord | None:
        if self._is_expired(session_id):
            await self.delete(session_id)
            return None
        rec = self._records.get(session_id)
        return rec.model_copy(deep=True) if rec is not None else None

    async def append_transcript(self, session_id: str, entry: TranscriptEntry) -> None:
        if self._is_expired(session_id):
            await self.delete(session_id)
            return
        rec = self._records.get(session_id)
        if rec is None:
            return
        rec.transcript.append(entry)
        rec.updated_at = datetime.now(UTC)
        self._touch_expiry(session_id)

    async def set_checkpoint(self, session_id: str, checkpoint: dict[str, Any]) -> None:
        if self._is_expired(session_id):
            await self.delete(session_id)
            return
        rec = self._records.get(session_id)
        if rec is None:
            return
        rec.agent_checkpoint = dict(checkpoint)
        rec.updated_at = datetime.now(UTC)
        self._touch_expiry(session_id)

    async def end(self, session_id: str, reason: str) -> None:
        if self._is_expired(session_id):
            await self.delete(session_id)
            return
        rec = self._records.get(session_id)
        if rec is None:
            return
        # Never overwrite an already-ended session's original end_reason.
        if rec.status == "ended" and rec.end_reason is not None:
            return
        rec.status = "ended"
        rec.end_reason = reason
        rec.updated_at = datetime.now(UTC)
        self._touch_expiry(session_id)

    async def delete(self, session_id: str) -> None:
        self._records.pop(session_id, None)
        self._expires_at.pop(session_id, None)

    async def list_active(self) -> list[SessionRecord]:
        await self.purge_expired()
        return [r.model_copy(deep=True) for r in self._records.values() if r.status == "active"]

    async def purge_expired(self) -> int:
        expired = [sid for sid in list(self._records) if self._is_expired(sid)]
        for sid in expired:
            await self.delete(sid)
        return len(expired)
