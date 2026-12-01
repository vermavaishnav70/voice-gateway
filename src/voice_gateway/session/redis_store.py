"""Redis-backed SessionStore (Gate 4+): survives gateway restarts with TTL retention."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from redis.asyncio import Redis

from voice_gateway.session.models import SessionRecord, TranscriptEntry


class RedisSessionStore:
    """Persists SessionRecords in Redis with configurable TTL (`transcript_ttl_s`).

    Works identically against real Redis (`redis.asyncio.from_url(...)`) and
    `fakeredis.aioredis.FakeRedis` in unit tests.
    """

    def __init__(
        self,
        client: Redis,
        *,
        key_prefix: str = "vg:session:",
        active_set_key: str = "vg:active_sessions",
        transcript_ttl_s: int = 86400,
    ) -> None:
        self._client = client
        self._prefix = key_prefix
        self._active_set_key = active_set_key
        self._ttl_s = transcript_ttl_s

    def _key(self, session_id: str) -> str:
        return f"{self._prefix}{session_id}"

    async def _save(self, rec: SessionRecord) -> None:
        payload = rec.model_dump_json()
        key = self._key(rec.session_id)
        if self._ttl_s > 0:
            await self._client.set(key, payload, ex=self._ttl_s)
        else:
            await self._client.set(key, payload)

    async def create(self, rec: SessionRecord) -> None:
        await self._save(rec)
        if rec.status == "active":
            await self._client.sadd(self._active_set_key, rec.session_id)

    async def get(self, session_id: str) -> SessionRecord | None:
        raw = await self._client.get(self._key(session_id))
        if raw is None:
            await self._client.srem(self._active_set_key, session_id)
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return SessionRecord.model_validate_json(raw)

    async def append_transcript(self, session_id: str, entry: TranscriptEntry) -> None:
        rec = await self.get(session_id)
        if rec is None:
            return
        rec.transcript.append(entry)
        rec.updated_at = datetime.now(UTC)
        await self._save(rec)

    async def set_checkpoint(self, session_id: str, checkpoint: dict[str, Any]) -> None:
        rec = await self.get(session_id)
        if rec is None:
            return
        rec.agent_checkpoint = dict(checkpoint)
        rec.updated_at = datetime.now(UTC)
        await self._save(rec)

    async def end(self, session_id: str, reason: str) -> None:
        rec = await self.get(session_id)
        if rec is None:
            return
        rec.status = "ended"
        rec.end_reason = reason
        rec.updated_at = datetime.now(UTC)
        await self._save(rec)
        await self._client.srem(self._active_set_key, session_id)

    async def delete(self, session_id: str) -> None:
        await self._client.delete(self._key(session_id))
        await self._client.srem(self._active_set_key, session_id)

    async def list_active(self) -> list[SessionRecord]:
        members = await self._client.smembers(self._active_set_key)
        records: list[SessionRecord] = []
        for raw_sid in members:
            sid = raw_sid.decode("utf-8") if isinstance(raw_sid, bytes) else str(raw_sid)
            rec = await self.get(sid)
            if rec is not None and rec.status == "active":
                records.append(rec)
            else:
                await self._client.srem(self._active_set_key, sid)
        return records

    async def purge_expired(self) -> int:
        # Redis expires keys natively via EX; clean up stale IDs in active set.
        members = await self._client.smembers(self._active_set_key)
        removed = 0
        for raw_sid in members:
            sid = raw_sid.decode("utf-8") if isinstance(raw_sid, bytes) else str(raw_sid)
            exists = await self._client.exists(self._key(sid))
            if not exists:
                await self._client.srem(self._active_set_key, sid)
                removed += 1
        return removed
