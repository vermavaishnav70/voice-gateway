"""Redis-backed SessionStore (Gate 4+): survives gateway restarts with atomic updates & TTL."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from loguru import logger
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import WatchError

from voice_gateway.session.models import SessionRecord, TranscriptEntry

_MAX_WATCH_RETRIES = 8


class RedisSessionStore:
    """Persists SessionRecords in Redis with configurable TTL (`transcript_ttl_s`).

    Uses optimistic locking (`WATCH`/`MULTI`/`EXEC` with retries) so concurrent
    transcript/checkpoint/end mutations never drop updates, and tolerates corrupt
    JSON payloads without crashing request handlers.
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

    async def ping(self) -> None:
        ping_fn: Any = getattr(self._client, "ping", None)
        if ping_fn is not None:
            await ping_fn()

    async def _save(self, rec: SessionRecord) -> None:
        payload = rec.model_dump_json()
        key = self._key(rec.session_id)
        if self._ttl_s > 0:
            await self._client.set(key, payload, ex=self._ttl_s)
        else:
            await self._client.set(key, payload)

    @staticmethod
    def _decode_record(session_id: str, raw: Any) -> SessionRecord | None:
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                logger.warning(f"Corrupt UTF-8 session payload in Redis for {session_id}: {exc}")
                return None
        try:
            return SessionRecord.model_validate_json(raw)
        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning(f"Corrupt JSON session payload in Redis for {session_id}: {exc}")
            return None

    async def _atomic_update(
        self,
        session_id: str,
        mutator: Callable[[SessionRecord], bool],
        *,
        remove_from_active: bool = False,
    ) -> None:
        """Apply `mutator(rec)` atomically via Redis WATCH/MULTI/EXEC retry loop."""
        pipeline_fn: Any = getattr(self._client, "pipeline", None)
        if pipeline_fn is None:
            # Fallback for minimal in-memory stubs without pipeline() support
            rec = await self.get(session_id)
            if rec is None:
                return
            changed = mutator(rec)
            if changed:
                await self._save(rec)
            if remove_from_active:
                await self._client.srem(self._active_set_key, session_id)
            return

        key = self._key(session_id)
        for _attempt in range(_MAX_WATCH_RETRIES):
            async with pipeline_fn(transaction=True) as pipe:
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if raw is None:
                        await pipe.unwatch()
                        await self._client.srem(self._active_set_key, session_id)
                        return
                    rec = self._decode_record(session_id, raw)
                    if rec is None:
                        await pipe.unwatch()
                        await self._client.srem(self._active_set_key, session_id)
                        return
                    changed = mutator(rec)
                    if not changed:
                        await pipe.unwatch()
                        if remove_from_active:
                            await self._client.srem(self._active_set_key, session_id)
                        return
                    pipe.multi()
                    payload = rec.model_dump_json()
                    if self._ttl_s > 0:
                        pipe.set(key, payload, ex=self._ttl_s)
                    else:
                        pipe.set(key, payload)
                    if remove_from_active:
                        pipe.srem(self._active_set_key, session_id)
                    await pipe.execute()
                    return
                except WatchError:
                    continue
        raise RuntimeError(
            f"Redis atomic update failed after {_MAX_WATCH_RETRIES} contention retries "
            f"for session '{session_id}'"
        )

    async def create(self, rec: SessionRecord) -> None:
        await self._save(rec)
        if rec.status == "active":
            await self._client.sadd(self._active_set_key, rec.session_id)
        else:
            await self._client.srem(self._active_set_key, rec.session_id)

    async def get(self, session_id: str) -> SessionRecord | None:
        raw = await self._client.get(self._key(session_id))
        if raw is None:
            await self._client.srem(self._active_set_key, session_id)
            return None
        rec = self._decode_record(session_id, raw)
        if rec is None:
            await self._client.srem(self._active_set_key, session_id)
            return None
        return rec

    async def append_transcript(self, session_id: str, entry: TranscriptEntry) -> None:
        def _mutate(rec: SessionRecord) -> bool:
            rec.transcript.append(entry)
            rec.updated_at = datetime.now(UTC)
            return True

        await self._atomic_update(session_id, _mutate)

    async def set_checkpoint(self, session_id: str, checkpoint: dict[str, Any]) -> None:
        def _mutate(rec: SessionRecord) -> bool:
            rec.agent_checkpoint = dict(checkpoint)
            rec.updated_at = datetime.now(UTC)
            return True

        await self._atomic_update(session_id, _mutate)

    async def end(self, session_id: str, reason: str) -> None:
        def _mutate(rec: SessionRecord) -> bool:
            # Never overwrite an already-ended session's original end_reason.
            if rec.status == "ended" and rec.end_reason is not None:
                return False
            rec.status = "ended"
            rec.end_reason = reason
            rec.updated_at = datetime.now(UTC)
            return True

        await self._atomic_update(session_id, _mutate, remove_from_active=True)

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
        # Clean up expired, ended, or corrupt IDs lingering in the active set.
        members = await self._client.smembers(self._active_set_key)
        removed = 0
        for raw_sid in members:
            sid = raw_sid.decode("utf-8") if isinstance(raw_sid, bytes) else str(raw_sid)
            exists = await self._client.exists(self._key(sid))
            if not exists:
                await self._client.srem(self._active_set_key, sid)
                removed += 1
                continue
            rec = await self.get(sid)
            if rec is None or rec.status != "active":
                await self._client.srem(self._active_set_key, sid)
                removed += 1
        return removed
