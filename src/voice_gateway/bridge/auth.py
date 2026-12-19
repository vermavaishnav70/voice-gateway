"""Scoped agent API key management (register, verify, rotate, revoke) with Postgres persistence."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime
from typing import Any

from voice_gateway.auth.store import ApiKeyRecord, AuthStore

# Preserve AgentKeyRecord export name for existing imports/tests
AgentKeyRecord = ApiKeyRecord


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _key_prefix(raw_key: str) -> str:
    if len(raw_key) <= 16:
        return raw_key[:6] + "..."
    return raw_key[:16] + "..."


class AgentKeyManager:
    """Issues, verifies, rotates, and revokes bearer keys scoped to one `agent_id`.

    Raw keys are never stored in memory, DB, or logs after issuance — only SHA-256
    hashes are persisted in `AuthStore` (Postgres when `DATABASE_URL` is configured)
    and verified in constant time via `hmac.compare_digest`.
    """

    def __init__(
        self,
        initial_keys: dict[str, str] | None = None,
        *,
        store: AuthStore | None = None,
    ) -> None:
        self._store = store
        self._records: dict[str, ApiKeyRecord] = {}  # key_id -> record (in-memory cache)
        for agent_id, raw_key in (initial_keys or {}).items():
            self.register_existing_key(agent_id, raw_key, label="env")

    async def load_from_store(self) -> int:
        """Hydrate all persisted key hashes from Postgres/AuthStore into memory on startup."""
        if self._store is None:
            return 0
        loaded = await self._store.list_keys()
        for rec in loaded:
            self._records[rec.key_id] = rec
        return len(loaded)

    def _build_record(
        self,
        agent_id: str,
        raw_key: str,
        *,
        owner_id: str | None = None,
        label: str = "",
    ) -> ApiKeyRecord:
        if not agent_id or not raw_key:
            raise ValueError("agent_id and key must be non-empty")
        return ApiKeyRecord(
            key_id=f"key_{secrets.token_hex(6)}",
            agent_id=agent_id.strip(),
            owner_id=owner_id,
            label=label.strip(),
            key_prefix=_key_prefix(raw_key),
            key_hash=_hash_key(raw_key),
            created_at=datetime.now(UTC),
            revoked=False,
        )

    def register_existing_key(
        self,
        agent_id: str,
        raw_key: str,
        *,
        owner_id: str | None = None,
        label: str = "",
    ) -> ApiKeyRecord:
        rec = self._build_record(agent_id, raw_key, owner_id=owner_id, label=label)
        # Keep backward-compatible semantics for sync registration of an agent's active key
        if owner_id is None:
            for existing in self._records.values():
                if existing.agent_id == rec.agent_id and existing.owner_id is None:
                    existing.revoked = True
        self._records[rec.key_id] = rec
        return rec

    def issue_key(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        label: str = "",
    ) -> tuple[str, ApiKeyRecord]:
        """Synchronously issue a new random key tied strictly to `agent_id`."""
        raw_key = f"vgk_{agent_id}_{secrets.token_urlsafe(32)}"
        rec = self.register_existing_key(agent_id, raw_key, owner_id=owner_id, label=label)
        return raw_key, rec

    def rotate_key(self, agent_id: str) -> tuple[str, ApiKeyRecord]:
        """Synchronously issue a replacement key and invalidate prior system/admin keys."""
        return self.issue_key(agent_id)

    def revoke(self, agent_id: str) -> bool:
        """Synchronously revoke active non-owned/admin keys for `agent_id`."""
        found = False
        now = datetime.now(UTC)
        for rec in self._records.values():
            if rec.agent_id == agent_id and not rec.revoked:
                rec.revoked = True
                rec.revoked_at = now
                found = True
        return found

    async def issue_key_async(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        label: str = "",
        replace_admin_agent_keys: bool = False,
    ) -> tuple[str, ApiKeyRecord]:
        """Issue a new random key and persist its SHA-256 hash to AuthStore."""
        clean_agent = agent_id.strip()
        if not clean_agent:
            raise ValueError("agent_id must be non-empty")
        raw_key = f"vgk_{clean_agent}_{secrets.token_urlsafe(32)}"
        rec = self._build_record(clean_agent, raw_key, owner_id=owner_id, label=label)
        if replace_admin_agent_keys and owner_id is None:
            now = datetime.now(UTC)
            for existing in self._records.values():
                if (
                    existing.agent_id == clean_agent
                    and existing.owner_id is None
                    and not existing.revoked
                ):
                    existing.revoked = True
                    existing.revoked_at = now
            if self._store is not None:
                await self._store.revoke_agent_keys(clean_agent, owner_id=None)
        self._records[rec.key_id] = rec
        if self._store is not None:
            await self._store.save_key(rec)
        return raw_key, rec

    async def rotate_agent_key_async(self, agent_id: str) -> tuple[str, ApiKeyRecord]:
        """Admin-level rotate by agent_id (/api/admin/keys/{agent_id}/rotate)."""
        return await self.issue_key_async(agent_id, owner_id=None, replace_admin_agent_keys=True)

    async def rotate_key_by_id_async(
        self,
        key_id: str,
        *,
        owner_id: str | None = None,
    ) -> tuple[str, ApiKeyRecord] | None:
        """Atomically revoke `key_id` (enforcing ownership) and issue a replacement key."""
        existing = self._records.get(key_id)
        if existing is None and self._store is not None:
            existing = await self._store.get_key_by_id(key_id)
        if existing is None:
            return None
        if owner_id is not None and existing.owner_id != owner_id:
            return None

        await self.revoke_key_by_id_async(key_id, owner_id=owner_id)
        return await self.issue_key_async(
            existing.agent_id,
            owner_id=existing.owner_id,
            label=existing.label,
        )

    async def revoke_agent_async(self, agent_id: str) -> bool:
        """Admin-level revoke all active keys for `agent_id`."""
        changed = self.revoke(agent_id)
        if self._store is not None:
            count = await self._store.revoke_agent_keys(agent_id)
            changed = changed or count > 0
        return changed

    async def revoke_key_by_id_async(
        self,
        key_id: str,
        *,
        owner_id: str | None = None,
    ) -> bool:
        """Revoke a specific key by `key_id`, enforcing `owner_id` when provided."""
        rec = self._records.get(key_id)
        if rec is None and self._store is not None:
            rec = await self._store.get_key_by_id(key_id)
        if rec is None:
            return False
        if owner_id is not None and rec.owner_id != owner_id:
            return False
        rec.revoked = True
        rec.revoked_at = datetime.now(UTC)
        self._records[rec.key_id] = rec
        if self._store is not None:
            await self._store.revoke_key(key_id, owner_id=owner_id)
        return True

    @staticmethod
    def _extract_raw_key(authorization_header: str | None) -> str | None:
        if not authorization_header:
            return None
        parts = authorization_header.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            raw = parts[1].strip()
            return raw or None
        return None

    def verify_raw_key(self, raw_key: str | None) -> str | None:
        if not raw_key:
            return None
        candidate_hash = _hash_key(raw_key.strip())
        for rec in self._records.values():
            if not rec.revoked and hmac.compare_digest(rec.key_hash, candidate_hash):
                return rec.agent_id
        return None

    def verify_bearer(self, authorization_header: str | None) -> str | None:
        """Verify `Authorization: Bearer <key>` and return the bound `agent_id`, or None."""
        raw_key = self._extract_raw_key(authorization_header)
        return self.verify_raw_key(raw_key)

    async def verify_raw_key_async(self, raw_key: str | None) -> str | None:
        """Verify raw key against cache, falling back to AuthStore on cache miss."""
        if not raw_key:
            return None
        cached = self.verify_raw_key(raw_key)
        if cached is not None:
            return cached
        if self._store is not None:
            rec = await self._store.get_key_by_hash(_hash_key(raw_key.strip()))
            if rec is not None:
                self._records[rec.key_id] = rec
                if not rec.revoked:
                    return rec.agent_id
        return None

    async def verify_bearer_async(self, authorization_header: str | None) -> str | None:
        raw_key = self._extract_raw_key(authorization_header)
        return await self.verify_raw_key_async(raw_key)

    def list_registered(self, *, owner_id: str | None = None) -> list[dict[str, Any]]:
        items = list(self._records.values())
        if owner_id is not None:
            items = [r for r in items if r.owner_id == owner_id]
        items.sort(key=lambda r: r.created_at, reverse=True)
        return [r.to_public_dict() for r in items]

    async def list_keys_async(self, *, owner_id: str | None = None) -> list[dict[str, Any]]:
        if self._store is not None:
            rows = await self._store.list_keys(owner_id=owner_id)
            for rec in rows:
                self._records[rec.key_id] = rec
            if owner_id is not None:
                return [r.to_public_dict() for r in rows]
        return self.list_registered(owner_id=owner_id)
