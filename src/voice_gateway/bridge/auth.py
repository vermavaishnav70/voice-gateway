"""Scoped agent API key management (register, verify, rotate, revoke) with Postgres persistence."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from datetime import UTC, datetime
from typing import Any

from voice_gateway.auth.store import ApiKeyRecord, AuthStore

# Preserve AgentKeyRecord export name for existing imports/tests
AgentKeyRecord = ApiKeyRecord

AGENT_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
USER_KEY_AGENT_WILDCARD = "*"
VALID_KEY_SCOPES = frozenset({"user", "session", "agent_ws"})


class KeyAlreadyRevokedError(Exception):
    """Raised when attempting to rotate an API key that has already been revoked."""


def validate_agent_id(agent_id: str) -> str:
    """Validate `agent_id` matches `^[a-zA-Z0-9._-]{1,64}$`."""
    if not isinstance(agent_id, str) or not AGENT_ID_RE.fullmatch(agent_id):
        raise ValueError(
            "agent_id must be 1-64 characters containing only letters, digits, '.', '_', or '-'"
        )
    return agent_id


def _validate_scope(scope: str) -> str:
    if scope not in VALID_KEY_SCOPES:
        raise ValueError(f"Invalid key scope '{scope}' (expected 'user', 'session', or 'agent_ws')")
    return scope


def _scope_satisfies(key_scope: str, required_scope: str | None) -> bool:
    if required_scope is None:
        return True
    if key_scope == "user":
        return required_scope in ("user", "session", "agent_ws")
    if required_scope == "session":
        return key_scope in ("session", "agent_ws")
    if required_scope == "agent_ws":
        return key_scope == "agent_ws"
    return key_scope == required_scope


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _key_prefix(raw_key: str) -> str:
    """Mask short keys safely so prefix never reveals >=50% of secret material."""
    if len(raw_key) <= 12:
        return "***"
    if len(raw_key) <= 24:
        return raw_key[:4] + "..."
    return raw_key[:12] + "..."


class AgentKeyManager:
    """Issues, verifies, rotates, and revokes bearer keys scoped to one `agent_id`.

    Raw keys are never stored in memory, DB, or logs after issuance — only SHA-256
    hashes are persisted in `AuthStore` (Postgres when `DATABASE_URL` is configured)
    and verified in constant time via `hmac.compare_digest`.

    Scopes:
    - `"session"`: minted by Console self-service (`POST /api/keys`); valid ONLY for
      `POST /api/sessions` (cannot connect to `/ws/agent`).
    - `"agent_ws"`: minted by admin endpoints and `GATEWAY_AGENT_KEYS`; valid for BOTH
      `/ws/agent` and `POST /api/sessions`.
    """

    def __init__(
        self,
        initial_keys: dict[str, str] | None = None,
        *,
        store: AuthStore | None = None,
    ) -> None:
        self._store = store
        self._records: dict[str, ApiKeyRecord] = {}  # key_id -> record
        self._env_records: dict[str, ApiKeyRecord] = {}  # deterministic env keys
        for agent_id, raw_key in (initial_keys or {}).items():
            rec = self._build_env_record(agent_id, raw_key)
            self._env_records[rec.key_id] = rec
            self._records[rec.key_id] = rec

    def _build_env_record(self, agent_id: str, raw_key: str) -> ApiKeyRecord:
        clean_agent = validate_agent_id(agent_id.strip())
        if not raw_key or not raw_key.strip():
            raise ValueError("key must be non-empty")
        raw_clean = raw_key.strip()
        key_hash = _hash_key(raw_clean)
        det_id = hashlib.sha256(f"env:{clean_agent}:{key_hash}".encode()).hexdigest()[:24]
        return ApiKeyRecord(
            key_id=f"key_env_{det_id}",
            agent_id=clean_agent,
            owner_id=None,
            label="env",
            key_prefix=_key_prefix(raw_clean),
            key_hash=key_hash,
            scope="agent_ws",
            created_at=datetime.now(UTC),
            revoked=False,
        )

    async def load_from_store(self) -> int:
        """Hydrate all persisted key hashes from AuthStore and sync env keys safely."""
        if self._store is None:
            return 0
        loaded = await self._store.list_keys()
        known_hashes: set[str] = set()
        for rec in loaded:
            self._records[rec.key_id] = rec
            known_hashes.add(rec.key_hash)
            # If an env key was previously revoked in store, mirror that revocation locally.
            if rec.key_id in self._env_records:
                self._env_records[rec.key_id] = rec
        # Persist any new env keys not yet in store without resurrecting revoked ones.
        for env_rec in list(self._env_records.values()):
            if env_rec.key_hash not in known_hashes:
                existing = await self._store.get_key_by_hash(env_rec.key_hash)
                if existing is not None:
                    self._records[existing.key_id] = existing
                    self._env_records[env_rec.key_id] = existing
                else:
                    await self._store.save_key(env_rec)
                    self._records[env_rec.key_id] = env_rec
        return len(loaded)

    def _build_record(
        self,
        agent_id: str,
        raw_key: str,
        *,
        owner_id: str | None = None,
        label: str = "",
        scope: str = "user",
        allow_wildcard: bool = False,
    ) -> ApiKeyRecord:
        if allow_wildcard and agent_id == USER_KEY_AGENT_WILDCARD:
            clean_agent = USER_KEY_AGENT_WILDCARD
        else:
            clean_agent = validate_agent_id(agent_id)
        if not raw_key:
            raise ValueError("key must be non-empty")
        clean_scope = _validate_scope(scope)
        return ApiKeyRecord(
            key_id=f"key_{secrets.token_hex(16)}",
            agent_id=clean_agent,
            owner_id=owner_id,
            label=label.strip(),
            key_prefix=_key_prefix(raw_key),
            key_hash=_hash_key(raw_key),
            scope=clean_scope,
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
        scope: str = "agent_ws",
    ) -> ApiKeyRecord:
        rec = self._build_record(agent_id, raw_key, owner_id=owner_id, label=label, scope=scope)
        # Keep backward-compatible semantics for sync registration of an agent's active key
        if owner_id is None:
            now = datetime.now(UTC)
            for existing in self._records.values():
                if existing.agent_id == rec.agent_id and existing.owner_id is None:
                    existing.revoked = True
                    existing.revoked_at = existing.revoked_at or now
        self._records[rec.key_id] = rec
        return rec

    def issue_key(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        label: str = "",
        scope: str = "agent_ws",
    ) -> tuple[str, ApiKeyRecord]:
        """Synchronously issue a new random key tied strictly to `agent_id`."""
        clean_agent = validate_agent_id(agent_id)
        raw_key = f"vgk_{clean_agent}_{secrets.token_urlsafe(32)}"
        rec = self.register_existing_key(
            clean_agent, raw_key, owner_id=owner_id, label=label, scope=scope
        )
        return raw_key, rec

    def rotate_key(self, agent_id: str) -> tuple[str, ApiKeyRecord]:
        """Synchronously issue a replacement key and invalidate prior system/admin keys."""
        return self.issue_key(agent_id, scope="agent_ws")

    def revoke(self, agent_id: str, *, admin_only: bool = False) -> bool:
        """Synchronously revoke active keys for `agent_id`."""
        found = False
        now = datetime.now(UTC)
        for rec in self._records.values():
            if rec.agent_id != agent_id or rec.revoked:
                continue
            if admin_only and rec.owner_id is not None:
                continue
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
        scope: str = "session",
        replace_admin_agent_keys: bool = False,
    ) -> tuple[str, ApiKeyRecord]:
        """Issue a new random key and persist its SHA-256 hash to AuthStore first."""
        clean_agent = validate_agent_id(agent_id)
        clean_scope = _validate_scope(scope)
        raw_key = f"vgk_{clean_agent}_{secrets.token_urlsafe(32)}"
        rec = self._build_record(
            clean_agent,
            raw_key,
            owner_id=owner_id,
            label=label,
            scope=clean_scope,
        )

        # Persist to AuthStore BEFORE mutating in-memory cache so DB failures never corrupt cache.
        if self._store is not None:
            if replace_admin_agent_keys and owner_id is None:
                # Persist unpersisted env keys for this agent as revoked so they cannot resurrect.
                now = datetime.now(UTC)
                for env_rec in list(self._env_records.values()):
                    if env_rec.agent_id == clean_agent and not env_rec.revoked:
                        revoked_env = ApiKeyRecord(
                            key_id=env_rec.key_id,
                            agent_id=env_rec.agent_id,
                            owner_id=None,
                            label=env_rec.label,
                            key_prefix=env_rec.key_prefix,
                            key_hash=env_rec.key_hash,
                            scope=env_rec.scope,
                            created_at=env_rec.created_at,
                            revoked=True,
                            revoked_at=now,
                        )
                        await self._store.save_key(revoked_env)
                replace_fn = getattr(self._store, "replace_admin_agent_key", None)
                if callable(replace_fn):
                    await replace_fn(rec)
                else:
                    await self._store.revoke_agent_keys(clean_agent, admin_only=True)
                    await self._store.save_key(rec)
            else:
                await self._store.save_key(rec)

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
            for env_rec in self._env_records.values():
                if env_rec.agent_id == clean_agent and not env_rec.revoked:
                    env_rec.revoked = True
                    env_rec.revoked_at = now
        self._records[rec.key_id] = rec
        return raw_key, rec

    async def issue_user_key_async(
        self,
        *,
        owner_id: str,
        name: str = "",
    ) -> tuple[str, ApiKeyRecord]:
        """Issue a plain user-owned API key (not tied to a single agent_id)."""
        if not owner_id or not owner_id.strip():
            raise ValueError("owner_id must be non-empty")
        raw_key = f"vgk_{secrets.token_urlsafe(32)}"
        rec = self._build_record(
            USER_KEY_AGENT_WILDCARD,
            raw_key,
            owner_id=owner_id.strip(),
            label=name.strip(),
            scope="user",
            allow_wildcard=True,
        )
        if self._store is not None:
            await self._store.save_key(rec)
        self._records[rec.key_id] = rec
        return raw_key, rec

    async def rotate_agent_key_async(self, agent_id: str) -> tuple[str, ApiKeyRecord]:
        """Admin-level rotate by agent_id (/api/admin/keys/{agent_id}/rotate)."""
        return await self.issue_key_async(
            agent_id,
            owner_id=None,
            scope="agent_ws",
            replace_admin_agent_keys=True,
        )

    async def rotate_key_by_id_async(
        self,
        key_id: str,
        *,
        owner_id: str | None = None,
    ) -> tuple[str, ApiKeyRecord] | None:
        """Atomically revoke `key_id` (enforcing ownership & active state) and issue replacement."""
        existing: ApiKeyRecord | None = None
        if self._store is not None:
            existing = await self._store.get_key_by_id(key_id)
        if existing is None:
            existing = self._records.get(key_id)
        if existing is None:
            return None
        if owner_id is not None and existing.owner_id != owner_id:
            return None
        if existing.revoked:
            raise KeyAlreadyRevokedError("Cannot rotate an already-revoked API key")

        is_user_key = existing.agent_id == USER_KEY_AGENT_WILDCARD
        raw_key = (
            f"vgk_{secrets.token_urlsafe(32)}"
            if is_user_key
            else f"vgk_{existing.agent_id}_{secrets.token_urlsafe(32)}"
        )
        new_rec = self._build_record(
            existing.agent_id,
            raw_key,
            owner_id=existing.owner_id,
            label=existing.label,
            scope=existing.scope,
            allow_wildcard=is_user_key,
        )

        # Persist atomically to AuthStore BEFORE mutating in-memory cache.
        if self._store is not None:
            old_rec = await self._store.rotate_key(key_id, new_rec, owner_id=owner_id)
            if old_rec is None:
                # Another concurrent request revoked/rotated this key first.
                latest = await self._store.get_key_by_id(key_id)
                if latest is not None:
                    self._records[latest.key_id] = latest
                    if latest.revoked:
                        raise KeyAlreadyRevokedError("API key was already revoked or rotated")
                return None
            self._records[old_rec.key_id] = old_rec
            self._records[new_rec.key_id] = new_rec
            return raw_key, new_rec

        existing.revoked = True
        existing.revoked_at = datetime.now(UTC)
        self._records[existing.key_id] = existing
        self._records[new_rec.key_id] = new_rec
        return raw_key, new_rec

    async def revoke_agent_async(self, agent_id: str, *, admin_only: bool = False) -> bool:
        """Admin-level revoke active keys for `agent_id` (persisting DB mutations first)."""
        clean_agent = validate_agent_id(agent_id)
        changed = False
        now = datetime.now(UTC)
        if self._store is not None:
            count = await self._store.revoke_agent_keys(clean_agent, admin_only=admin_only)
            changed = count > 0
            # Persist any active unpersisted env keys as revoked too.
            for env_rec in self._env_records.values():
                if env_rec.agent_id == clean_agent and not env_rec.revoked:
                    revoked_env = ApiKeyRecord(
                        key_id=env_rec.key_id,
                        agent_id=env_rec.agent_id,
                        owner_id=None,
                        label=env_rec.label,
                        key_prefix=env_rec.key_prefix,
                        key_hash=env_rec.key_hash,
                        scope=env_rec.scope,
                        created_at=env_rec.created_at,
                        revoked=True,
                        revoked_at=now,
                    )
                    await self._store.save_key(revoked_env)
                    changed = True
        local_changed = self.revoke(clean_agent, admin_only=admin_only)
        for env_rec in self._env_records.values():
            if env_rec.agent_id == clean_agent and not env_rec.revoked:
                env_rec.revoked = True
                env_rec.revoked_at = now
        return changed or local_changed

    async def revoke_key_by_id_async(
        self,
        key_id: str,
        *,
        owner_id: str | None = None,
    ) -> bool:
        """Revoke a specific key by `key_id`, persisting to AuthStore before cache update."""
        if self._store is not None:
            revoked = await self._store.revoke_key(key_id, owner_id=owner_id)
            if revoked:
                updated = await self._store.get_key_by_id(key_id)
                if updated is not None:
                    self._records[updated.key_id] = updated
                    if updated.key_id in self._env_records:
                        self._env_records[updated.key_id] = updated
                return True
            # Handle unpersisted env key revocation (when load_from_store wasn't called)
            env_rec = self._env_records.get(key_id)
            if env_rec is not None and not env_rec.revoked and owner_id is None:
                now = datetime.now(UTC)
                revoked_env = ApiKeyRecord(
                    key_id=env_rec.key_id,
                    agent_id=env_rec.agent_id,
                    owner_id=None,
                    label=env_rec.label,
                    key_prefix=env_rec.key_prefix,
                    key_hash=env_rec.key_hash,
                    scope=env_rec.scope,
                    created_at=env_rec.created_at,
                    revoked=True,
                    revoked_at=now,
                )
                await self._store.save_key(revoked_env)
                self._records[key_id] = revoked_env
                self._env_records[key_id] = revoked_env
                return True
            # Sync cache if key exists in store (e.g. already revoked)
            latest = await self._store.get_key_by_id(key_id)
            if latest is not None:
                self._records[latest.key_id] = latest
            return False

        rec = self._records.get(key_id)
        if rec is None or rec.revoked:
            return False
        if owner_id is not None and rec.owner_id != owner_id:
            return False
        rec.revoked = True
        rec.revoked_at = datetime.now(UTC)
        self._records[rec.key_id] = rec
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

    def _find_cached_record(
        self,
        raw_key: str,
        *,
        required_scope: str | None = None,
        pool: dict[str, ApiKeyRecord] | None = None,
    ) -> ApiKeyRecord | None:
        candidate_hash = _hash_key(raw_key.strip())
        records = pool if pool is not None else self._records
        for rec in records.values():
            if (
                not rec.revoked
                and _scope_satisfies(rec.scope, required_scope)
                and hmac.compare_digest(rec.key_hash, candidate_hash)
            ):
                return rec
        return None

    def verify_raw_key(
        self,
        raw_key: str | None,
        *,
        required_scope: str | None = None,
    ) -> str | None:
        if not raw_key:
            return None
        rec = self._find_cached_record(raw_key, required_scope=required_scope)
        return rec.agent_id if rec is not None else None

    def verify_bearer(
        self,
        authorization_header: str | None,
        *,
        required_scope: str | None = None,
    ) -> str | None:
        """Verify `Authorization: Bearer <key>` and return the bound `agent_id`, or None."""
        raw_key = self._extract_raw_key(authorization_header)
        return self.verify_raw_key(raw_key, required_scope=required_scope)

    async def verify_raw_key_record_async(
        self,
        raw_key: str | None,
        *,
        required_scope: str | None = None,
    ) -> ApiKeyRecord | None:
        """Verify raw key against AuthStore (never trusting stale positive cache)."""
        if not raw_key or not raw_key.strip():
            return None
        candidate_hash = _hash_key(raw_key.strip())
        if self._store is not None:
            rec = await self._store.get_key_by_hash(candidate_hash)
            if rec is not None:
                self._records[rec.key_id] = rec
                if rec.key_id in self._env_records:
                    self._env_records[rec.key_id] = rec
                if not rec.revoked and _scope_satisfies(rec.scope, required_scope):
                    return rec
                return None
            # Fall back to env keys only when not yet hydrated into AuthStore
            env_rec = self._find_cached_record(
                raw_key, required_scope=required_scope, pool=self._env_records
            )
            if env_rec is not None:
                local = self._records.get(env_rec.key_id, env_rec)
                if not local.revoked and _scope_satisfies(local.scope, required_scope):
                    return local
            return None

        return self._find_cached_record(raw_key, required_scope=required_scope)

    async def verify_bearer_record_async(
        self,
        authorization_header: str | None,
        *,
        required_scope: str | None = None,
    ) -> ApiKeyRecord | None:
        raw_key = self._extract_raw_key(authorization_header)
        return await self.verify_raw_key_record_async(raw_key, required_scope=required_scope)

    async def verify_raw_key_async(
        self,
        raw_key: str | None,
        *,
        required_scope: str | None = None,
    ) -> str | None:
        rec = await self.verify_raw_key_record_async(raw_key, required_scope=required_scope)
        return rec.agent_id if rec is not None else None

    async def verify_bearer_async(
        self,
        authorization_header: str | None,
        *,
        required_scope: str | None = None,
    ) -> str | None:
        raw_key = self._extract_raw_key(authorization_header)
        return await self.verify_raw_key_async(raw_key, required_scope=required_scope)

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
            # Merge any unpersisted env keys not yet saved to store
            seen = {r.key_id for r in rows}
            combined = list(rows)
            for env_rec in self._env_records.values():
                if env_rec.key_id not in seen:
                    combined.append(self._records.get(env_rec.key_id, env_rec))
            combined.sort(key=lambda r: r.created_at, reverse=True)
            return [r.to_public_dict() for r in combined]
        return self.list_registered(owner_id=owner_id)
