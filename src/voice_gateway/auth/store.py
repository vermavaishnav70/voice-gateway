"""Persistent auth storage (Postgres via asyncpg, plus in-memory fallback for tests/dev)."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Advisory lock key used to serialize DDL initialization across rolling deploys.
_SCHEMA_ADVISORY_LOCK_KEY = 7860202601

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_lower ON users (LOWER(email));

CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    owner_id TEXT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    label TEXT NOT NULL DEFAULT '',
    key_prefix TEXT NOT NULL DEFAULT '',
    key_hash TEXT UNIQUE NOT NULL,
    scope TEXT NOT NULL DEFAULT 'session',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_at TIMESTAMPTZ NULL,
    revoked BOOLEAN NOT NULL DEFAULT FALSE
);

ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT 'session';
ALTER TABLE api_keys DROP CONSTRAINT IF EXISTS api_keys_scope_check;
ALTER TABLE api_keys ADD CONSTRAINT api_keys_scope_check
    CHECK (scope IN ('user', 'session', 'agent_ws'));

CREATE INDEX IF NOT EXISTS idx_api_keys_owner_id ON api_keys (owner_id);
CREATE INDEX IF NOT EXISTS idx_api_keys_agent_id ON api_keys (agent_id);

CREATE TABLE IF NOT EXISTS revoked_console_tokens (
    jti TEXT PRIMARY KEY,
    expires_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_revoked_console_tokens_exp
    ON revoked_console_tokens (expires_at);
"""


class DuplicateEmailError(Exception):
    """Raised when attempting to register an email that already exists."""


@dataclass
class UserRecord:
    user_id: str
    email: str
    password_hash: str
    created_at: datetime


@dataclass
class ApiKeyRecord:
    key_id: str
    agent_id: str
    key_hash: str
    created_at: datetime
    owner_id: str | None = None
    label: str = ""
    key_prefix: str = ""
    scope: str = "session"
    revoked: bool = False
    revoked_at: datetime | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "name": self.label,
            "agent_id": self.agent_id,
            "owner_id": self.owner_id,
            "label": self.label,
            "key_prefix": self.key_prefix,
            "scope": self.scope,
            "created_at": self.created_at.isoformat(),
            "revoked": self.revoked,
            "revoked_at": self.revoked_at.isoformat() if self.revoked_at else None,
        }


@runtime_checkable
class AuthStore(Protocol):
    async def init(self) -> None: ...
    async def close(self) -> None: ...
    async def ping(self) -> None: ...
    async def create_user(
        self, email: str, password_hash: str, *, user_id: str | None = None
    ) -> UserRecord: ...
    async def get_user_by_email(self, email: str) -> UserRecord | None: ...
    async def get_user_by_id(self, user_id: str) -> UserRecord | None: ...
    async def save_key(self, record: ApiKeyRecord) -> None: ...
    async def list_keys(self, *, owner_id: str | None = None) -> list[ApiKeyRecord]: ...
    async def get_key_by_id(self, key_id: str) -> ApiKeyRecord | None: ...
    async def get_key_by_hash(self, key_hash: str) -> ApiKeyRecord | None: ...
    async def revoke_key(self, key_id: str, *, owner_id: str | None = None) -> bool: ...
    async def revoke_agent_keys(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        admin_only: bool = False,
    ) -> int: ...
    async def rotate_key(
        self,
        old_key_id: str,
        new_record: ApiKeyRecord,
        *,
        owner_id: str | None = None,
    ) -> ApiKeyRecord | None: ...
    async def replace_admin_agent_key(self, new_record: ApiKeyRecord) -> int: ...
    async def revoke_console_token(self, jti: str, expires_at: datetime) -> None: ...
    async def is_console_token_revoked(self, jti: str) -> bool: ...


class MemoryAuthStore:
    """In-memory AuthStore used when DATABASE_URL is unset or in unit tests."""

    def __init__(self) -> None:
        self._users_by_id: dict[str, UserRecord] = {}
        self._users_by_email: dict[str, UserRecord] = {}
        self._keys_by_id: dict[str, ApiKeyRecord] = {}
        self._revoked_console_tokens: dict[str, datetime] = {}

    async def init(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ping(self) -> None:
        return None

    async def create_user(
        self, email: str, password_hash: str, *, user_id: str | None = None
    ) -> UserRecord:
        norm = email.strip().lower()
        if norm in self._users_by_email:
            raise DuplicateEmailError("An account with this email already exists")
        rec = UserRecord(
            user_id=user_id or f"usr_{secrets.token_hex(16)}",
            email=norm,
            password_hash=password_hash,
            created_at=datetime.now(UTC),
        )
        self._users_by_id[rec.user_id] = rec
        self._users_by_email[norm] = rec
        return rec

    async def get_user_by_email(self, email: str) -> UserRecord | None:
        return self._users_by_email.get(email.strip().lower())

    async def get_user_by_id(self, user_id: str) -> UserRecord | None:
        return self._users_by_id.get(user_id)

    async def save_key(self, record: ApiKeyRecord) -> None:
        self._keys_by_id[record.key_id] = record

    async def list_keys(self, *, owner_id: str | None = None) -> list[ApiKeyRecord]:
        items = list(self._keys_by_id.values())
        if owner_id is not None:
            items = [k for k in items if k.owner_id == owner_id]
        items.sort(key=lambda r: r.created_at, reverse=True)
        return items

    async def get_key_by_id(self, key_id: str) -> ApiKeyRecord | None:
        return self._keys_by_id.get(key_id)

    async def get_key_by_hash(self, key_hash: str) -> ApiKeyRecord | None:
        for rec in self._keys_by_id.values():
            if rec.key_hash == key_hash:
                return rec
        return None

    async def revoke_key(self, key_id: str, *, owner_id: str | None = None) -> bool:
        rec = self._keys_by_id.get(key_id)
        if rec is None or rec.revoked:
            return False
        if owner_id is not None and rec.owner_id != owner_id:
            return False
        rec.revoked = True
        rec.revoked_at = datetime.now(UTC)
        return True

    async def revoke_agent_keys(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        admin_only: bool = False,
    ) -> int:
        count = 0
        now = datetime.now(UTC)
        for rec in self._keys_by_id.values():
            if rec.agent_id != agent_id or rec.revoked:
                continue
            if admin_only and rec.owner_id is not None:
                continue
            if not admin_only and owner_id is not None and rec.owner_id != owner_id:
                continue
            rec.revoked = True
            rec.revoked_at = now
            count += 1
        return count

    async def rotate_key(
        self,
        old_key_id: str,
        new_record: ApiKeyRecord,
        *,
        owner_id: str | None = None,
    ) -> ApiKeyRecord | None:
        existing = self._keys_by_id.get(old_key_id)
        if existing is None or existing.revoked:
            return None
        if owner_id is not None and existing.owner_id != owner_id:
            return None
        existing.revoked = True
        existing.revoked_at = datetime.now(UTC)
        self._keys_by_id[new_record.key_id] = new_record
        return existing

    async def replace_admin_agent_key(self, new_record: ApiKeyRecord) -> int:
        count = await self.revoke_agent_keys(new_record.agent_id, admin_only=True)
        self._keys_by_id[new_record.key_id] = new_record
        return count

    async def revoke_console_token(self, jti: str, expires_at: datetime) -> None:
        now = datetime.now(UTC)
        expired = [k for k, exp in self._revoked_console_tokens.items() if exp < now]
        for k in expired:
            self._revoked_console_tokens.pop(k, None)
        if jti and expires_at >= now:
            self._revoked_console_tokens[jti] = expires_at

    async def is_console_token_revoked(self, jti: str) -> bool:
        if not jti:
            return False
        exp = self._revoked_console_tokens.get(jti)
        if exp is None:
            return False
        if exp < datetime.now(UTC):
            self._revoked_console_tokens.pop(jti, None)
            return False
        return True


def _prepare_asyncpg_pool_kwargs(dsn: str) -> dict[str, Any]:
    """Normalize Neon/Supabase DSNs and disable prepared-statement cache on poolers."""
    parts = urlsplit(dsn)
    host = (parts.hostname or "").lower()
    is_pooler = "-pooler." in host or "pooler.supabase.com" in host or parts.port == 6543

    query_items = parse_qsl(parts.query, keep_blank_values=True)
    # asyncpg 0.30 does not accept libpq's channel_binding parameter in DSNs
    filtered = [(k, v) for k, v in query_items if k.lower() != "channel_binding"]
    clean_dsn = urlunsplit(parts._replace(query=urlencode(filtered)))

    kwargs: dict[str, Any] = {
        "dsn": clean_dsn,
        "min_size": 1,
        "max_size": 15,
        "timeout": 10,
        "command_timeout": 10,
        "max_inactive_connection_lifetime": 300,
    }
    if is_pooler:
        # PgBouncer transaction mode (Neon pooler / Supabase :6543) breaks cached statements
        kwargs["statement_cache_size"] = 0
    return kwargs


class PostgresAuthStore:
    """Postgres-backed AuthStore using asyncpg connection pooling."""

    def __init__(self, dsn: str, *, pool: Any | None = None) -> None:
        self._dsn = dsn
        self._pool: Any | None = pool
        self._owns_pool = pool is None

    def _require_pool(self) -> Any:
        if self._pool is None:
            raise RuntimeError("PostgresAuthStore is not initialized; call init() first")
        return self._pool

    async def init(self) -> None:
        if self._pool is None:
            import asyncpg

            self._pool = await asyncpg.create_pool(**_prepare_asyncpg_pool_kwargs(self._dsn))
        async with self._require_pool().acquire() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", _SCHEMA_ADVISORY_LOCK_KEY)
            await conn.execute(SCHEMA_SQL)

    async def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
            self._pool = None

    async def ping(self) -> None:
        async with self._require_pool().acquire() as conn:
            await conn.fetchval("SELECT 1")

    @staticmethod
    def _row_to_user(row: Any) -> UserRecord:
        return UserRecord(
            user_id=str(row["user_id"]),
            email=str(row["email"]),
            password_hash=str(row["password_hash"]),
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_key(row: Any) -> ApiKeyRecord:
        scope = "session"
        try:
            raw_scope = row["scope"]
            if raw_scope:
                scope = str(raw_scope)
        except (KeyError, IndexError):
            scope = "session"
        return ApiKeyRecord(
            key_id=str(row["key_id"]),
            agent_id=str(row["agent_id"]),
            owner_id=str(row["owner_id"]) if row["owner_id"] is not None else None,
            label=str(row["label"] or ""),
            key_prefix=str(row["key_prefix"] or ""),
            key_hash=str(row["key_hash"]),
            scope=scope,
            created_at=row["created_at"],
            revoked=bool(row["revoked"]),
            revoked_at=row["revoked_at"],
        )

    async def create_user(
        self, email: str, password_hash: str, *, user_id: str | None = None
    ) -> UserRecord:
        pool = self._require_pool()
        norm = email.strip().lower()
        resolved_user_id = user_id or f"usr_{secrets.token_hex(16)}"
        now = datetime.now(UTC)
        async with pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    """
                    INSERT INTO users (user_id, email, password_hash, created_at)
                    VALUES ($1, $2, $3, $4)
                    RETURNING user_id, email, password_hash, created_at
                    """,
                    resolved_user_id,
                    norm,
                    password_hash,
                    now,
                )
            except Exception as exc:
                is_unique = type(exc).__name__ == "UniqueViolationError"
                constraint = getattr(exc, "constraint_name", None)
                if is_unique and constraint in (None, "users_email_key", "idx_users_email_lower"):
                    raise DuplicateEmailError("An account with this email already exists") from exc
                raise
        return self._row_to_user(row)

    async def get_user_by_email(self, email: str) -> UserRecord | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT user_id, email, password_hash, created_at FROM users WHERE email = $1",
                email.strip().lower(),
            )
        return self._row_to_user(row) if row is not None else None

    async def get_user_by_id(self, user_id: str) -> UserRecord | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT user_id, email, password_hash, created_at FROM users WHERE user_id = $1",
                user_id,
            )
        return self._row_to_user(row) if row is not None else None

    async def save_key(self, record: ApiKeyRecord) -> None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, agent_id, owner_id, label, key_prefix,
                    key_hash, scope, created_at, revoked_at, revoked
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                ON CONFLICT (key_id) DO UPDATE SET
                    revoked = EXCLUDED.revoked,
                    revoked_at = EXCLUDED.revoked_at,
                    label = EXCLUDED.label,
                    scope = EXCLUDED.scope
                """,
                record.key_id,
                record.agent_id,
                record.owner_id,
                record.label,
                record.key_prefix,
                record.key_hash,
                record.scope,
                record.created_at,
                record.revoked_at,
                record.revoked,
            )

    async def list_keys(self, *, owner_id: str | None = None) -> list[ApiKeyRecord]:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            if owner_id is not None:
                rows = await conn.fetch(
                    """
                    SELECT key_id, agent_id, owner_id, label, key_prefix,
                           key_hash, scope, created_at, revoked_at, revoked
                    FROM api_keys
                    WHERE owner_id = $1
                    ORDER BY created_at DESC
                    """,
                    owner_id,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT key_id, agent_id, owner_id, label, key_prefix,
                           key_hash, scope, created_at, revoked_at, revoked
                    FROM api_keys
                    ORDER BY created_at DESC
                    """
                )
        return [self._row_to_key(r) for r in rows]

    async def get_key_by_id(self, key_id: str) -> ApiKeyRecord | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT key_id, agent_id, owner_id, label, key_prefix,
                       key_hash, scope, created_at, revoked_at, revoked
                FROM api_keys
                WHERE key_id = $1
                """,
                key_id,
            )
        return self._row_to_key(row) if row is not None else None

    async def get_key_by_hash(self, key_hash: str) -> ApiKeyRecord | None:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT key_id, agent_id, owner_id, label, key_prefix,
                       key_hash, scope, created_at, revoked_at, revoked
                FROM api_keys
                WHERE key_hash = $1
                """,
                key_hash,
            )
        return self._row_to_key(row) if row is not None else None

    async def revoke_key(self, key_id: str, *, owner_id: str | None = None) -> bool:
        pool = self._require_pool()
        now = datetime.now(UTC)
        async with pool.acquire() as conn:
            if owner_id is not None:
                result = await conn.execute(
                    """
                    UPDATE api_keys
                    SET revoked = TRUE, revoked_at = $1
                    WHERE key_id = $2 AND owner_id = $3 AND revoked = FALSE
                    """,
                    now,
                    key_id,
                    owner_id,
                )
            else:
                result = await conn.execute(
                    """
                    UPDATE api_keys
                    SET revoked = TRUE, revoked_at = $1
                    WHERE key_id = $2 AND revoked = FALSE
                    """,
                    now,
                    key_id,
                )
        return not str(result).endswith(" 0")

    async def revoke_agent_keys(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        admin_only: bool = False,
    ) -> int:
        pool = self._require_pool()
        now = datetime.now(UTC)
        async with pool.acquire() as conn:
            if admin_only:
                result = await conn.execute(
                    """
                    UPDATE api_keys
                    SET revoked = TRUE, revoked_at = $1
                    WHERE agent_id = $2 AND owner_id IS NULL AND revoked = FALSE
                    """,
                    now,
                    agent_id,
                )
            elif owner_id is not None:
                result = await conn.execute(
                    """
                    UPDATE api_keys
                    SET revoked = TRUE, revoked_at = $1
                    WHERE agent_id = $2 AND owner_id = $3 AND revoked = FALSE
                    """,
                    now,
                    agent_id,
                    owner_id,
                )
            else:
                result = await conn.execute(
                    """
                    UPDATE api_keys
                    SET revoked = TRUE, revoked_at = $1
                    WHERE agent_id = $2 AND revoked = FALSE
                    """,
                    now,
                    agent_id,
                )
        try:
            return int(str(result).split()[-1])
        except (IndexError, ValueError):
            return 0

    async def rotate_key(
        self,
        old_key_id: str,
        new_record: ApiKeyRecord,
        *,
        owner_id: str | None = None,
    ) -> ApiKeyRecord | None:
        pool = self._require_pool()
        now = datetime.now(UTC)
        async with pool.acquire() as conn, conn.transaction():
            if owner_id is not None:
                old_row = await conn.fetchrow(
                    """
                    UPDATE api_keys
                    SET revoked = TRUE, revoked_at = $1
                    WHERE key_id = $2 AND owner_id = $3 AND revoked = FALSE
                    RETURNING key_id, agent_id, owner_id, label, key_prefix,
                              key_hash, scope, created_at, revoked_at, revoked
                    """,
                    now,
                    old_key_id,
                    owner_id,
                )
            else:
                old_row = await conn.fetchrow(
                    """
                    UPDATE api_keys
                    SET revoked = TRUE, revoked_at = $1
                    WHERE key_id = $2 AND revoked = FALSE
                    RETURNING key_id, agent_id, owner_id, label, key_prefix,
                              key_hash, scope, created_at, revoked_at, revoked
                    """,
                    now,
                    old_key_id,
                )
            if old_row is None:
                return None
            await conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, agent_id, owner_id, label, key_prefix,
                    key_hash, scope, created_at, revoked_at, revoked
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                """,
                new_record.key_id,
                new_record.agent_id,
                new_record.owner_id,
                new_record.label,
                new_record.key_prefix,
                new_record.key_hash,
                new_record.scope,
                new_record.created_at,
                new_record.revoked_at,
                new_record.revoked,
            )
        return self._row_to_key(old_row)

    async def replace_admin_agent_key(self, new_record: ApiKeyRecord) -> int:
        pool = self._require_pool()
        now = datetime.now(UTC)
        async with pool.acquire() as conn, conn.transaction():
            result = await conn.execute(
                """
                UPDATE api_keys
                SET revoked = TRUE, revoked_at = $1
                WHERE agent_id = $2 AND owner_id IS NULL AND revoked = FALSE
                """,
                now,
                new_record.agent_id,
            )
            await conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, agent_id, owner_id, label, key_prefix,
                    key_hash, scope, created_at, revoked_at, revoked
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                """,
                new_record.key_id,
                new_record.agent_id,
                new_record.owner_id,
                new_record.label,
                new_record.key_prefix,
                new_record.key_hash,
                new_record.scope,
                new_record.created_at,
                new_record.revoked_at,
                new_record.revoked,
            )
        try:
            return int(str(result).split()[-1])
        except (IndexError, ValueError):
            return 0

    async def revoke_console_token(self, jti: str, expires_at: datetime) -> None:
        if not jti:
            return
        pool = self._require_pool()
        now = datetime.now(UTC)
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM revoked_console_tokens WHERE expires_at < $1", now)
            await conn.execute(
                """
                INSERT INTO revoked_console_tokens (jti, expires_at)
                VALUES ($1, $2)
                ON CONFLICT (jti) DO NOTHING
                """,
                jti,
                expires_at,
            )

    async def is_console_token_revoked(self, jti: str) -> bool:
        if not jti:
            return False
        pool = self._require_pool()
        now = datetime.now(UTC)
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT jti FROM revoked_console_tokens WHERE jti = $1 AND expires_at >= $2",
                jti,
                now,
            )
        return row is not None
