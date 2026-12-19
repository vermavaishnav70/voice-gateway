"""Persistent auth storage (Postgres via asyncpg, plus in-memory fallback for tests/dev)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    owner_id TEXT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    label TEXT NOT NULL DEFAULT '',
    key_prefix TEXT NOT NULL DEFAULT '',
    key_hash TEXT UNIQUE NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_at TIMESTAMPTZ NULL,
    revoked BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_api_keys_owner_id ON api_keys (owner_id);
CREATE INDEX IF NOT EXISTS idx_api_keys_agent_id ON api_keys (agent_id);
CREATE INDEX IF NOT EXISTS idx_api_keys_key_hash ON api_keys (key_hash);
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
    revoked: bool = False
    revoked_at: datetime | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "agent_id": self.agent_id,
            "owner_id": self.owner_id,
            "label": self.label,
            "key_prefix": self.key_prefix,
            "created_at": self.created_at.isoformat(),
            "revoked": self.revoked,
            "revoked_at": self.revoked_at.isoformat() if self.revoked_at else None,
        }


@runtime_checkable
class AuthStore(Protocol):
    async def init(self) -> None: ...
    async def close(self) -> None: ...
    async def create_user(self, email: str, password_hash: str) -> UserRecord: ...
    async def get_user_by_email(self, email: str) -> UserRecord | None: ...
    async def get_user_by_id(self, user_id: str) -> UserRecord | None: ...
    async def save_key(self, record: ApiKeyRecord) -> None: ...
    async def list_keys(self, *, owner_id: str | None = None) -> list[ApiKeyRecord]: ...
    async def get_key_by_id(self, key_id: str) -> ApiKeyRecord | None: ...
    async def get_key_by_hash(self, key_hash: str) -> ApiKeyRecord | None: ...
    async def revoke_key(self, key_id: str, *, owner_id: str | None = None) -> bool: ...
    async def revoke_agent_keys(self, agent_id: str, *, owner_id: str | None = None) -> int: ...


class MemoryAuthStore:
    """In-memory AuthStore used when DATABASE_URL is unset or in unit tests."""

    def __init__(self) -> None:
        self._users_by_id: dict[str, UserRecord] = {}
        self._users_by_email: dict[str, UserRecord] = {}
        self._keys_by_id: dict[str, ApiKeyRecord] = {}

    async def init(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def create_user(self, email: str, password_hash: str) -> UserRecord:
        norm = email.strip().lower()
        if norm in self._users_by_email:
            raise DuplicateEmailError("An account with this email already exists")
        rec = UserRecord(
            user_id=f"usr_{uuid.uuid4().hex[:12]}",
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
        if rec is None:
            return False
        if owner_id is not None and rec.owner_id != owner_id:
            return False
        rec.revoked = True
        rec.revoked_at = datetime.now(UTC)
        return True

    async def revoke_agent_keys(self, agent_id: str, *, owner_id: str | None = None) -> int:
        count = 0
        now = datetime.now(UTC)
        for rec in self._keys_by_id.values():
            if rec.agent_id != agent_id or rec.revoked:
                continue
            if owner_id is not None and rec.owner_id != owner_id:
                continue
            rec.revoked = True
            rec.revoked_at = now
            count += 1
        return count


class PostgresAuthStore:
    """Postgres-backed AuthStore using asyncpg connection pooling."""

    def __init__(self, dsn: str, *, pool: Any | None = None) -> None:
        self._dsn = dsn
        self._pool: Any | None = pool
        self._owns_pool = pool is None

    async def init(self) -> None:
        if self._pool is None:
            import asyncpg

            self._pool = await asyncpg.create_pool(dsn=self._dsn, min_size=1, max_size=5)
        async with self._pool.acquire() as conn:
            await conn.execute(SCHEMA_SQL)

    async def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
            self._pool = None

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
        return ApiKeyRecord(
            key_id=str(row["key_id"]),
            agent_id=str(row["agent_id"]),
            owner_id=str(row["owner_id"]) if row["owner_id"] is not None else None,
            label=str(row["label"] or ""),
            key_prefix=str(row["key_prefix"] or ""),
            key_hash=str(row["key_hash"]),
            created_at=row["created_at"],
            revoked=bool(row["revoked"]),
            revoked_at=row["revoked_at"],
        )

    async def create_user(self, email: str, password_hash: str) -> UserRecord:
        assert self._pool is not None
        norm = email.strip().lower()
        user_id = f"usr_{uuid.uuid4().hex[:12]}"
        now = datetime.now(UTC)
        async with self._pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    """
                    INSERT INTO users (user_id, email, password_hash, created_at)
                    VALUES ($1, $2, $3, $4)
                    RETURNING user_id, email, password_hash, created_at
                    """,
                    user_id,
                    norm,
                    password_hash,
                    now,
                )
            except Exception as exc:
                if "unique" in str(exc).lower() or type(exc).__name__ == "UniqueViolationError":
                    raise DuplicateEmailError("An account with this email already exists") from exc
                raise
        return self._row_to_user(row)

    async def get_user_by_email(self, email: str) -> UserRecord | None:
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT user_id, email, password_hash, created_at FROM users WHERE email = $1",
                email.strip().lower(),
            )
        return self._row_to_user(row) if row is not None else None

    async def get_user_by_id(self, user_id: str) -> UserRecord | None:
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT user_id, email, password_hash, created_at FROM users WHERE user_id = $1",
                user_id,
            )
        return self._row_to_user(row) if row is not None else None

    async def save_key(self, record: ApiKeyRecord) -> None:
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, agent_id, owner_id, label, key_prefix,
                    key_hash, created_at, revoked_at, revoked
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                ON CONFLICT (key_id) DO UPDATE SET
                    revoked = EXCLUDED.revoked,
                    revoked_at = EXCLUDED.revoked_at,
                    label = EXCLUDED.label
                """,
                record.key_id,
                record.agent_id,
                record.owner_id,
                record.label,
                record.key_prefix,
                record.key_hash,
                record.created_at,
                record.revoked_at,
                record.revoked,
            )

    async def list_keys(self, *, owner_id: str | None = None) -> list[ApiKeyRecord]:
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            if owner_id is not None:
                rows = await conn.fetch(
                    """
                    SELECT key_id, agent_id, owner_id, label, key_prefix,
                           key_hash, created_at, revoked_at, revoked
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
                           key_hash, created_at, revoked_at, revoked
                    FROM api_keys
                    ORDER BY created_at DESC
                    """
                )
        return [self._row_to_key(r) for r in rows]

    async def get_key_by_id(self, key_id: str) -> ApiKeyRecord | None:
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT key_id, agent_id, owner_id, label, key_prefix,
                       key_hash, created_at, revoked_at, revoked
                FROM api_keys
                WHERE key_id = $1
                """,
                key_id,
            )
        return self._row_to_key(row) if row is not None else None

    async def get_key_by_hash(self, key_hash: str) -> ApiKeyRecord | None:
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT key_id, agent_id, owner_id, label, key_prefix,
                       key_hash, created_at, revoked_at, revoked
                FROM api_keys
                WHERE key_hash = $1
                """,
                key_hash,
            )
        return self._row_to_key(row) if row is not None else None

    async def revoke_key(self, key_id: str, *, owner_id: str | None = None) -> bool:
        assert self._pool is not None
        now = datetime.now(UTC)
        async with self._pool.acquire() as conn:
            if owner_id is not None:
                result = await conn.execute(
                    """
                    UPDATE api_keys
                    SET revoked = TRUE, revoked_at = $1
                    WHERE key_id = $2 AND owner_id = $3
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
                    WHERE key_id = $2
                    """,
                    now,
                    key_id,
                )
        return not str(result).endswith(" 0")

    async def revoke_agent_keys(self, agent_id: str, *, owner_id: str | None = None) -> int:
        assert self._pool is not None
        now = datetime.now(UTC)
        async with self._pool.acquire() as conn:
            if owner_id is not None:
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
