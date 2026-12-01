"""Scoped agent API key management (register, verify, rotate, revoke)."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


@dataclass
class AgentKeyRecord:
    agent_id: str
    key_id: str
    key_hash: str
    created_at: datetime
    revoked: bool = False


class AgentKeyManager:
    """Issues, verifies, rotates, and revokes bearer keys scoped to one `agent_id`.

    Raw keys are never stored in memory or logs after issuance — only SHA-256
    hashes are kept, verified in constant time via `hmac.compare_digest`.
    """

    def __init__(self, initial_keys: dict[str, str] | None = None) -> None:
        self._records: dict[str, AgentKeyRecord] = {}  # agent_id -> active record
        for agent_id, raw_key in (initial_keys or {}).items():
            self.register_existing_key(agent_id, raw_key)

    def register_existing_key(self, agent_id: str, raw_key: str) -> AgentKeyRecord:
        if not agent_id or not raw_key:
            raise ValueError("agent_id and key must be non-empty")
        rec = AgentKeyRecord(
            agent_id=agent_id,
            key_id=secrets.token_hex(6),
            key_hash=_hash_key(raw_key),
            created_at=datetime.now(UTC),
            revoked=False,
        )
        self._records[agent_id] = rec
        return rec

    def issue_key(self, agent_id: str) -> tuple[str, AgentKeyRecord]:
        """Issue a new random key tied strictly to `agent_id`."""
        raw_key = f"vgk_{agent_id}_{secrets.token_urlsafe(32)}"
        rec = self.register_existing_key(agent_id, raw_key)
        return raw_key, rec

    def rotate_key(self, agent_id: str) -> tuple[str, AgentKeyRecord]:
        """Atomically issue a replacement key and invalidate the previous one."""
        return self.issue_key(agent_id)

    def revoke(self, agent_id: str) -> bool:
        rec = self._records.get(agent_id)
        if rec is None:
            return False
        rec.revoked = True
        return True

    def verify_bearer(self, authorization_header: str | None) -> str | None:
        """Verify `Authorization: Bearer <key>` and return the bound `agent_id`, or None."""
        if not authorization_header:
            return None
        parts = authorization_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        raw_key = parts[1].strip()
        if not raw_key:
            return None
        candidate_hash = _hash_key(raw_key)
        for agent_id, rec in self._records.items():
            if not rec.revoked and hmac.compare_digest(rec.key_hash, candidate_hash):
                return agent_id
        return None

    def list_registered(self) -> list[dict[str, str | bool]]:
        return [
            {
                "agent_id": rec.agent_id,
                "key_id": rec.key_id,
                "created_at": rec.created_at.isoformat(),
                "revoked": rec.revoked,
            }
            for rec in self._records.values()
        ]
