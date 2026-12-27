"""User session access control and concurrency limits (Gate 5)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections.abc import Callable
from dataclasses import dataclass


class SessionAccessError(Exception):
    """Raised when a session token is missing, invalid, expired, or mismatched."""


class SessionLimitError(Exception):
    """Raised when global or per-client concurrency limits are exceeded."""


class SessionConflictError(Exception):
    """Raised when a session operation conflicts with current session state (HTTP 409)."""


@dataclass(frozen=True)
class SessionTokenClaims:
    session_id: str
    agent_id: str
    client_id: str
    exp: int


class SessionAccessManager:
    """Issues and verifies domain-separated HMAC-SHA256 signed session tokens."""

    def __init__(
        self,
        signing_secret: str,
        *,
        ttl_s: int = 3600,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not signing_secret:
            raise ValueError("signing_secret must be non-empty")
        self._secret = signing_secret.encode("utf-8")
        self._ttl_s = ttl_s
        self._clock = clock or time.time

    def _sign(self, body: str) -> str:
        return hmac.new(
            self._secret,
            f"session:{body}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()

    def issue(self, *, session_id: str, agent_id: str, client_id: str) -> tuple[str, int]:
        exp = int(self._clock()) + self._ttl_s
        payload = {
            "scope": "session",
            "sid": session_id,
            "aid": agent_id,
            "cid": client_id,
            "exp": exp,
        }
        body = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).decode("ascii")
        sig = self._sign(body)
        return f"{body}.{sig}", exp

    def verify(
        self,
        token: str | None,
        *,
        expected_session_id: str | None = None,
    ) -> SessionTokenClaims:
        if not token or "." not in token:
            raise SessionAccessError("Missing or malformed session token")
        body, sig = token.rsplit(".", 1)
        expected_sig = self._sign(body)
        if not hmac.compare_digest(sig, expected_sig):
            raise SessionAccessError("Invalid session token signature")
        try:
            padded = body + "=" * (-len(body) % 4)
            data = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        except Exception as exc:
            raise SessionAccessError("Corrupt session token payload") from exc

        if data.get("scope") != "session":
            raise SessionAccessError("Invalid session token scope")

        exp = int(data.get("exp", 0))
        if int(self._clock()) > exp:
            raise SessionAccessError("Session token expired")

        claims = SessionTokenClaims(
            session_id=str(data["sid"]),
            agent_id=str(data["aid"]),
            client_id=str(data["cid"]),
            exp=exp,
        )
        if expected_session_id is not None and claims.session_id != expected_session_id:
            raise SessionAccessError("Session token does not grant access to this session")
        return claims
