"""Password hashing (scrypt) and HMAC-SHA256 signed console session cookies."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass

CONSOLE_COOKIE_NAME = "vg_console_session"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


def normalize_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not cleaned or len(cleaned) > 254 or not _EMAIL_RE.match(cleaned):
        raise ValueError("Please enter a valid email address")
    return cleaned


def hash_password(password: str) -> str:
    """Hash a password with salted scrypt (stdlib, memory-hard)."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long")
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored `scrypt$...` hash in constant time."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
    except ValueError:
        return False
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        dklen=len(expected),
    )
    return hmac.compare_digest(derived, expected)


@dataclass(frozen=True)
class ConsoleSessionClaims:
    user_id: str
    email: str
    exp: int


class ConsoleSessionManager:
    """Issues and verifies HMAC-SHA256 signed tokens for HttpOnly console cookies."""

    def __init__(
        self,
        signing_secret: str,
        *,
        ttl_s: int = 604800,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not signing_secret:
            raise ValueError("Console signing secret must be non-empty")
        self._secret = signing_secret.encode("utf-8")
        self._ttl_s = ttl_s
        self._clock = clock or time.time

    def _sign(self, payload_b64: str) -> str:
        return hmac.new(
            self._secret,
            f"console:{payload_b64}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()

    def issue(self, *, user_id: str, email: str) -> tuple[str, int]:
        exp = int(self._clock()) + self._ttl_s
        payload = json.dumps(
            {"scope": "console", "uid": user_id, "email": email, "exp": exp},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        b64 = base64.urlsafe_b64encode(payload).decode("ascii")
        sig = self._sign(b64)
        return f"{b64}.{sig}", exp

    def verify(self, token: str | None) -> ConsoleSessionClaims | None:
        if not token or "." not in token:
            return None
        b64, sig = token.rsplit(".", 1)
        expected = self._sign(b64)
        if not hmac.compare_digest(sig, expected):
            return None
        try:
            data = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")))
            if data.get("scope") != "console":
                return None
            claims = ConsoleSessionClaims(
                user_id=str(data["uid"]),
                email=str(data["email"]),
                exp=int(data["exp"]),
            )
        except Exception:
            return None
        if int(self._clock()) > claims.exp:
            return None
        return claims
