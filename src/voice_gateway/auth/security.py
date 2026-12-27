"""Password hashing (scrypt), sliding-window rate limiting, and console session cookies."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import math
import re
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from weakref import WeakKeyDictionary

CONSOLE_COOKIE_NAME = "vg_console_session"

# Strict RFC-style email pattern: rejects whitespace, control chars, angle brackets, etc.
_EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_MAX_PASSWORD_LENGTH = 256

# Valid scrypt hash used for constant-time dummy verification when a login email is unknown.
DUMMY_PASSWORD_HASH = (
    f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}$" + ("00" * 16) + "$" + ("00" * _SCRYPT_DKLEN)
)

_LOOP_SCRYPT_SEMAPHORES: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    WeakKeyDictionary()
)


def _get_default_scrypt_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _LOOP_SCRYPT_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(4)
        _LOOP_SCRYPT_SEMAPHORES[loop] = sem
    return sem


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def normalize_email(email: str) -> str:
    raw = email or ""
    if _has_control_chars(raw):
        raise ValueError("Please enter a valid email address")
    cleaned = raw.strip().lower()
    if not cleaned or len(cleaned) > 254 or ".." in cleaned or not _EMAIL_RE.match(cleaned):
        raise ValueError("Please enter a valid email address")
    local, domain = cleaned.split("@", 1)
    if local.startswith(".") or local.endswith("."):
        raise ValueError("Please enter a valid email address")
    tld = domain.rsplit(".", 1)[-1]
    if len(tld) < 2:
        raise ValueError("Please enter a valid email address")
    return cleaned


def hash_password(password: str) -> str:
    """Hash a password with salted scrypt (stdlib, memory-hard)."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long")
    if len(password) > _MAX_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at most {_MAX_PASSWORD_LENGTH} characters long")
    if not password.strip():
        raise ValueError("Password cannot be whitespace only")
    if _has_control_chars(password):
        raise ValueError("Password contains invalid control characters")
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
    if not password or not stored_hash or len(password) > _MAX_PASSWORD_LENGTH:
        return False
    if _has_control_chars(password):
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


async def hash_password_async(
    password: str,
    *,
    semaphore: asyncio.Semaphore | None = None,
) -> str:
    """Run scrypt password hashing off the event loop with bounded concurrency."""
    sem = semaphore or _get_default_scrypt_semaphore()
    async with sem:
        return await asyncio.to_thread(hash_password, password)


async def verify_password_async(
    password: str,
    stored_hash: str,
    *,
    semaphore: asyncio.Semaphore | None = None,
) -> bool:
    """Run scrypt password verification off the event loop with bounded concurrency."""
    sem = semaphore or _get_default_scrypt_semaphore()
    async with sem:
        return await asyncio.to_thread(verify_password, password, stored_hash)


class SlidingWindowRateLimiter:
    """Bounded in-memory sliding-window rate limiter keyed by IP / account."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        max_keys: int = 10_000,
    ) -> None:
        self._clock = clock or time.monotonic
        self._max_keys = max_keys
        self._hits: dict[str, deque[float]] = {}

    def _prune_stale(self, now: float, window_s: float) -> None:
        cutoff = now - window_s
        stale = [k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
        for k in stale:
            self._hits.pop(k, None)
        if len(self._hits) > self._max_keys:
            # Evict oldest keys by most-recent hit timestamp
            ordered = sorted(self._hits.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)
            for k, _ in ordered[: len(self._hits) - self._max_keys]:
                self._hits.pop(k, None)

    def check(self, key: str, *, limit: int, window_s: float) -> tuple[bool, int]:
        """Record a hit if under `limit` within `window_s`. Returns `(allowed, retry_after_s)`."""
        if limit <= 0 or window_s <= 0:
            return True, 0
        now = self._clock()
        if len(self._hits) >= self._max_keys:
            self._prune_stale(now, window_s)
        dq = self._hits.setdefault(key, deque())
        cutoff = now - window_s
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if len(dq) >= limit:
            retry_after = max(1, math.ceil((dq[0] + window_s) - now))
            return False, retry_after
        dq.append(now)
        return True, 0

    def reset(self) -> None:
        self._hits.clear()


@dataclass(frozen=True)
class ConsoleSessionClaims:
    user_id: str
    email: str
    exp: int
    jti: str = ""


class ConsoleSessionManager:
    """Issues, verifies, and revokes HMAC-SHA256 signed tokens for HttpOnly console cookies."""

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
        self._revoked_jtis: dict[str, int] = {}

    def _sign(self, payload_b64: str) -> str:
        return hmac.new(
            self._secret,
            f"console:{payload_b64}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()

    def _prune_revoked(self, now: int) -> None:
        expired = [jti for jti, exp in self._revoked_jtis.items() if exp < now]
        for jti in expired:
            self._revoked_jtis.pop(jti, None)

    def issue(self, *, user_id: str, email: str) -> tuple[str, int]:
        exp = int(self._clock()) + self._ttl_s
        jti = secrets.token_hex(16)
        payload = json.dumps(
            {"scope": "console", "uid": user_id, "email": email, "exp": exp, "jti": jti},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        b64 = base64.urlsafe_b64encode(payload).decode("ascii")
        sig = self._sign(b64)
        return f"{b64}.{sig}", exp

    def revoke_jti(self, jti: str, exp: int) -> None:
        if not jti:
            return
        now = int(self._clock())
        self._prune_revoked(now)
        if exp >= now:
            self._revoked_jtis[jti] = exp

    def revoke_token(self, token: str | None) -> ConsoleSessionClaims | None:
        """Verify and revoke a console session token; returns its claims if valid."""
        claims = self.verify(token)
        if claims is not None and claims.jti:
            self.revoke_jti(claims.jti, claims.exp)
        return claims

    def is_revoked(self, jti: str) -> bool:
        if not jti:
            return False
        now = int(self._clock())
        exp = self._revoked_jtis.get(jti)
        if exp is None:
            return False
        if exp < now:
            self._revoked_jtis.pop(jti, None)
            return False
        return True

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
                jti=str(data.get("jti") or ""),
            )
        except Exception:
            return None
        if int(self._clock()) > claims.exp:
            return None
        if claims.jti and self.is_revoked(claims.jti):
            return None
        return claims
