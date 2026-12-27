"""Console user authentication and Postgres-backed API key persistence."""

from voice_gateway.auth.security import (
    CONSOLE_COOKIE_NAME,
    DUMMY_PASSWORD_HASH,
    ConsoleSessionClaims,
    ConsoleSessionManager,
    SlidingWindowRateLimiter,
    hash_password,
    hash_password_async,
    normalize_email,
    verify_password,
    verify_password_async,
)
from voice_gateway.auth.store import (
    ApiKeyRecord,
    AuthStore,
    DuplicateEmailError,
    MemoryAuthStore,
    PostgresAuthStore,
    UserRecord,
)

__all__ = [
    "ApiKeyRecord",
    "AuthStore",
    "CONSOLE_COOKIE_NAME",
    "ConsoleSessionClaims",
    "ConsoleSessionManager",
    "DUMMY_PASSWORD_HASH",
    "DuplicateEmailError",
    "MemoryAuthStore",
    "PostgresAuthStore",
    "SlidingWindowRateLimiter",
    "UserRecord",
    "hash_password",
    "hash_password_async",
    "normalize_email",
    "verify_password",
    "verify_password_async",
]
