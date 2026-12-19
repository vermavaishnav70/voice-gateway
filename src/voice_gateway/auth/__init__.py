"""Console user authentication and Postgres-backed API key persistence."""

from voice_gateway.auth.security import (
    CONSOLE_COOKIE_NAME,
    ConsoleSessionClaims,
    ConsoleSessionManager,
    hash_password,
    normalize_email,
    verify_password,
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
    "DuplicateEmailError",
    "MemoryAuthStore",
    "PostgresAuthStore",
    "UserRecord",
    "hash_password",
    "normalize_email",
    "verify_password",
]
