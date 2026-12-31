"""Optional Supabase Auth REST client for gateway console signup and login."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class SupabaseAuthError(Exception):
    """Base error raised for Supabase Auth failures."""


class SupabaseEmailExistsError(SupabaseAuthError):
    """Raised when signing up with an email already registered in Supabase Auth."""


class SupabaseInvalidCredentialsError(SupabaseAuthError):
    """Raised when Supabase Auth rejects email/password credentials."""


class SupabaseAuthUnavailableError(SupabaseAuthError):
    """Raised when Supabase Auth cannot be reached or returns an unexpected error."""


@dataclass(frozen=True)
class SupabaseAuthUser:
    user_id: str
    email: str
    email_confirmed: bool = True


class SupabaseAuthClient:
    """Thin async client for Supabase GoTrue email/password endpoints."""

    def __init__(
        self,
        url: str,
        publishable_key: str,
        *,
        timeout_s: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = url.rstrip("/")
        self._publishable_key = publishable_key.strip()
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout_s,
            headers={
                "apikey": self._publishable_key,
                "Content-Type": "application/json",
            },
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def signup(self, email: str, password: str) -> SupabaseAuthUser:
        try:
            resp = await self._client.post(
                "/auth/v1/signup",
                json={"email": email, "password": password},
            )
        except httpx.HTTPError as exc:
            raise SupabaseAuthUnavailableError(f"Supabase Auth unreachable: {exc}") from exc

        data = (
            resp.json()
            if resp.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        if resp.status_code in (200, 201):
            raw_user = data.get("user")
            user_obj: dict[str, Any] = raw_user if isinstance(raw_user, dict) else data
            user_id = str(user_obj.get("id") or "").strip()
            user_email = str(user_obj.get("email") or email).strip().lower()
            if not user_id:
                raise SupabaseAuthUnavailableError("Supabase Auth signup response missing user id")
            # If identities is empty, Supabase obfuscated an existing registered email
            identities = user_obj.get("identities")
            if isinstance(identities, list) and len(identities) == 0:
                raise SupabaseEmailExistsError("An account with this email already exists")
            has_session = bool(data.get("access_token"))
            return SupabaseAuthUser(
                user_id=user_id,
                email=user_email,
                email_confirmed=has_session or bool(user_obj.get("email_confirmed_at")),
            )

        msg = str(data.get("msg") or data.get("error_description") or data.get("message") or "")
        if resp.status_code in (409, 422) and "already" in msg.lower():
            raise SupabaseEmailExistsError("An account with this email already exists")
        if 400 <= resp.status_code < 500:
            raise SupabaseAuthError(msg or "Signup rejected by Supabase Auth")
        raise SupabaseAuthUnavailableError(f"Supabase Auth returned HTTP {resp.status_code}")

    async def login(self, email: str, password: str) -> SupabaseAuthUser:
        try:
            resp = await self._client.post(
                "/auth/v1/token",
                params={"grant_type": "password"},
                json={"email": email, "password": password},
            )
        except httpx.HTTPError as exc:
            raise SupabaseAuthUnavailableError(f"Supabase Auth unreachable: {exc}") from exc

        data = (
            resp.json()
            if resp.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        if resp.status_code == 200:
            raw_user = data.get("user")
            user_obj = raw_user if isinstance(raw_user, dict) else {}
            user_id = str(user_obj.get("id") or "").strip()
            user_email = str(user_obj.get("email") or email).strip().lower()
            if not user_id:
                raise SupabaseAuthUnavailableError("Supabase Auth login response missing user id")
            return SupabaseAuthUser(user_id=user_id, email=user_email, email_confirmed=True)

        if resp.status_code in (400, 401, 403):
            raise SupabaseInvalidCredentialsError("Invalid email or password")
        raise SupabaseAuthUnavailableError(f"Supabase Auth returned HTTP {resp.status_code}")

    async def get_user(self, access_token: str) -> SupabaseAuthUser:
        token = access_token.strip()
        if not token:
            raise SupabaseInvalidCredentialsError("Missing OAuth access token")
        try:
            resp = await self._client.get(
                "/auth/v1/user",
                headers={"Authorization": f"Bearer {token}"},
            )
        except httpx.HTTPError as exc:
            raise SupabaseAuthUnavailableError(f"Supabase Auth unreachable: {exc}") from exc

        data = (
            resp.json()
            if resp.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        if resp.status_code == 200:
            user_id = str(data.get("id") or "").strip()
            user_email = str(data.get("email") or "").strip().lower()
            if not user_id or not user_email:
                raise SupabaseAuthUnavailableError("Supabase Auth user response missing id/email")
            return SupabaseAuthUser(user_id=user_id, email=user_email, email_confirmed=True)

        if resp.status_code in (400, 401, 403):
            raise SupabaseInvalidCredentialsError("Invalid or expired OAuth token")
        raise SupabaseAuthUnavailableError(f"Supabase Auth returned HTTP {resp.status_code}")
