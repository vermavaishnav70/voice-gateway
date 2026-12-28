"""Tests for Console multi-user auth, Postgres AuthStore, Keys API, and POST /api/sessions auth."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from voice_gateway.app import create_app
from voice_gateway.auth.security import (
    ConsoleSessionManager,
    hash_password,
    normalize_email,
    verify_password,
)
from voice_gateway.auth.store import (
    SCHEMA_SQL,
    ApiKeyRecord,
    DuplicateEmailError,
    MemoryAuthStore,
    PostgresAuthStore,
)
from voice_gateway.config import BridgeConfig, GatewayConfig, LimitsConfig, Secrets


def test_password_scrypt_and_console_cookie_tokens() -> None:
    assert normalize_email("  Alice@Example.COM ") == "alice@example.com"
    with pytest.raises(ValueError):
        normalize_email("not-an-email")
    with pytest.raises(ValueError):
        hash_password("short")

    hashed = hash_password("super-secret-pass")
    assert hashed.startswith("scrypt$")
    assert verify_password("super-secret-pass", hashed) is True
    assert verify_password("wrong-pass", hashed) is False

    clock = [1000.0]
    mgr = ConsoleSessionManager("test-secret", ttl_s=60, clock=lambda: clock[0])
    tok, exp = mgr.issue(user_id="usr_1", email="alice@example.com")
    assert exp == 1060

    claims = mgr.verify(tok)
    assert claims is not None
    assert claims.user_id == "usr_1"
    assert claims.email == "alice@example.com"
    assert mgr.verify(tok + "tampered") is None

    clock[0] = 1065.0
    assert mgr.verify(tok) is None


@pytest.mark.asyncio
async def test_multi_user_console_auth_key_isolation_and_restart_persistence() -> None:
    shared_auth_store = MemoryAuthStore()
    cfg = GatewayConfig(
        bridge=BridgeConfig(mode="inprocess"),
        limits=LimitsConfig(
            max_concurrent_sessions=10,
            max_sessions_per_client=10,
            require_api_key_for_sessions=True,
        ),
    )
    secrets = Secrets(
        GATEWAY_ADMIN_API_KEY="admin-top-secret",
        GATEWAY_SESSION_SIGNING_SECRET="signing-secret-1",
    )
    app1 = create_app(
        config=cfg,
        secrets=secrets,
        auth_store=shared_auth_store,
        register_default_inprocess_agents=True,
    )

    transport = httpx.ASGITransport(app=app1)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client_a:
        # Unauthenticated checks
        assert (await client_a.get("/api/auth/me")).json() == {"authenticated": False}
        assert (await client_a.get("/api/keys")).status_code == 401
        assert (
            await client_a.post("/api/sessions", json={"agent_id": "interview", "client_id": "c1"})
        ).status_code == 401

        # User A signs up -> receives HttpOnly cookie
        signup = await client_a.post(
            "/api/auth/signup",
            json={"email": "alice@example.com", "password": "password123"},
        )
        assert signup.status_code == 201
        assert signup.json()["email"] == "alice@example.com"
        assert (await client_a.get("/api/auth/me")).json()["authenticated"] is True

        # Duplicate email rejected
        dup = await client_a.post(
            "/api/auth/signup",
            json={"email": "ALICE@example.com", "password": "password123"},
        )
        assert dup.status_code == 409

        # Logged-in Console user can create a voice session using their cookie
        sess_cookie = await client_a.post(
            "/api/sessions",
            json={"agent_id": "echo", "client_id": "console-a"},
        )
        assert sess_cookie.status_code == 201

        # User A creates a plain named API key (no agent_id required!)
        created_key = await client_a.post(
            "/api/keys",
            json={"name": "prod-panel"},
        )
        assert created_key.status_code == 201
        k_data = created_key.json()
        raw_key = k_data["api_key"]
        key_id = k_data["key_id"]
        assert raw_key.startswith("vgk_")
        assert k_data["name"] == "prod-panel"
        assert k_data["label"] == "prod-panel"
        assert k_data["agent_id"] == "*"
        assert k_data["scope"] == "user"

        # Listing User A's keys never exposes the raw key
        listed = (await client_a.get("/api/keys")).json()["keys"]
        assert len(listed) == 1
        assert "api_key" not in listed[0]
        assert listed[0]["key_id"] == key_id
        assert listed[0]["name"] == "prod-panel"
        assert listed[0]["scope"] == "user"

        # User B signs up in a separate client cookie jar -> strict ownership isolation
        async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client_b:
            s_b = await client_b.post(
                "/api/auth/signup",
                json={"email": "bob@example.com", "password": "password456"},
            )
            assert s_b.status_code == 201
            assert (await client_b.get("/api/keys")).json()["keys"] == []
            assert (await client_b.post(f"/api/keys/{key_id}/rotate")).status_code == 404
            assert (await client_b.delete(f"/api/keys/{key_id}")).status_code == 404

        # Simulate gateway restart with a brand-new app instance backed by the same AuthStore
        app2 = create_app(
            config=cfg,
            secrets=secrets,
            auth_store=shared_auth_store,
            register_default_inprocess_agents=True,
        )
        await app2.state.gateway.key_manager.load_from_store()

        t2 = httpx.ASGITransport(app=app2)
        async with httpx.AsyncClient(transport=t2, base_url="http://gw.local") as ext_client:
            # Built-in demo agents are Demo Console only — User API key sees empty /api/agents
            # and receives 503 when calling built-in demo agents without a connected WS agent.
            agents_with_key = await ext_client.get(
                "/api/agents",
                headers={"Authorization": f"Bearer {raw_key}"},
            )
            assert agents_with_key.status_code == 200
            assert agents_with_key.json()["agents"] == []

            demo_blocked = await ext_client.post(
                "/api/sessions",
                json={"agent_id": "interview", "client_id": "panel-backend"},
                headers={"Authorization": f"Bearer {raw_key}"},
            )
            assert demo_blocked.status_code == 503

            # User A logs in on app2, rotates key -> old key stops working, new key works
            login = await ext_client.post(
                "/api/auth/login",
                json={"email": "alice@example.com", "password": "password123"},
            )
            assert login.status_code == 200
            rot = await ext_client.post(f"/api/keys/{key_id}/rotate")
            assert rot.status_code == 200
            new_key = rot.json()["api_key"]
            new_key_id = rot.json()["key_id"]
            assert new_key != raw_key
            assert new_key.startswith("vgk_")
            assert rot.json()["name"] == "prod-panel"
            assert rot.json()["scope"] == "user"

            # Logout so cookie doesn't bypass Bearer check
            await ext_client.post("/api/auth/logout")
            assert (
                await ext_client.get(
                    "/api/agents",
                    headers={"Authorization": f"Bearer {raw_key}"},
                )
            ).status_code == 401
            assert (
                await ext_client.get(
                    "/api/agents",
                    headers={"Authorization": f"Bearer {new_key}"},
                )
            ).status_code == 200

            # Re-login and revoke new key -> Bearer returns 401
            await ext_client.post(
                "/api/auth/login",
                json={"email": "alice@example.com", "password": "password123"},
            )
            assert (await ext_client.delete(f"/api/keys/{new_key_id}")).status_code == 200
            await ext_client.post("/api/auth/logout")
            assert (
                await ext_client.get(
                    "/api/agents",
                    headers={"Authorization": f"Bearer {new_key}"},
                )
            ).status_code == 401


@pytest.mark.asyncio
async def test_postgres_auth_store_queries_and_schema() -> None:
    """Verify PostgresAuthStore SQL execution paths with an in-memory mock asyncpg pool."""

    class UniqueViolationError(Exception):
        constraint_name = "users_email_key"

    class _MockConn:
        def __init__(self, state: dict[str, Any]) -> None:
            self.state = state

        @asynccontextmanager
        async def transaction(self):
            yield

        async def execute(self, sql: str, *args: Any) -> str:
            self.state["executed"].append(sql)
            if "INSERT INTO api_keys" in sql:
                rec = {
                    "key_id": args[0],
                    "agent_id": args[1],
                    "owner_id": args[2],
                    "label": args[3],
                    "key_prefix": args[4],
                    "key_hash": args[5],
                    "scope": args[6],
                    "created_at": args[7],
                    "revoked_at": args[8],
                    "revoked": args[9],
                }
                self.state["keys"][args[0]] = rec
                return "INSERT 0 1"
            if "UPDATE api_keys" in sql and "WHERE key_id = $2" in sql:
                key_id = args[1]
                rec = self.state["keys"].get(key_id)
                if rec is None or rec["revoked"] or (len(args) == 3 and rec["owner_id"] != args[2]):
                    return "UPDATE 0"
                rec["revoked"] = True
                rec["revoked_at"] = args[0]
                return "UPDATE 1"
            if "UPDATE api_keys" in sql and "WHERE agent_id = $2" in sql:
                agent_id = args[1]
                count = 0
                for rec in self.state["keys"].values():
                    if rec["agent_id"] != agent_id or rec["revoked"]:
                        continue
                    if "owner_id IS NULL" in sql and rec["owner_id"] is not None:
                        continue
                    if "owner_id = $3" in sql and rec["owner_id"] != args[2]:
                        continue
                    rec["revoked"] = True
                    rec["revoked_at"] = args[0]
                    count += 1
                return f"UPDATE {count}"
            return "OK"

        async def fetchval(self, sql: str, *args: Any) -> Any:
            self.state["executed"].append(sql)
            if "SELECT 1" in sql:
                return 1
            return None

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            if "INSERT INTO users" in sql:
                email = args[1]
                if email in self.state["users_by_email"]:
                    raise UniqueViolationError("duplicate key value violates unique constraint")
                row = {
                    "user_id": args[0],
                    "email": email,
                    "password_hash": args[2],
                    "created_at": args[3],
                }
                self.state["users_by_email"][email] = row
                self.state["users_by_id"][args[0]] = row
                return row
            if "UPDATE api_keys" in sql and "RETURNING" in sql:
                key_id = args[1]
                rec = self.state["keys"].get(key_id)
                if rec is None or rec["revoked"] or (len(args) == 3 and rec["owner_id"] != args[2]):
                    return None
                rec["revoked"] = True
                rec["revoked_at"] = args[0]
                return dict(rec)
            if "FROM users WHERE email" in sql:
                return self.state["users_by_email"].get(args[0])
            if "FROM users WHERE user_id" in sql:
                return self.state["users_by_id"].get(args[0])
            if "FROM api_keys" in sql and "key_id = $1" in sql:
                return self.state["keys"].get(args[0])
            if "FROM api_keys" in sql and "key_hash = $1" in sql:
                for row in self.state["keys"].values():
                    if row["key_hash"] == args[0]:
                        return row
                return None
            return None

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            rows = list(self.state["keys"].values())
            if "WHERE owner_id = $1" in sql:
                rows = [r for r in rows if r["owner_id"] == args[0]]
            return rows

    class _MockPool:
        def __init__(self) -> None:
            self.state: dict[str, Any] = {
                "executed": [],
                "users_by_email": {},
                "users_by_id": {},
                "keys": {},
            }

        @asynccontextmanager
        async def acquire(self):
            yield _MockConn(self.state)

        async def close(self) -> None:
            pass

    pool = _MockPool()
    pg = PostgresAuthStore("postgresql://fake/db", pool=pool)
    await pg.init()
    assert any(SCHEMA_SQL.strip() in q for q in pool.state["executed"])

    user = await pg.create_user("dev@example.com", hash_password("securepass1"))
    assert user.email == "dev@example.com"
    with pytest.raises(DuplicateEmailError):
        await pg.create_user("dev@example.com", hash_password("securepass1"))

    fetched_user = await pg.get_user_by_email("dev@example.com")
    assert fetched_user is not None and fetched_user.user_id == user.user_id

    key_rec = ApiKeyRecord(
        key_id="key_abc123",
        agent_id="interview",
        owner_id=user.user_id,
        label="staging",
        key_prefix="vgk_interview_ab...",
        key_hash="deadbeef",
        created_at=datetime.now(UTC),
    )
    await pg.save_key(key_rec)
    by_hash = await pg.get_key_by_hash("deadbeef")
    assert by_hash is not None and by_hash.agent_id == "interview"
    assert len(await pg.list_keys(owner_id=user.user_id)) == 1
    assert await pg.revoke_key("key_abc123", owner_id="wrong_owner") is False
    assert await pg.revoke_key("key_abc123", owner_id=user.user_id) is True
    assert (await pg.get_key_by_hash("deadbeef")).revoked is True  # type: ignore[union-attr]


def test_prepare_asyncpg_pool_kwargs_neon_and_supabase() -> None:
    from voice_gateway.auth.store import _prepare_asyncpg_pool_kwargs

    neon = _prepare_asyncpg_pool_kwargs(
        "postgresql://user:pass@ep-cool-123-pooler.us-east-2.aws.neon.tech/neondb"
        "?sslmode=require&channel_binding=require"
    )
    assert neon["statement_cache_size"] == 0
    assert "channel_binding" not in neon["dsn"]
    assert "sslmode=require" in neon["dsn"]

    supa = _prepare_asyncpg_pool_kwargs(
        "postgresql://postgres.ref:pass@aws-0-ap-south-1.pooler.supabase.com:6543/postgres"
        "?sslmode=require"
    )
    assert supa["statement_cache_size"] == 0
    assert "sslmode=require" in supa["dsn"]

    direct = _prepare_asyncpg_pool_kwargs("postgresql://user:pass@localhost:5432/gateway")
    assert "statement_cache_size" not in direct


@pytest.mark.asyncio
async def test_supabase_auth_client_signup_and_login() -> None:
    import json

    import httpx

    from voice_gateway.auth.supabase import (
        SupabaseAuthClient,
        SupabaseEmailExistsError,
        SupabaseInvalidCredentialsError,
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert request.headers.get("apikey") == "sb_pub_test"
        if request.url.path == "/auth/v1/signup":
            if body["email"] == "dup@example.com":
                return httpx.Response(
                    200,
                    json={
                        "user": {"id": "u-1", "email": "dup@example.com", "identities": []},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "access_token": "tok",
                    "user": {
                        "id": "sb-user-123",
                        "email": body["email"],
                        "identities": [{"id": "id-1"}],
                    },
                },
            )
        if request.url.path == "/auth/v1/token":
            if body["password"] == "rightpass":
                return httpx.Response(
                    200,
                    json={"user": {"id": "sb-user-123", "email": body["email"]}},
                )
            return httpx.Response(400, json={"error_description": "Invalid login credentials"})
        return httpx.Response(404)

    client = SupabaseAuthClient(
        "https://example.supabase.co",
        "sb_pub_test",
        transport=httpx.MockTransport(_handler),
    )
    try:
        signed_up = await client.signup("dev@example.com", "rightpass")
        assert signed_up.user_id == "sb-user-123"
        assert signed_up.email_confirmed is True

        with pytest.raises(SupabaseEmailExistsError):
            await client.signup("dup@example.com", "rightpass")

        logged_in = await client.login("dev@example.com", "rightpass")
        assert logged_in.user_id == "sb-user-123"

        with pytest.raises(SupabaseInvalidCredentialsError):
            await client.login("dev@example.com", "wrongpass")
    finally:
        await client.aclose()
