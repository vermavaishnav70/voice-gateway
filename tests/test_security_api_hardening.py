"""Comprehensive Phase 2 regression tests for Security, Auth, Persistence, Sessions & API."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import WatchError

from voice_gateway.app import create_app
from voice_gateway.auth.security import (
    CONSOLE_COOKIE_NAME,
    ConsoleSessionManager,
    hash_password,
    normalize_email,
)
from voice_gateway.auth.store import (
    SCHEMA_SQL,
    ApiKeyRecord,
    DuplicateEmailError,
    MemoryAuthStore,
    PostgresAuthStore,
)
from voice_gateway.bridge.auth import AgentKeyManager, KeyAlreadyRevokedError, _key_prefix
from voice_gateway.config import (
    AgentPolicyConfig,
    BridgeConfig,
    GatewayConfig,
    LimitsConfig,
    Secrets,
    ServerConfig,
    STTConfig,
    STTProviderSpec,
    TracingConfig,
    TTSConfig,
    TTSProviderSpec,
    load_config,
)
from voice_gateway.session.access import SessionAccessError, SessionAccessManager
from voice_gateway.session.manager import SessionManager
from voice_gateway.session.models import SessionRecord, TranscriptEntry
from voice_gateway.session.redis_store import RedisSessionStore
from voice_gateway.session.store import MemorySessionStore

VALID_SDP = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n"


def _test_secrets(**overrides: Any) -> Secrets:
    base: dict[str, Any] = {
        "GATEWAY_ADMIN_API_KEY": "a" * 40,
        "GATEWAY_SESSION_SIGNING_SECRET": "b" * 40,
    }
    base.update(overrides)
    return Secrets(**base)


def _test_config(**overrides: Any) -> GatewayConfig:
    base: dict[str, Any] = {
        "bridge": BridgeConfig(mode="inprocess"),
        "limits": LimitsConfig(
            max_concurrent_sessions=10,
            max_sessions_per_client=10,
            require_api_key_for_sessions=True,
            require_session_token=True,
        ),
    }
    base.update(overrides)
    return GatewayConfig(**base)


# ── 1. Key Scopes, Multi-Replica Revocation & WS Disconnect ──────────────────


@pytest.mark.asyncio
async def test_key_scopes_session_vs_agent_ws_and_multi_replica_revocation() -> None:
    shared_store = MemoryAuthStore()
    km1 = AgentKeyManager(initial_keys={"echo": "env-secret-key-0123456789"}, store=shared_store)
    km2 = AgentKeyManager(store=shared_store)
    await km1.load_from_store()
    await km2.load_from_store()

    # Env key is agent_ws -> satisfies both agent_ws and session
    env_rec = await km1.verify_raw_key_record_async(
        "env-secret-key-0123456789", required_scope="agent_ws"
    )
    assert env_rec is not None and env_rec.scope == "agent_ws"
    assert (
        await km1.verify_bearer_async("Bearer env-secret-key-0123456789", required_scope="session")
        == "echo"
    )

    # Console session key satisfies ONLY "session", NOT "agent_ws"
    sess_raw, sess_rec = await km1.issue_key_async("interview", owner_id="usr_1", scope="session")
    assert sess_rec.scope == "session"
    assert len(sess_rec.key_id) >= len("key_") + 32  # 128-bit ID
    assert await km1.verify_raw_key_async(sess_raw, required_scope="session") == "interview"
    assert await km1.verify_raw_key_async(sess_raw, required_scope="agent_ws") is None
    assert (
        await km1.verify_bearer_record_async(f"Bearer {sess_raw}", required_scope="agent_ws")
        is None
    )
    assert km1.verify_raw_key(sess_raw, required_scope="session") == "interview"
    assert km1.verify_raw_key(sess_raw, required_scope="agent_ws") is None

    # Admin agent_ws key satisfies both
    ws_raw, ws_rec = await km1.issue_key_async("interview", owner_id=None, scope="agent_ws")
    assert ws_rec.scope == "agent_ws"
    assert await km1.verify_raw_key_async(ws_raw, required_scope="agent_ws") == "interview"
    assert await km1.verify_raw_key_async(ws_raw, required_scope="session") == "interview"
    ws_found = await km1.verify_bearer_record_async(f"Bearer {ws_raw}", required_scope="agent_ws")
    assert ws_found is not None and ws_found.key_id == ws_rec.key_id

    # Multi-replica immediate revocation: km2 revokes while km1 has cached record
    assert await km2.revoke_key_by_id_async(ws_rec.key_id) is True
    assert await km1.verify_raw_key_async(ws_raw, required_scope="agent_ws") is None
    assert await km1.verify_raw_key_record_async(ws_raw) is None

    # Env key revocation persists across restart and never resurrects
    assert await km1.revoke_agent_async("echo") is True
    km3 = AgentKeyManager(initial_keys={"echo": "env-secret-key-0123456789"}, store=shared_store)
    await km3.load_from_store()
    assert await km3.verify_raw_key_async("env-secret-key-0123456789") is None


@pytest.mark.asyncio
async def test_key_revoke_rotate_disconnects_ws_and_preserves_user_keys() -> None:
    store = MemoryAuthStore()
    app = create_app(config=_test_config(), secrets=_test_secrets(), auth_store=store)
    gw = app.state.gateway
    gw.ws_bridge.disconnect_by_key_id = AsyncMock(return_value=1)
    gw.ws_bridge.disconnect_agent = AsyncMock(return_value=True)
    admin_hdr = {"X-Admin-Key": "a" * 40}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        # User signs up & creates a plain named user-owned API key
        assert (
            await client.post(
                "/api/auth/signup", json={"email": "u1@example.com", "password": "password123"}
            )
        ).status_code == 201
        ukey_resp = await client.post("/api/keys", json={"name": "app"})
        assert ukey_resp.status_code == 201
        ukey = ukey_resp.json()
        assert ukey["scope"] == "user"
        assert ukey["agent_id"] == "*"
        assert ukey["name"] == "app"

        # Admin issues & rotates admin key for interview -> must NOT wipe console user's key!
        adm1 = await client.post(
            "/api/admin/keys", json={"agent_id": "interview"}, headers=admin_hdr
        )
        assert adm1.status_code == 201 and adm1.json()["scope"] == "agent_ws"
        adm2 = await client.post("/api/admin/keys/interview/rotate", headers=admin_hdr)
        assert adm2.status_code == 200 and adm2.json()["scope"] == "agent_ws"
        assert gw.ws_bridge.disconnect_agent.await_count >= 2

        # Console user's key is still active for both session and agent_ws!
        assert (
            await gw.key_manager.verify_raw_key_async(ukey["api_key"], required_scope="session")
            == "*"
        )
        assert (
            await gw.key_manager.verify_raw_key_async(ukey["api_key"], required_scope="agent_ws")
            == "*"
        )

        # User rotates key -> triggers disconnect_by_key_id; rotating old revoked key -> 409!
        rot = await client.post(f"/api/keys/{ukey['key_id']}/rotate")
        assert rot.status_code == 200
        assert rot.json()["scope"] == "user"
        assert rot.json()["agent_id"] == "*"
        gw.ws_bridge.disconnect_by_key_id.assert_awaited_with(ukey["key_id"])

        rot_again = await client.post(f"/api/keys/{ukey['key_id']}/rotate")
        assert rot_again.status_code == 409

        # User revokes rotated key -> triggers disconnect_by_key_id; rotating revoked -> 409
        new_id = rot.json()["key_id"]
        rev = await client.delete(f"/api/keys/{new_id}")
        assert rev.status_code == 200
        gw.ws_bridge.disconnect_by_key_id.assert_awaited_with(new_id)
        assert (await client.post(f"/api/keys/{new_id}/rotate")).status_code == 409

        # Admin revoke triggers disconnect_agent without wiping user's keys,
        # and GET /api/admin/keys exposes all fields needed by Admin Keys Console
        del_adm = await client.delete("/api/admin/keys/interview", headers=admin_hdr)
        assert del_adm.status_code == 200
        listed_admin = await client.get("/api/admin/keys", headers=admin_hdr)
        assert listed_admin.status_code == 200
        admin_keys = [k for k in listed_admin.json()["keys"] if k["scope"] == "agent_ws"]
        assert len(admin_keys) >= 2
        for item in admin_keys:
            for required_field in (
                "key_id",
                "agent_id",
                "key_prefix",
                "scope",
                "label",
                "created_at",
                "revoked",
            ):
                assert required_field in item


@pytest.mark.asyncio
async def test_concurrent_key_rotation_and_db_failure_cache_consistency() -> None:
    store = MemoryAuthStore()
    km = AgentKeyManager(store=store)
    _raw, rec = await km.issue_key_async("faq", owner_id="usr_1", scope="session")

    # Concurrent rotate: only one can succeed, second must raise KeyAlreadyRevokedError
    results = await asyncio.gather(
        km.rotate_key_by_id_async(rec.key_id, owner_id="usr_1"),
        km.rotate_key_by_id_async(rec.key_id, owner_id="usr_1"),
        return_exceptions=True,
    )
    successes = [r for r in results if not isinstance(r, Exception)]
    errors = [r for r in results if isinstance(r, KeyAlreadyRevokedError)]
    assert len(successes) == 1
    assert len(errors) == 1

    # DB write failure must NOT pollute in-memory cache
    class _FailingStore(MemoryAuthStore):
        async def save_key(self, record: ApiKeyRecord) -> None:
            raise ConnectionError("db down")

    km_fail = AgentKeyManager(store=_FailingStore())
    with pytest.raises(ConnectionError):
        await km_fail.issue_key_async("echo", owner_id="usr_1")
    assert km_fail.list_registered() == []


# ── 2. Production Startup Validation & Config Hardening ──────────────────────


def test_production_startup_validation_and_config_hardening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default secrets fail fast when PORT is set or GATEWAY_ENV=production
    monkeypatch.setenv("PORT", "8080")
    monkeypatch.delenv("GATEWAY_ENV", raising=False)
    with pytest.raises(RuntimeError, match="GATEWAY_ADMIN_API_KEY"):
        create_app(config=_test_config(), secrets=Secrets(_env_file=None))

    with pytest.raises(RuntimeError, match="GATEWAY_SESSION_SIGNING_SECRET"):
        create_app(
            config=_test_config(),
            secrets=Secrets(_env_file=None, GATEWAY_ADMIN_API_KEY="x" * 40),
        )

    with pytest.raises(RuntimeError, match="at least 32"):
        create_app(
            config=_test_config(),
            secrets=Secrets(
                _env_file=None,
                GATEWAY_ADMIN_API_KEY="short-key",
                GATEWAY_SESSION_SIGNING_SECRET="y" * 40,
            ),
        )

    # Strong 32+ char secrets succeed in production
    prod_app = create_app(config=_test_config(), secrets=_test_secrets())
    assert prod_app is not None

    # GATEWAY_ENV=production without PORT also triggers fail-fast
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.setenv("GATEWAY_ENV", "production")
    with pytest.raises(RuntimeError, match="GATEWAY_ADMIN_API_KEY"):
        create_app(config=_test_config(), secrets=Secrets(_env_file=None))

    monkeypatch.delenv("GATEWAY_ENV", raising=False)

    # GATEWAY_REQUIRE_PERSISTENT_STORE=true fails fast when DATABASE_URL is unset
    with pytest.raises(RuntimeError, match="GATEWAY_REQUIRE_PERSISTENT_STORE"):
        create_app(
            config=_test_config(),
            secrets=_test_secrets(GATEWAY_REQUIRE_PERSISTENT_STORE="true"),
        )

    # Wildcard CORS rejected when allow_credentials=True
    with pytest.raises(ValidationError, match="Wildcard"):
        ServerConfig(cors_origins=["*"], allow_credentials=True)

    # GATEWAY_HOST respected without PORT, and GATEWAY_REGISTER_DEFAULT_AGENTS respected
    monkeypatch.setenv("GATEWAY_HOST", "0.0.0.0")
    monkeypatch.setenv("GATEWAY_REGISTER_DEFAULT_AGENTS", "false")
    cfg, _sec = load_config(Path("config/gateway.toml"))
    assert cfg.server.host == "0.0.0.0"
    assert cfg.bridge.register_default_agents is False
    app_no_defaults = create_app(config=cfg, secrets=_test_secrets())
    assert app_no_defaults.state.gateway.registry.list_ids() == []

    # GatewayConfig.policy_for merges overrides over base agent_policy
    merged_cfg = GatewayConfig(
        agent_policy=AgentPolicyConfig(max_turns=12, max_reply_chars_per_turn=500),
        agent_policies={"echo": AgentPolicyConfig(profanity_action="pass")},
    )
    echo_pol = merged_cfg.policy_for("echo")
    assert echo_pol.max_turns == 12
    assert echo_pol.max_reply_chars_per_turn == 500
    assert echo_pol.profanity_action == "pass"

    # Fallback STT/TTS inherit primary languages/vocabulary/language/sample_rate
    stt_cfg = STTConfig(
        provider="gemini",
        languages=["en-IN", "en-US"],
        vocabulary=["Pipecat", "Redis"],
        fallbacks=[STTProviderSpec(provider="nvidia", model="nemotron")],
    )
    assert stt_cfg.fallbacks[0].languages == ["en-IN", "en-US"]
    assert stt_cfg.fallbacks[0].vocabulary == ["Pipecat", "Redis"]

    tts_cfg = TTSConfig(
        provider="nvidia",
        language="en-GB",
        sample_rate=16000,
        fallbacks=[
            TTSProviderSpec(provider="gemini", model="flash-tts"),
            TTSProviderSpec(provider="gemini", model="flash-tts", sample_rate=24000),
        ],
    )
    assert tts_cfg.fallbacks[0].language == "en-GB"
    assert tts_cfg.fallbacks[0].sample_rate == 16000
    assert tts_cfg.fallbacks[1].sample_rate == 24000

    # Short-key prefix masking never exposes >=50% of short keys
    assert _key_prefix("short123") == "***"
    assert _key_prefix("123456789012") == "***"
    assert _key_prefix("1234567890123456") == "1234..."


# ── 3. Self-Cancellation Crash, Teardown & _cleanup Guard ────────────────────


@pytest.mark.asyncio
async def test_self_cancellation_in_end_session_and_end_reason_preserved() -> None:
    app = create_app(config=_test_config(), secrets=_test_secrets())
    sm: SessionManager = app.state.gateway.sessions
    store = app.state.gateway.store

    created = await sm.create_session(agent_id="echo", client_id="c1")
    sid = created.session_id
    assert len(sid) >= len("sess-") + 32  # 128-bit ID

    # Simulate _run_voice_session calling end_session() from INSIDE its own registered task
    async def _self_ending_task() -> None:
        await asyncio.sleep(0.01)
        await sm.end_session(sid, reason="webrtc_closed")

    task = asyncio.create_task(_self_ending_task())
    sm.register_task(sid, task)
    await task  # Must NOT raise RuntimeError: Task cannot await on itself!

    rec = await store.get(sid)
    assert rec is not None
    assert rec.status == "ended"
    assert rec.end_reason == "webrtc_closed"
    assert sm.active_session_count == 0

    # Subsequent end_session call must NOT overwrite original end_reason
    await sm.end_session(sid, reason="late_overwrite")
    rec2 = await store.get(sid)
    assert rec2 is not None and rec2.end_reason == "webrtc_closed"


@pytest.mark.asyncio
async def test_cleanup_callback_identity_guard_and_setup_error_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(config=_test_config(), secrets=_test_secrets())
    gw = app.state.gateway
    sm: SessionManager = gw.sessions

    # Task identity guard: old task finishing must NOT pop a newer registered task
    c1 = await sm.create_session(agent_id="echo", client_id="c1")
    t_old = asyncio.create_task(asyncio.sleep(0.02))
    sm.register_task(c1.session_id, t_old)
    t_new = asyncio.create_task(asyncio.sleep(5.0))
    sm.register_task(c1.session_id, t_new)
    await t_old
    await asyncio.sleep(0)
    assert sm.is_session_running(c1.session_id) is True
    await sm.end_session(c1.session_id, reason="cleanup_test")

    # Setup error inside _run_voice_session (e.g. build_voice_pipeline raises)
    # must close connection, close agent_session, and mark store session ended!
    c2 = await sm.create_session(agent_id="echo", client_id="c2")
    closed_conn = AsyncMock()
    fake_conn = type("_FakeConn", (), {"pc_id": "pc-setup-err", "disconnect": closed_conn})()

    async def _fake_handle_web_request(request: Any, webrtc_connection_callback: Any) -> dict:
        await webrtc_connection_callback(fake_conn)
        return {"sdp": VALID_SDP, "type": "answer", "pc_id": "pc-setup-err"}

    monkeypatch.setattr(gw.webrtc_handler, "handle_web_request", _fake_handle_web_request)
    monkeypatch.setattr(
        "voice_gateway.app.build_voice_pipeline",
        lambda **_kw: (_ for _ in ()).throw(ValueError("missing GOOGLE_API_KEY")),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        resp = await client.post(
            "/api/offer",
            json={"sdp": VALID_SDP, "type": "offer", "session_id": c2.session_id},
            headers={"X-Session-Token": c2.session_token},
        )
        assert resp.status_code == 200
        # Wait for the background voice task to fail and run finally teardown
        for _ in range(50):
            rec = await sm.get_session(c2.session_id)
            if rec is not None and rec.status == "ended":
                break
            await asyncio.sleep(0.02)

    closed_conn.assert_awaited()
    rec = await sm.get_session(c2.session_id)
    assert rec is not None
    assert rec.status == "ended"
    assert rec.end_reason == "pipeline_error"
    assert sm.active_session_count == 0


# ── 4. Cross-Session Resume Hijack, WebRTC PC Binding & Signaling Validation ─


@pytest.mark.asyncio
async def test_resume_ownership_and_active_status_enforcement() -> None:
    from voice_gateway.bridge.handler import AgentHandler

    class _OtherAgent(AgentHandler):
        agent_id = "other-agent"

        async def on_turn(self, ctx: Any, event: Any):
            yield f"other: {event.text}"

    app = create_app(config=_test_config(), secrets=_test_secrets())
    app.state.gateway.registry.register(_OtherAgent())
    transport = httpx.ASGITransport(app=app)

    async with (
        httpx.AsyncClient(transport=transport, base_url="http://gw.local") as alice,
        httpx.AsyncClient(transport=transport, base_url="http://gw.local") as bob,
    ):
        await alice.post(
            "/api/auth/signup", json={"email": "alice@example.com", "password": "password123"}
        )
        await bob.post(
            "/api/auth/signup", json={"email": "bob@example.com", "password": "password456"}
        )

        s_a = (await alice.post("/api/sessions", json={"agent_id": "echo"})).json()

        # Bob cannot hijack Alice's session via resume_session_id
        hijack = await bob.post(
            "/api/sessions",
            json={"agent_id": "echo", "resume_session_id": s_a["session_id"]},
        )
        assert hijack.status_code == 403

        # Alice cannot resume while session is still active -> 409
        active_resume = await alice.post(
            "/api/sessions",
            json={"agent_id": "echo", "resume_session_id": s_a["session_id"]},
        )
        assert active_resume.status_code == 409

        # End session, then Alice can resume under same agent_id (wrong agent_id -> 403)
        await alice.delete(
            f"/api/sessions/{s_a['session_id']}",
            headers={"X-Session-Token": s_a["session_token"]},
        )
        wrong_agent = await alice.post(
            "/api/sessions",
            json={"agent_id": "other-agent", "resume_session_id": s_a["session_id"]},
        )
        assert wrong_agent.status_code == 403

        resumed = await alice.post(
            "/api/sessions",
            json={"agent_id": "echo", "resume_session_id": s_a["session_id"]},
        )
        assert resumed.status_code == 201
        assert resumed.json()["resumed"] is True
        assert resumed.json()["session_id"] == s_a["session_id"]


@pytest.mark.asyncio
async def test_offer_pc_binding_patch_auth_and_signaling_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(config=_test_config(), secrets=_test_secrets())
    gw = app.state.gateway
    admin_hdr = {"X-Admin-Key": "a" * 40}

    async def _fake_offer(request: Any, webrtc_connection_callback: Any) -> dict:
        if "m=invalid" in request.sdp:
            raise ValueError("Malformed SDP media line")
        pc_id = request.pc_id or f"pc-{request.request_data['session_id'][:8]}"
        return {"sdp": VALID_SDP, "type": "answer", "pc_id": pc_id}

    async def _fake_patch(request: Any) -> None:
        if any(c.candidate == "bad-candidate" for c in request.candidates):
            raise ValueError("Invalid ICE candidate syntax")

    monkeypatch.setattr(gw.webrtc_handler, "handle_web_request", _fake_offer)
    monkeypatch.setattr(gw.webrtc_handler, "handle_patch_request", _fake_patch)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        s1 = (
            await client.post(
                "/api/sessions", json={"agent_id": "echo", "client_id": "c1"}, headers=admin_hdr
            )
        ).json()
        s2 = (
            await client.post(
                "/api/sessions", json={"agent_id": "echo", "client_id": "c2"}, headers=admin_hdr
            )
        ).json()

        # Malformed SDP & invalid type -> 422
        assert (
            await client.post(
                "/api/offer",
                json={"sdp": "NOT_A_VALID_SDP", "type": "offer", "session_id": s1["session_id"]},
                headers={"X-Session-Token": s1["session_token"]},
            )
        ).status_code == 422
        assert (
            await client.post(
                "/api/offer",
                json={"sdp": VALID_SDP, "type": "bogus", "session_id": s1["session_id"]},
                headers={"X-Session-Token": s1["session_token"]},
            )
        ).status_code == 422

        # Runtime SDP error from aiortc -> mapped to 400 (not 500)
        assert (
            await client.post(
                "/api/offer",
                json={
                    "sdp": VALID_SDP + "m=invalid\r\n",
                    "type": "offer",
                    "session_id": s1["session_id"],
                },
                headers={"X-Session-Token": s1["session_token"]},
            )
        ).status_code == 400

        # Valid initial offer for s1 binds pc_id
        ans1 = await client.post(
            "/api/offer",
            json={"sdp": VALID_SDP, "type": "offer", "session_id": s1["session_id"]},
            headers={"X-Session-Token": s1["session_token"]},
        )
        assert ans1.status_code == 200
        pc1 = ans1.json()["pc_id"]

        # Duplicate fresh offer (pc_id=None) on already-bound session -> 409
        dup_offer = await client.post(
            "/api/offer",
            json={"sdp": VALID_SDP, "type": "offer", "session_id": s1["session_id"]},
            headers={"X-Session-Token": s1["session_token"]},
        )
        assert dup_offer.status_code == 409

        # Renegotiation with OWN bound pc_id -> 200
        reneg = await client.post(
            "/api/offer",
            json={"sdp": VALID_SDP, "type": "offer", "pc_id": pc1, "session_id": s1["session_id"]},
            headers={"X-Session-Token": s1["session_token"]},
        )
        assert reneg.status_code == 200

        # Session 2 trying to hijack Session 1's pc_id -> 403
        hijack_pc = await client.post(
            "/api/offer",
            json={"sdp": VALID_SDP, "type": "offer", "pc_id": pc1, "session_id": s2["session_id"]},
            headers={"X-Session-Token": s2["session_token"]},
        )
        assert hijack_pc.status_code == 403

        # PATCH /api/offer: unauthenticated -> 401; wrong session -> 403; own session -> 200
        assert (
            await client.patch("/api/offer", json={"pc_id": pc1, "candidates": []})
        ).status_code == 401
        assert (
            await client.patch(
                "/api/offer",
                json={"pc_id": pc1, "candidates": []},
                headers={"X-Session-Token": s2["session_token"]},
            )
        ).status_code == 403
        assert (
            await client.patch(
                "/api/offer",
                json={
                    "pc_id": pc1,
                    "candidates": [
                        {"candidate": "candidate:1 1 UDP 1 127.0.0.1 9 typ host", "sdp_mid": "0"}
                    ],
                },
                headers={"X-Session-Token": s1["session_token"]},
            )
        ).status_code == 200
        # Bad ICE candidate -> 400 (not 500); >64 candidates -> 422
        assert (
            await client.patch(
                "/api/offer",
                json={"pc_id": pc1, "candidates": [{"candidate": "bad-candidate"}]},
                headers={"X-Session-Token": s1["session_token"]},
            )
        ).status_code == 400
        assert (
            await client.patch(
                "/api/offer",
                json={"pc_id": pc1, "candidates": [{"candidate": ""}] * 65},
                headers={"X-Session-Token": s1["session_token"]},
            )
        ).status_code == 422

        # Ended session rejects /api/offer with 410
        await client.delete(
            f"/api/sessions/{s2['session_id']}",
            headers={"X-Session-Token": s2["session_token"]},
        )
        ended_offer = await client.post(
            "/api/offer",
            json={"sdp": VALID_SDP, "type": "offer", "session_id": s2["session_id"]},
            headers={"X-Session-Token": s2["session_token"]},
        )
        assert ended_offer.status_code == 410

        # Oversized agent_config (>32KB) and whitespace agent_id -> 422
        assert (
            await client.post(
                "/api/sessions",
                json={"agent_id": "echo", "agent_config": {"blob": "x" * 33_000}},
                headers=admin_hdr,
            )
        ).status_code == 422
        assert (
            await client.post("/api/admin/keys", json={"agent_id": "   "}, headers=admin_hdr)
        ).status_code == 422


# ── 5. Auth Gates, Health/Ready, Loopback Caps, Client Timings & Reaper ──────


@pytest.mark.asyncio
async def test_auth_gates_health_ready_metrics_loopback_timings_and_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turns_file = tmp_path / "turns.jsonl"
    turns_file.write_text('{"voice_mode":"cascade","total_e2e_ms":42}\n{bad-json\n', "utf-8")
    cfg = _test_config(
        tracing=TracingConfig(log_dir=str(tmp_path), turns_file="turns.jsonl"),
        limits=LimitsConfig(
            max_concurrent_sessions=5,
            max_sessions_per_client=5,
            max_loopback_sessions=2,
        ),
    )
    secrets = _test_secrets(
        GATEWAY_TURN_URLS="turn:relay.example.com:3478",
        GATEWAY_TURN_USERNAME="u",
        GATEWAY_TURN_CREDENTIAL="p",
    )
    app = create_app(config=cfg, secrets=secrets)
    gw = app.state.gateway
    admin_hdr = {"X-Admin-Key": "a" * 40}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        # Unauthenticated /api/health returns minimal payload only
        h_unauth = await client.get("/api/health")
        assert h_unauth.status_code == 200
        assert h_unauth.json() == {"status": "ok"}

        # Authenticated /api/health returns full metadata
        h_auth = await client.get("/api/health", headers=admin_hdr)
        assert h_auth.status_code == 200
        h_data = h_auth.json()
        assert h_data["turn_configured"] is True
        assert "stt" in h_data and "tts" in h_data and "s2s" in h_data and "sessions" in h_data

        # /api/ready returns 200 when healthy, 503 when shutting down or Redis/Postgres fails
        assert (await client.get("/api/ready")).status_code == 200
        gw.shutting_down = True
        assert (await client.get("/api/ready")).status_code == 503
        gw.shutting_down = False

    # /api/ready returns 503 when Postgres or Redis ping fails
    class _BrokenPg(PostgresAuthStore):
        async def ping(self) -> None:
            raise ConnectionError("pg down")

    app_bad_pg = create_app(
        config=_test_config(), secrets=_test_secrets(), auth_store=_BrokenPg("postgresql://x")
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_bad_pg), base_url="http://gw.local"
    ) as c_pg:
        r_pg = await c_pg.get("/api/ready")
        assert r_pg.status_code == 503 and r_pg.json()["reason"] == "postgres_unavailable"

    class _BrokenRedisClient:
        async def ping(self) -> None:
            raise RedisConnectionError("redis down")

    app_bad_redis = create_app(
        config=_test_config(),
        secrets=_test_secrets(),
        store=RedisSessionStore(_BrokenRedisClient()),  # type: ignore[arg-type]
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_bad_redis), base_url="http://gw.local"
    ) as c_rd:
        r_rd = await c_rd.get("/api/ready")
        assert r_rd.status_code == 503 and r_rd.json()["reason"] == "redis_unavailable"

    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        # /api/metrics requires X-Admin-Key and handles corrupt JSONL lines gracefully
        assert (await client.get("/api/metrics")).status_code == 401
        m = await client.get("/api/metrics", headers=admin_hdr)
        assert m.status_code == 200 and m.json()["latency"]["total_e2e_ms"]["n"] == 1

        # /api/agents and /api/ice-servers require auth
        assert (await client.get("/api/agents")).status_code == 401
        assert (await client.get("/api/ice-servers")).status_code == 401
        assert (await client.get("/api/agents", headers=admin_hdr)).status_code == 200
        assert (await client.get("/api/ice-servers", headers=admin_hdr)).status_code == 200

        # Session token also authenticates /api/ice-servers, /api/agents, and /api/client-timings
        sess = (
            await client.post("/api/sessions", json={"agent_id": "echo"}, headers=admin_hdr)
        ).json()
        tok_hdr = {"X-Session-Token": sess["session_token"]}
        assert (await client.get("/api/ice-servers", headers=tok_hdr)).status_code == 200
        assert (await client.get("/api/agents", headers=tok_hdr)).status_code == 200

        # /api/client-timings: requires auth + strict validation
        assert (
            await client.post(
                "/api/client-timings",
                json={"session_id": sess["session_id"], "metric": "e2e_ms", "value_ms": 50},
            )
        ).status_code == 401
        assert (
            await client.post(
                "/api/client-timings",
                json={"session_id": sess["session_id"], "metric": "bad_metric", "value_ms": 50},
                headers=tok_hdr,
            )
        ).status_code == 422
        assert (
            await client.post(
                "/api/client-timings",
                content=(
                    f'{{"session_id":"{sess["session_id"]}","metric":"e2e_ms","value_ms":NaN}}'
                ),
                headers={**tok_hdr, "Content-Type": "application/json"},
            )
        ).status_code == 422
        ok_timing = await client.post(
            "/api/client-timings",
            json={"session_id": sess["session_id"], "metric": "e2e_ms", "value_ms": 123.5},
            headers=tok_hdr,
        )
        assert ok_timing.status_code == 202
        assert (tmp_path / "client_timings.jsonl").exists()

        # /api/loopback/offer requires auth and enforces max_loopback_sessions=2
        assert (
            await client.post("/api/loopback/offer", json={"sdp": VALID_SDP, "type": "offer"})
        ).status_code == 401
        assert (
            await client.patch("/api/loopback/offer", json={"pc_id": "lb-1", "candidates": []})
        ).status_code == 401

        counter = [0]

        async def _fake_lb_offer(request: Any, webrtc_connection_callback: Any) -> dict:
            counter[0] += 1
            pid = f"lb-{counter[0]}"
            gw.loopback_tasks[pid] = asyncio.create_task(asyncio.sleep(60))
            gw.loopback_owners[pid] = "admin"
            return {"sdp": VALID_SDP, "type": "answer", "pc_id": pid}

        monkeypatch.setattr(gw.loopback_handler, "handle_web_request", _fake_lb_offer)
        r_lb1 = await client.post(
            "/api/loopback/offer",
            json={"sdp": VALID_SDP, "type": "offer"},
            headers=admin_hdr,
        )
        r_lb2 = await client.post(
            "/api/loopback/offer",
            json={"sdp": VALID_SDP, "type": "offer"},
            headers=admin_hdr,
        )
        r_lb3 = await client.post(
            "/api/loopback/offer",
            json={"sdp": VALID_SDP, "type": "offer"},
            headers=admin_hdr,
        )
        assert r_lb1.status_code == 200 and r_lb2.status_code == 200
        assert r_lb3.status_code == 429
        for t in list(gw.loopback_tasks.values()):
            t.cancel()

        # HEAD and GET on /, /console, /loopback, and static homepage assets
        assert (await client.head("/")).status_code == 200
        assert (await client.head("/console")).status_code == 200
        assert (await client.head("/loopback")).status_code == 200

        home_resp = await client.get("/")
        assert home_resp.status_code == 200
        assert "/static/home.css" in home_resp.text
        assert "/static/home.js" in home_resp.text
        assert 'href="/console"' in home_resp.text
        assert "style=" not in home_resp.text

        console_resp = await client.get("/console")
        assert console_resp.status_code == 200
        assert "/static/app.js" in console_resp.text
        assert 'id="root"' in console_resp.text

        assert (await client.get("/static/home.css")).status_code == 200
        assert (await client.get("/static/home.js")).status_code == 200


@pytest.mark.asyncio
async def test_pending_offer_reaper_and_create_session_concurrency_lock() -> None:
    clock = [1000.0]

    class _SlowStore(MemorySessionStore):
        async def create(self, rec: SessionRecord) -> None:
            await asyncio.sleep(0.025)
            await super().create(rec)

    cfg = _test_config(
        limits=LimitsConfig(
            max_concurrent_sessions=3,
            max_sessions_per_client=2,
            pending_offer_ttl_s=60.0,
        )
    )
    app = create_app(config=cfg, secrets=_test_secrets(), store=_SlowStore())
    gw = app.state.gateway
    sm = SessionManager(
        bridge=gw.bridge,
        store=gw.store,
        access=gw.access,
        config=cfg,
        clock=lambda: clock[0],
    )

    # 10 concurrent create_session calls for same owner -> at most 2 succeed (no TOCTOU bypass!)
    results = await asyncio.gather(
        *(
            sm.create_session(agent_id="echo", owner_id="user:1", client_id=f"c{i}")
            for i in range(10)
        ),
        return_exceptions=True,
    )
    ok = [r for r in results if not isinstance(r, Exception)]
    assert len(ok) == 2
    assert sm.active_session_count == 2

    # Different principal takes 3rd slot; 4th hits global capacity
    await sm.create_session(agent_id="echo", owner_id="user:2")
    assert sm.active_session_count == 3

    # Advance past pending_offer_ttl_s -> reaper frees all 3 unattached slots
    clock[0] = 1065.0
    reaped = await sm.reap_pending_offers()
    assert reaped == 3
    assert sm.active_session_count == 0
    rec = await sm.get_session(ok[0].session_id)
    assert rec is not None and rec.status == "ended" and rec.end_reason == "offer_timeout"

    # Rollback on store failure leaves 0 leaked slots
    class _BrokenStore(MemorySessionStore):
        async def create(self, rec: SessionRecord) -> None:
            raise RuntimeError("boom")

    sm_broken = SessionManager(bridge=gw.bridge, store=_BrokenStore(), access=gw.access, config=cfg)
    with pytest.raises(RuntimeError, match="boom"):
        await sm_broken.create_session(agent_id="echo", owner_id="user:1")
    assert sm_broken.active_session_count == 0


# ── 6. Auth Validation, Logout Revocation, Cookies, Rate Limit & 503 Handling ─


@pytest.mark.asyncio
async def test_email_password_validation_logout_revocation_cookies_and_domain_sep() -> None:
    # Strict email & password validation
    for bad_email in ("a\x00b@test.com", "<script>@test.com", "foo@bar..com", ".a@test.com"):
        with pytest.raises(ValueError):
            normalize_email(bad_email)
    for bad_pw in ("        ", "short", "pass\x00word123"):
        with pytest.raises(ValueError):
            hash_password(bad_pw)

    # Domain separation: console token != session token even with identical secret
    secret = "s" * 40
    csm = ConsoleSessionManager(secret)
    sam = SessionAccessManager(secret)
    c_tok, _ = csm.issue(user_id="u1", email="a@b.com")
    s_tok, _ = sam.issue(session_id="s1", agent_id="echo", client_id="c1")
    assert csm.verify(s_tok) is None
    with pytest.raises(SessionAccessError):
        sam.verify(c_tok)

    app = create_app(config=_test_config(), secrets=_test_secrets())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        # Multi-hop X-Forwarded-Proto -> Secure cookie attribute
        signup = await client.post(
            "/api/auth/signup",
            json={"email": "logout@example.com", "password": "password123"},
            headers={"X-Forwarded-Proto": "https, http"},
        )
        assert signup.status_code == 201
        set_cookie = signup.headers.get("set-cookie", "").lower()
        assert "secure" in set_cookie and "httponly" in set_cookie

        saved_cookie = client.cookies.get(CONSOLE_COOKIE_NAME)
        assert saved_cookie is not None

        # Logout revokes cookie server-side and returns matching delete_cookie flags
        # (Explicitly send Cookie header because base_url is http:// and httpx enforces Secure)
        logout = await client.post(
            "/api/auth/logout",
            headers={
                "X-Forwarded-Proto": "https, http",
                "Cookie": f"{CONSOLE_COOKIE_NAME}={saved_cookie}",
            },
        )
        assert logout.status_code == 200
        del_cookie = logout.headers.get("set-cookie", "").lower()
        assert "secure" in del_cookie and "httponly" in del_cookie

        # Replaying saved cookie after logout fails!
        replay_me = await client.get(
            "/api/auth/me",
            headers={"Cookie": f"{CONSOLE_COOKIE_NAME}={saved_cookie}"},
        )
        assert replay_me.json() == {"authenticated": False}
        replay_keys = await client.get(
            "/api/keys",
            headers={"Cookie": f"{CONSOLE_COOKIE_NAME}={saved_cookie}"},
        )
        assert replay_keys.status_code == 401

    # GATEWAY_COOKIE_SECURE=true forces Secure even without HTTPS headers
    app_sec = create_app(
        config=_test_config(),
        secrets=_test_secrets(GATEWAY_COOKIE_SECURE="true"),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_sec), base_url="http://gw.local"
    ) as client:
        r = await client.post(
            "/api/auth/signup",
            json={"email": "sec@example.com", "password": "password123"},
        )
        assert "secure" in r.headers.get("set-cookie", "").lower()


@pytest.mark.asyncio
async def test_rate_limiting_and_db_redis_outage_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _test_config(
        limits=LimitsConfig(
            rate_limit_enabled=True,
            rate_limit_window_s=60.0,
            auth_rate_limit_per_ip=20,
            auth_rate_limit_per_email=2,
            sessions_rate_limit_per_ip=2,
        )
    )
    app = create_app(config=cfg, secrets=_test_secrets())
    admin_hdr = {"X-Admin-Key": "a" * 40}

    verify_calls: list[str] = []
    from voice_gateway import app as app_module

    orig_verify = app_module.verify_password_async

    async def _spy_verify(password: str, stored_hash: str, **kwargs: Any) -> bool:
        verify_calls.append(stored_hash)
        return await orig_verify(password, stored_hash, **kwargs)

    monkeypatch.setattr(app_module, "verify_password_async", _spy_verify)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        # 2 login attempts allowed -> 3rd for same email hits 429 with Retry-After
        r1 = await client.post(
            "/api/auth/login", json={"email": "nobody@example.com", "password": "wrongpassword"}
        )
        r2 = await client.post(
            "/api/auth/login", json={"email": "nobody@example.com", "password": "wrongpassword"}
        )
        r3 = await client.post(
            "/api/auth/login", json={"email": "nobody@example.com", "password": "wrongpassword"}
        )
        assert r1.status_code == 401 and r2.status_code == 401
        assert len(verify_calls) == 2  # Dummy scrypt verify executed for unknown email!
        assert r3.status_code == 429 and "retry-after" in r3.headers

        # Sessions per-IP limit hits 429 on 3rd call
        assert (
            await client.post("/api/sessions", json={"agent_id": "echo"}, headers=admin_hdr)
        ).status_code == 201
        assert (
            await client.post("/api/sessions", json={"agent_id": "echo"}, headers=admin_hdr)
        ).status_code == 201
        assert (
            await client.post("/api/sessions", json={"agent_id": "echo"}, headers=admin_hdr)
        ).status_code == 429

    # DB outage: X-Admin-Key POST /api/sessions STILL works; DB-backed login returns 503
    class _DeadAuthStore(MemoryAuthStore):
        async def get_user_by_email(self, email: str) -> Any:
            raise ConnectionError("postgres unreachable")

        async def get_user_by_id(self, user_id: str) -> Any:
            raise ConnectionError("postgres unreachable")

    app_dead_db = create_app(
        config=_test_config(), secrets=_test_secrets(), auth_store=_DeadAuthStore()
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_dead_db), base_url="http://gw.local"
    ) as client:
        assert (
            await client.post("/api/sessions", json={"agent_id": "echo"}, headers=admin_hdr)
        ).status_code == 201
        assert (
            await client.post(
                "/api/auth/login", json={"email": "a@example.com", "password": "password123"}
            )
        ).status_code == 503

    # Redis outage maps to 503
    class _DeadRedisStore(MemorySessionStore):
        async def create(self, rec: SessionRecord) -> None:
            raise RedisConnectionError("redis down")

    app_dead_redis = create_app(
        config=_test_config(), secrets=_test_secrets(), store=_DeadRedisStore()
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_dead_redis), base_url="http://gw.local"
    ) as client:
        assert (
            await client.post("/api/sessions", json={"agent_id": "echo"}, headers=admin_hdr)
        ).status_code == 503


@pytest.mark.asyncio
async def test_redis_store_atomic_updates_and_corrupt_json_resilience() -> None:
    """Verify RedisSessionStore WATCH/MULTI/EXEC retries under contention + corrupt JSON safety."""

    class _TransactionalAsyncRedis:
        def __init__(self) -> None:
            self._kv: dict[str, str] = {}
            self._versions: dict[str, int] = {}
            self._sets: dict[str, set[str]] = {}
            self.watch_conflicts = 0

        async def ping(self) -> bool:
            return True

        async def set(self, key: str, value: str, ex: int | None = None) -> bool:
            self._kv[key] = value
            self._versions[key] = self._versions.get(key, 0) + 1
            return True

        async def get(self, key: str) -> str | None:
            return self._kv.get(key)

        async def delete(self, key: str) -> int:
            self._versions[key] = self._versions.get(key, 0) + 1
            return 1 if self._kv.pop(key, None) is not None else 0

        async def exists(self, key: str) -> int:
            return 1 if key in self._kv else 0

        async def sadd(self, key: str, *members: str) -> int:
            s = self._sets.setdefault(key, set())
            before = len(s)
            s.update(members)
            return len(s) - before

        async def srem(self, key: str, *members: str) -> int:
            s = self._sets.setdefault(key, set())
            removed = 0
            for m in members:
                if m in s:
                    s.remove(m)
                    removed += 1
            return removed

        async def smembers(self, key: str) -> set[str]:
            return set(self._sets.get(key, set()))

        def pipeline(self, *, transaction: bool = True) -> Any:
            parent = self

            class _Pipe:
                def __init__(self) -> None:
                    self._watched: dict[str, int] = {}
                    self._queued: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

                async def __aenter__(self) -> _Pipe:
                    return self

                async def __aexit__(self, *_exc: Any) -> None:
                    self._watched.clear()
                    self._queued.clear()

                async def watch(self, *keys: str) -> None:
                    for k in keys:
                        self._watched[k] = parent._versions.get(k, 0)

                async def unwatch(self) -> None:
                    self._watched.clear()

                async def get(self, key: str) -> str | None:
                    # Yield to event loop so concurrent tasks trigger genuine WatchError retries!
                    await asyncio.sleep(0)
                    return parent._kv.get(key)

                def multi(self) -> None:
                    self._queued.clear()

                def set(self, key: str, value: str, ex: int | None = None) -> _Pipe:
                    self._queued.append(("set", (key, value), {"ex": ex}))
                    return self

                def srem(self, key: str, *members: str) -> _Pipe:
                    self._queued.append(("srem", (key, *members), {}))
                    return self

                async def execute(self) -> list[Any]:
                    for k, expected_ver in self._watched.items():
                        if parent._versions.get(k, 0) != expected_ver:
                            parent.watch_conflicts += 1
                            raise WatchError(f"Watched key {k} modified concurrently")
                    out = []
                    for cmd, args, kwargs in self._queued:
                        fn = getattr(parent, cmd)
                        out.append(await fn(*args, **kwargs))
                    return out

            return _Pipe()

    fake_redis = _TransactionalAsyncRedis()
    store = RedisSessionStore(fake_redis, transcript_ttl_s=120)

    await store.create(SessionRecord(session_id="sess-atomic", agent_id="echo"))
    # Concurrent transcript appends + checkpoint update must exercise WATCH retries with 0 losses
    await asyncio.gather(
        *(
            store.append_transcript(
                "sess-atomic",
                TranscriptEntry(role="user", text=f"msg-{i}", turn_id=f"t-{i}"),
            )
            for i in range(6)
        ),
        store.set_checkpoint("sess-atomic", {"step": 6}),
    )
    assert fake_redis.watch_conflicts > 0
    rec = await store.get("sess-atomic")
    assert rec is not None
    assert len(rec.transcript) == 6
    assert {e.text for e in rec.transcript} == {f"msg-{i}" for i in range(6)}
    assert rec.agent_checkpoint == {"step": 6}

    # End reason is preserved on repeated end() calls
    await store.end("sess-atomic", "first_reason")
    await store.end("sess-atomic", "second_reason")
    ended = await store.get("sess-atomic")
    assert ended is not None and ended.end_reason == "first_reason"

    # Corrupt JSON does not crash get(), list_active(), or purge_expired()
    await fake_redis.set("vg:session:sess-corrupt", "{not valid json")
    await fake_redis.sadd("vg:active_sessions", "sess-corrupt")
    assert await store.get("sess-corrupt") is None
    assert await store.list_active() == []

    await fake_redis.set("vg:session:sess-corrupt2", "{broken")
    await fake_redis.sadd("vg:active_sessions", "sess-corrupt2")
    assert await store.purge_expired() == 1


@pytest.mark.asyncio
async def test_postgres_auth_store_schema_advisory_lock_and_constraints() -> None:
    # Uninitialized PostgresAuthStore raises RuntimeError (not AssertionError)
    uninit = PostgresAuthStore("postgresql://fake/db")
    with pytest.raises(RuntimeError, match="not initialized"):
        await uninit.get_user_by_id("usr_1")

    # Schema hygiene assertions
    assert "scope TEXT NOT NULL DEFAULT 'session'" in SCHEMA_SQL
    assert "ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS scope" in SCHEMA_SQL
    assert "idx_users_email_lower" in SCHEMA_SQL
    assert "idx_api_keys_key_hash" not in SCHEMA_SQL
    assert "revoked_console_tokens" in SCHEMA_SQL

    # Advisory lock & constraint_name check
    class UniqueViolationError(Exception):
        def __init__(self, msg: str, constraint_name: str) -> None:
            super().__init__(msg)
            self.constraint_name = constraint_name

    executed: list[str] = []

    class _Conn:
        @asynccontextmanager
        async def transaction(self):
            yield

        async def execute(self, sql: str, *args: Any) -> str:
            executed.append(sql)
            return "OK"

        async def fetchrow(self, sql: str, *args: Any) -> Any:
            if "email_dup" in str(args):
                raise UniqueViolationError("dup", "users_email_key")
            raise UniqueViolationError("pk dup", "users_pkey")

    class _Pool:
        @asynccontextmanager
        async def acquire(self):
            yield _Conn()

    pg = PostgresAuthStore("postgresql://fake/db", pool=_Pool())
    await pg.init()
    assert any("pg_advisory_xact_lock" in q for q in executed)

    with pytest.raises(DuplicateEmailError):
        await pg.create_user("email_dup@example.com", "hash")
    # Different constraint_name must NOT be misclassified as DuplicateEmailError
    with pytest.raises(UniqueViolationError):
        await pg.create_user("other@example.com", "hash")


# ── 7. Security Headers, CSRF, Body Size Limits, Lifespan & Deployment ───────


@pytest.mark.asyncio
async def test_security_headers_csrf_and_body_size_limits() -> None:
    cfg = _test_config(
        server=ServerConfig(cors_origins=["https://console.example.com"]),
        limits=LimitsConfig(max_request_body_bytes=1024),
    )
    app = create_app(config=cfg, secrets=_test_secrets())
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        # Security headers on /api/health (including HSTS on HTTPS and no-store on /api/*)
        h = await client.get("/api/health", headers={"X-Forwarded-Proto": "https"})
        assert "script-src 'self'" in h.headers["content-security-policy"]
        assert h.headers["x-frame-options"] == "DENY"
        assert h.headers["x-content-type-options"] == "nosniff"
        assert h.headers["referrer-policy"] == "strict-origin-when-cross-origin"
        assert "max-age=" in h.headers["strict-transport-security"]
        assert h.headers["cache-control"] == "no-store"

        # Sign up to get console cookie
        assert (
            await client.post(
                "/api/auth/signup",
                json={"email": "csrf@example.com", "password": "password123"},
            )
        ).status_code == 201

        # Cross-origin cookie POST with untrusted Origin -> 403
        assert (
            await client.post(
                "/api/keys",
                json={"name": "test-key"},
                headers={"Origin": "https://evil.example"},
            )
        ).status_code == 403
        # Sandboxed iframe Origin: null -> 403
        assert (
            await client.post(
                "/api/keys",
                json={"name": "test-key"},
                headers={"Origin": "null"},
            )
        ).status_code == 403
        # Untrusted Referer -> 403
        assert (
            await client.post(
                "/api/keys",
                json={"name": "test-key"},
                headers={"Referer": "https://evil.example/attack.html"},
            )
        ).status_code == 403
        # Trusted CORS origin WITHOUT X-Requested-With -> 403
        assert (
            await client.post(
                "/api/keys",
                json={"name": "test-key"},
                headers={"Origin": "https://console.example.com"},
            )
        ).status_code == 403
        # Trusted CORS origin WITH X-Requested-With: fetch -> 201
        assert (
            await client.post(
                "/api/keys",
                json={"name": "test-key"},
                headers={
                    "Origin": "https://console.example.com",
                    "X-Requested-With": "fetch",
                },
            )
        ).status_code == 201
        # Same-origin cookie POST -> 201
        assert (
            await client.post(
                "/api/keys",
                json={"name": "test-key-2"},
                headers={"Origin": "http://gw.local"},
            )
        ).status_code == 201

        # Body > max_request_body_bytes (1024) -> 413
        oversized = await client.post(
            "/api/keys",
            content=b'{"name":"' + (b"a" * 2000) + b'"}',
            headers={"Content-Type": "application/json"},
        )
        assert oversized.status_code == 413


@pytest.mark.asyncio
async def test_lifespan_graceful_shutdown_isolates_teardown_errors() -> None:
    app = create_app(config=_test_config(), secrets=_test_secrets())
    gw = app.state.gateway
    gw.ws_bridge.shutdown = AsyncMock()
    gw.webrtc_handler.close = AsyncMock(side_effect=RuntimeError("webrtc close boom"))
    gw.loopback_handler.close = AsyncMock()
    gw.auth_store.close = AsyncMock()

    async with app.router.lifespan_context(app):
        lb_task = asyncio.create_task(asyncio.sleep(60))
        gw.loopback_tasks["lb-shutdown"] = lb_task
        await gw.sessions.create_session(agent_id="echo")

    assert gw.shutting_down is True
    gw.ws_bridge.shutdown.assert_awaited_once()
    assert lb_task.cancelled()
    assert gw.sessions.active_session_count == 0
    # Error in webrtc_handler.close() did NOT skip subsequent teardown steps
    gw.loopback_handler.close.assert_awaited_once()
    gw.auth_store.close.assert_awaited_once()


def test_deployment_files_hardening() -> None:
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "USER gateway" in dockerfile
    assert "--no-install-project" in dockerfile
    assert dockerfile.index("--no-install-project") < dockerfile.index("COPY src/")
    assert 'CMD ["/app/.venv/bin/python", "scripts/run_gateway.py"]' in dockerfile

    railway = Path("railway.toml").read_text(encoding="utf-8")
    assert 'healthcheckPath = "/api/ready"' in railway

    env_example = Path(".env.example").read_text(encoding="utf-8")
    assert "GATEWAY_SESSION_SIGNING_SECRET=" in env_example
