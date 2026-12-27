"""Gate 5 tests: provider failover, Redis restart recovery, TTL retention, access & limits."""

from __future__ import annotations

import httpx
import pytest
from pipecat.frames.frames import (
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from scripts.load_test import run_benchmark
from voice_gateway.app import create_app
from voice_gateway.config import BridgeConfig, GatewayConfig, LimitsConfig, Secrets
from voice_gateway.providers.failover import ProviderHealthRegistry, build_failover_switcher
from voice_gateway.providers.fake import FakeSTTService, FakeTTSService, generate_pcm_silence
from voice_gateway.session.access import SessionAccessError, SessionAccessManager
from voice_gateway.session.models import SessionRecord, TranscriptEntry
from voice_gateway.session.redis_store import RedisSessionStore
from voice_gateway.session.store import MemorySessionStore


@pytest.mark.asyncio
async def test_stt_provider_failover_next_turn_succeeds() -> None:
    health = ProviderHealthRegistry()
    primary = FakeSTTService(
        name="gemini_primary",
        scripted_transcripts=["turn one"],
        fail_after_calls=1,
        fail_with_timeout=True,
    )
    backup = FakeSTTService(
        name="nvidia_backup",
        scripted_transcripts=["turn two on backup"],
    )
    switcher = build_failover_switcher([primary, backup], kind="stt", health=health)

    pcm = generate_pcm_silence(100, sample_rate=16000)
    down, _up = await run_test(
        switcher,
        frames_to_send=[
            InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1),
            SleepFrame(sleep=0.05),
            # Second call triggers timeout on primary -> failover to backup
            InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1),
            SleepFrame(sleep=0.05),
            # Next turn succeeds on backup!
            InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1),
            SleepFrame(sleep=0.05),
        ],
    )

    texts = [f.text for f in down if isinstance(f, TranscriptionFrame)]
    assert "turn one" in texts
    assert "turn two on backup" in texts
    assert len(health.failover_events) == 1
    assert health.failover_events[0]["from"] == "gemini_primary"
    assert health.failover_events[0]["to"] == "nvidia_backup"


@pytest.mark.asyncio
async def test_tts_provider_failover_next_turn_succeeds() -> None:
    health = ProviderHealthRegistry()
    primary = FakeTTSService(
        name="gemini_tts_primary",
        fail_after_calls=1,
        fail_with_timeout=False,
    )
    backup = FakeTTSService(name="nvidia_tts_backup")
    switcher = build_failover_switcher([primary, backup], kind="tts", health=health)

    down, _up = await run_test(
        switcher,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="First reply."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.05),
            # Second turn errors on primary -> failover to backup
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="Second reply triggers error."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.05),
            # Next turn succeeds on backup
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="Third reply on backup."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.05),
        ],
    )

    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
    assert "First reply." in primary.synthesized_texts
    assert "Third reply on backup." in backup.synthesized_texts
    assert len(health.failover_events) == 1
    assert health.failover_events[0]["to"] == "nvidia_tts_backup"


class _InMemoryAsyncRedis:
    """Minimal async Redis command stub matching redis-py 8.2 async API."""

    def __init__(self) -> None:
        self._kv: dict[str, str] = {}
        self._ttls: dict[str, int] = {}
        self._sets: dict[str, set[str]] = {}

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self._kv[key] = value
        if ex is not None:
            self._ttls[key] = ex
        return True

    async def get(self, key: str) -> str | None:
        return self._kv.get(key)

    async def delete(self, key: str) -> int:
        self._ttls.pop(key, None)
        return 1 if self._kv.pop(key, None) is not None else 0

    async def exists(self, key: str) -> int:
        return 1 if key in self._kv else 0

    async def ttl(self, key: str) -> int:
        return self._ttls.get(key, -1)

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


@pytest.mark.asyncio
async def test_redis_store_survives_gateway_restart_and_honors_ttl() -> None:
    fake_redis = _InMemoryAsyncRedis()
    store_before_restart = RedisSessionStore(fake_redis, transcript_ttl_s=60)

    rec = SessionRecord(session_id="sess-redis-1", agent_id="interview", client_id="c1")
    await store_before_restart.create(rec)
    await store_before_restart.append_transcript(
        "sess-redis-1",
        TranscriptEntry(role="user", text="My answer", turn_id="t-1"),
    )
    await store_before_restart.set_checkpoint("sess-redis-1", {"question_index": 2})

    # Simulate gateway restart: construct a brand-new RedisSessionStore pointing at same Redis
    store_after_restart = RedisSessionStore(fake_redis, transcript_ttl_s=60)
    recovered = await store_after_restart.get("sess-redis-1")
    assert recovered is not None
    assert recovered.agent_checkpoint == {"question_index": 2}
    assert len(recovered.transcript) == 1
    assert recovered.transcript[0].text == "My answer"

    ttl = await fake_redis.ttl("vg:session:sess-redis-1")
    assert 0 < ttl <= 60

    await store_after_restart.end("sess-redis-1", "done")
    assert await store_after_restart.list_active() == []


@pytest.mark.asyncio
async def test_memory_store_transcript_retention_ttl_purges_expired() -> None:
    clock = [1000.0]
    store = MemorySessionStore(transcript_ttl_s=30, clock=lambda: clock[0])
    await store.create(SessionRecord(session_id="exp-1", agent_id="echo"))
    assert await store.get("exp-1") is not None

    clock[0] = 1031.0
    assert await store.get("exp-1") is None


def test_session_access_token_verification_and_expiry() -> None:
    clock = [1000.0]
    mgr = SessionAccessManager("super-secret", ttl_s=60, clock=lambda: clock[0])
    tok, _exp = mgr.issue(session_id="s-1", agent_id="echo", client_id="c-1")

    claims = mgr.verify(tok, expected_session_id="s-1")
    assert claims.agent_id == "echo"

    with pytest.raises(SessionAccessError):
        mgr.verify(tok, expected_session_id="s-other")
    with pytest.raises(SessionAccessError):
        mgr.verify(tok + "tampered", expected_session_id="s-1")

    clock[0] = 1065.0
    with pytest.raises(SessionAccessError, match="expired"):
        mgr.verify(tok, expected_session_id="s-1")


@pytest.mark.asyncio
async def test_http_session_access_limits_and_admin_key_rotation() -> None:
    cfg = GatewayConfig(
        bridge=BridgeConfig(mode="inprocess"),
        limits=LimitsConfig(
            max_concurrent_sessions=3,
            max_sessions_per_client=2,
            require_session_token=True,
        ),
    )
    secrets = Secrets(GATEWAY_ADMIN_API_KEY="admin-secret")
    app = create_app(config=cfg, secrets=secrets, register_default_inprocess_agents=True)

    transport = httpx.ASGITransport(app=app)
    admin_hdr = {"X-Admin-Key": "admin-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        # Unauthenticated POST /api/sessions is rejected with 401
        r_unauth = await client.post("/api/sessions", json={"agent_id": "echo", "client_id": "A"})
        assert r_unauth.status_code == 401

        # Create 2 sessions for client A (allowed)
        r1 = await client.post(
            "/api/sessions", json={"agent_id": "echo", "client_id": "A"}, headers=admin_hdr
        )
        r2 = await client.post(
            "/api/sessions", json={"agent_id": "faq", "client_id": "A"}, headers=admin_hdr
        )
        assert r1.status_code == 201 and r2.status_code == 201
        s1 = r1.json()
        s2 = r2.json()

        # 3rd session for client A hits per-client limit (429)
        r3 = await client.post(
            "/api/sessions", json={"agent_id": "echo", "client_id": "A"}, headers=admin_hdr
        )
        assert r3.status_code == 429

        # Client B can take the 3rd global slot, 4th global hits max_concurrent_sessions
        r4 = await client.post(
            "/api/sessions", json={"agent_id": "interview", "client_id": "B"}, headers=admin_hdr
        )
        assert r4.status_code == 201
        r5 = await client.post(
            "/api/sessions", json={"agent_id": "echo", "client_id": "C"}, headers=admin_hdr
        )
        assert r5.status_code == 429

        # Access control: missing token -> 401; wrong session's token -> 401; valid token -> 200
        assert (await client.get(f"/api/sessions/{s1['session_id']}")).status_code == 401
        assert (
            await client.get(
                f"/api/sessions/{s1['session_id']}",
                headers={"X-Session-Token": s2["session_token"]},
            )
        ).status_code == 401
        ok = await client.get(
            f"/api/sessions/{s1['session_id']}",
            headers={"X-Session-Token": s1["session_token"]},
        )
        assert ok.status_code == 200
        assert ok.json()["agent_id"] == "echo"

        # Deleting s1 frees capacity
        d1 = await client.delete(
            f"/api/sessions/{s1['session_id']}",
            headers={"X-Session-Token": s1["session_token"]},
        )
        assert d1.status_code == 200
        r6 = await client.post(
            "/api/sessions", json={"agent_id": "echo", "client_id": "C"}, headers=admin_hdr
        )
        assert r6.status_code == 201

        # Admin key issuance, rotation, and revocation
        assert (
            await client.post("/api/admin/keys", json={"agent_id": "custom"})
        ).status_code == 401
        issued = await client.post(
            "/api/admin/keys",
            json={"agent_id": "custom"},
            headers={"X-Admin-Key": "admin-secret"},
        )
        assert issued.status_code == 201
        assert issued.json()["scope"] == "agent_ws"
        old_key = issued.json()["api_key"]
        km = app.state.gateway.key_manager
        assert km.verify_bearer(f"Bearer {old_key}") == "custom"
        assert km.verify_bearer(f"Bearer {old_key}", required_scope="agent_ws") == "custom"

        rotated = await client.post(
            "/api/admin/keys/custom/rotate",
            headers={"X-Admin-Key": "admin-secret"},
        )
        assert rotated.json()["scope"] == "agent_ws"
        new_key = rotated.json()["api_key"]
        assert km.verify_bearer(f"Bearer {old_key}") is None
        assert km.verify_bearer(f"Bearer {new_key}") == "custom"

        revoked = await client.delete(
            "/api/admin/keys/custom",
            headers={"X-Admin-Key": "admin-secret"},
        )
        assert revoked.status_code == 200
        assert km.verify_bearer(f"Bearer {new_key}") is None


@pytest.mark.asyncio
async def test_concurrent_10_sessions_load_target() -> None:
    res = await run_benchmark(sessions=10, turns=3, tts_latency_s=0.01)
    assert res["errors"] == 0
    assert res["completed_turns"] == 30
    assert res["summary"]["total_e2e_ms"]["p95"] < 2500.0
