"""Gate 6 & Gate 7 tests: S2S voice mode, switchable sessions, guardrails, load & parity."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from pipecat.frames.frames import (
    EndFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSTextFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.workers.runner import WorkerRunner

from scripts.compare_modes import run_comparison
from scripts.load_test import run_benchmark
from voice_gateway.agents.faq import FAQAgent
from voice_gateway.agents.interview import InterviewPanelAgent
from voice_gateway.app import create_app
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.config import (
    AgentPolicyConfig,
    BridgeConfig,
    GatewayConfig,
    LimitsConfig,
    Secrets,
    VoiceModeConfig,
)
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.pipeline.s2s import (
    AgentTurnRelay,
    S2SSessionProcessor,
    S2STurnTracer,
)
from voice_gateway.providers.fake import FakeLiveS2SService, generate_pcm_tone
from voice_gateway.session.models import SessionRecord
from voice_gateway.session.store import MemorySessionStore
from voice_gateway.tracing.report import load_jsonl, summarize_by_mode


@pytest.mark.asyncio
async def test_http_voice_mode_switching_and_health_flags() -> None:
    cfg = GatewayConfig(
        bridge=BridgeConfig(mode="inprocess"),
        limits=LimitsConfig(max_concurrent_sessions=5, max_sessions_per_client=5),
        voice=VoiceModeConfig(default_mode="cascade", allow_s2s=True),
    )
    secrets = Secrets(
        GATEWAY_ADMIN_API_KEY="admin-secret",
        GATEWAY_TURN_URLS="turn:relay.example.com:3478?transport=tcp",
        GATEWAY_TURN_USERNAME="u",
        GATEWAY_TURN_CREDENTIAL="p",
    )
    app = create_app(config=cfg, secrets=secrets, register_default_inprocess_agents=True)
    admin_hdr = {"X-Admin-Key": "admin-secret"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
        h = (await client.get("/api/health", headers=admin_hdr)).json()
        assert h["turn_configured"] is True
        assert h["voice_modes"]["default"] == "cascade"
        assert set(h["voice_modes"]["available"]) == {"cascade", "s2s"}

        # Default session uses cascade
        r_default = await client.post(
            "/api/sessions", json={"agent_id": "faq", "client_id": "c1"}, headers=admin_hdr
        )
        assert r_default.status_code == 201
        assert r_default.json()["voice_mode"] == "cascade"

        # Explicit S2S session uses s2s
        r_s2s = await client.post(
            "/api/sessions",
            json={"agent_id": "interview", "client_id": "c1", "voice_mode": "s2s"},
            headers=admin_hdr,
        )
        assert r_s2s.status_code == 201
        assert r_s2s.json()["voice_mode"] == "s2s"

        # Metrics endpoint includes latency_by_mode
        m = (await client.get("/api/metrics", headers=admin_hdr)).json()
        assert "latency_by_mode" in m

    # When allow_s2s=False, requesting s2s returns 403
    cfg_disabled = GatewayConfig(
        bridge=BridgeConfig(mode="inprocess"),
        voice=VoiceModeConfig(default_mode="cascade", allow_s2s=False),
    )
    app_disabled = create_app(
        config=cfg_disabled,
        secrets=Secrets(GATEWAY_ADMIN_API_KEY="admin-secret"),
        register_default_inprocess_agents=True,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_disabled), base_url="http://gw.local"
    ) as client:
        r_denied = await client.post(
            "/api/sessions",
            json={"agent_id": "faq", "client_id": "c1", "voice_mode": "s2s"},
            headers=admin_hdr,
        )
        assert r_denied.status_code == 403


@pytest.mark.asyncio
async def test_s2s_pipeline_runs_faq_agent_and_traces_jsonl(tmp_path: Path) -> None:
    reg = AgentRegistry()
    reg.register(FAQAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()

    session_id = "s2s-faq-1"
    await store.create(SessionRecord(session_id=session_id, agent_id="faq", voice_mode="s2s"))
    agent_session = await bridge.open_session(agent_id="faq", session_id=session_id)

    turns_file = tmp_path / "turns.jsonl"
    tracer = S2STurnTracer(
        session_id=session_id,
        agent_id="faq",
        output_path=turns_file,
        log_transcripts=True,
    )
    heard_tap = HeardTextTap()
    relay = AgentTurnRelay(
        session=agent_session,
        store=store,
        heard_tap=heard_tap,
        bridge_config=BridgeConfig(),
        tracer=tracer,
    )
    llm = FakeLiveS2SService(model_latency_s=0.005)

    async def _ask_agent(params) -> None:
        args = params.arguments or {}
        res = await relay.ask(str(args.get("user_text", "")))
        await params.result_callback(res.to_tool_payload())

    llm.register_function("ask_agent", _ask_agent)
    session_proc = S2SSessionProcessor(relay=relay, store=store)

    pipeline = Pipeline([llm, session_proc, heard_tap])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        observers=[tracer],
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    runner_task = asyncio.create_task(runner.run())
    await asyncio.sleep(0.03)
    res1 = await llm.simulate_user_turn("What are your support hours?")
    await asyncio.sleep(0.01)
    res2 = await llm.simulate_user_turn("How much does the Pro pricing plan cost?")
    await asyncio.sleep(0.01)
    await worker.queue_frame(EndFrame())
    await runner_task

    assert res1 is not None and "Monday" in res1["reply"]
    assert res2 is not None and "49 dollars" in res2["reply"]
    assert len(tracer.completed_turns) == 2

    rows = load_jsonl(turns_file)
    assert len(rows) == 2
    assert all(r["voice_mode"] == "s2s" for r in rows)
    assert all(r["total_e2e_ms"] is not None for r in rows)
    by_mode = summarize_by_mode(rows)
    assert "s2s" in by_mode and by_mode["s2s"]["total_e2e_ms"]["n"] == 2

    rec = await store.get(session_id)
    assert rec is not None
    assert len(rec.transcript) == 4  # 2 user + 2 assistant


@pytest.mark.asyncio
async def test_s2s_layer1_guardrails_drop_warn_and_exit() -> None:
    reg = AgentRegistry()
    reg.register(InterviewPanelAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()

    session_id = "s2s-guard-1"
    await store.create(SessionRecord(session_id=session_id, agent_id="interview", voice_mode="s2s"))
    agent_session = await bridge.open_session(agent_id="interview", session_id=session_id)

    policy = AgentPolicyConfig(min_user_words=2, profanity_action="warn_and_skip")
    tracer = S2STurnTracer(session_id=session_id, agent_id="interview", output_path=None)
    heard_tap = HeardTextTap()
    relay = AgentTurnRelay(
        session=agent_session,
        store=store,
        heard_tap=heard_tap,
        bridge_config=BridgeConfig(),
        policy=policy,
        tracer=tracer,
    )
    relay.start()
    try:
        # 1. Stray single word dropped silently
        dropped = await relay.ask("Sarah")
        assert dropped.action == "silent" and dropped.reply == ""

        # 2. Profanity returns warning without forwarding to agent
        warned = await relay.ask("this is bullshit")
        assert warned.action == "reply"
        assert "respectful" in warned.reply.lower()

        # 3. Spoken exit command returns goodbye and marks pending_end_reason
        exited = await relay.ask("please end the interview")
        assert exited.action == "end"
        assert exited.end_reason == "user_exit_command"
        assert relay.pending_end_reason == "user_exit_command"
    finally:
        await relay.shutdown("test_done")


@pytest.mark.asyncio
async def test_s2s_interruption_records_heard_text() -> None:
    reg = AgentRegistry()
    reg.register(FAQAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()

    session_id = "s2s-int-1"
    await store.create(SessionRecord(session_id=session_id, agent_id="faq", voice_mode="s2s"))
    agent_session = await bridge.open_session(agent_id="faq", session_id=session_id)

    heard_tap = HeardTextTap()
    relay = AgentTurnRelay(
        session=agent_session,
        store=store,
        heard_tap=heard_tap,
        bridge_config=BridgeConfig(),
    )
    llm = FakeLiveS2SService()
    session_proc = S2SSessionProcessor(relay=relay, store=store)
    pipeline = Pipeline([llm, session_proc, heard_tap])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    runner_task = asyncio.create_task(runner.run())
    await asyncio.sleep(0.03)

    # Ask agent and push partial spoken text through HeardTextTap before interrupting
    res = await relay.ask("What are your support hours?")
    assert res.reply
    pcm = generate_pcm_tone(40, sample_rate=24000)
    await llm.push_frame(VADUserStoppedSpeakingFrame())
    await llm.push_frame(TTSStartedFrame())
    await llm.push_frame(TTSAudioRawFrame(audio=pcm, sample_rate=24000, num_channels=1))
    await llm.push_frame(TTSTextFrame(text="Support hours are", text_type=TextType.SENTENCE))
    await asyncio.sleep(0.02)
    await worker.queue_frame(InterruptionFrame())
    await asyncio.sleep(0.02)
    await worker.queue_frame(EndFrame())
    await runner_task

    rec = await store.get(session_id)
    assert rec is not None
    assistant_entries = [e for e in rec.transcript if e.role == "assistant"]
    assert len(assistant_entries) == 1
    assert assistant_entries[0].interrupted is True
    assert "Support hours are" in assistant_entries[0].text


@pytest.mark.asyncio
async def test_gate6_s2s_load_and_gate7_mode_parity() -> None:
    bench = await run_benchmark(sessions=10, turns=2, tts_latency_s=0.005, voice_mode="s2s")
    assert bench["completed_turns"] == 20
    assert bench["errors"] == 0
    assert bench["cpu_s"] >= 0.0
    assert bench["max_rss_mb"] > 0.0

    cmp = await run_comparison(provider_latency_s=0.005)
    for agent_id, stats in cmp["parity_by_agent"].items():
        assert stats["exact_reply_matches"] == stats["turns"], f"Mismatch for {agent_id}"
        assert stats["cascade_transcript_entries"] == stats["s2s_transcript_entries"]


@pytest.mark.asyncio
async def test_s2s_live_service_config_and_relay_captions() -> None:
    from voice_gateway.config import S2SConfig
    from voice_gateway.pipeline.s2s import build_live_service

    live = build_live_service(S2SConfig(), Secrets(GOOGLE_API_KEY="fake-test-key"))
    assert live._inference_on_context_initialization is False  # noqa: SLF001

    reg = AgentRegistry()
    reg.register(FAQAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="s2s-cap-1", agent_id="faq", voice_mode="s2s"))
    agent_session = await bridge.open_session(agent_id="faq", session_id="s2s-cap-1")

    captions: list[dict] = []

    async def _on_caption(payload: dict) -> None:
        captions.append(payload)

    relay = AgentTurnRelay(
        session=agent_session,
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(),
        on_caption=_on_caption,
    )
    try:
        res = await relay.ask("What are your support hours?")
        assert "Monday" in res.reply
        types = [c["type"] for c in captions]
        assert "caption.user" in types
        assert "caption.assistant" in types

        # After end_session is triggered, further ask() calls stay silent
        end_res = await relay.ask("please end the session")
        assert end_res.action == "end"
        after_end = await relay.ask("are you still there?")
        assert after_end.action == "silent" and after_end.reply == ""
    finally:
        await relay.shutdown("test_done")
