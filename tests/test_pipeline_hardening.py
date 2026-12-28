"""Comprehensive Phase 2 production hardening regression tests for pipeline, providers, S2S,
guardrails, turn-stopping, tracing, and built-in agents.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI, Form
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndWorkerFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.pipeline.worker import ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.nvidia.stt import AudioChunkIterator
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport
from pipecat.utils.errors import ErrorCategory
from pipecat.workers.runner import WorkerRunner
from pydantic import SecretStr

from voice_gateway.agents.echo import EchoAgent
from voice_gateway.agents.faq import UNKNOWN_ANSWER, FAQAgent
from voice_gateway.agents.interview import InterviewPanelAgent, _score_answer
from voice_gateway.agents.interview_panel_adapter import MultiAgentInterviewPanelAdapter
from voice_gateway.bridge.base import AgentUnavailable
from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.config import (
    AgentPolicyConfig,
    BridgeConfig,
    GatewayConfig,
    S2SConfig,
    Secrets,
    STTConfig,
    STTProviderSpec,
    TTSConfig,
    TTSProviderSpec,
    TurnTakingConfig,
)
from voice_gateway.contract.events import (
    ErrorEvent,
    PlaybackFinished,
    SessionEnded,
    SessionStarted,
    Speak,
    TranscriptFinal,
    UserInterrupted,
)
from voice_gateway.pipeline.agent_processor import AgentBridgeProcessor, sanitize_caption_payload
from voice_gateway.pipeline.backchannel import (
    BackchannelFilterProcessor,
    InterruptionOverrideUserTurnStartStrategy,
    is_backchannel_text,
)
from voice_gateway.pipeline.builder import (
    DEFAULT_IDLE_TIMEOUT_SECS,
    build_loopback_pipeline,
    build_voice_pipeline,
    create_smart_turn_analyzer,
    create_vad_analyzer,
    install_safe_datachannel_guard,
    make_datachannel_backpressure_checker,
)
from voice_gateway.pipeline.guardrails import (
    SessionPolicyGuard,
    contains_profanity,
    is_user_exit_command,
    sanitize_spoken_text,
)
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.pipeline.s2s import (
    AgentTurnRelay,
    S2SSessionProcessor,
    S2STurnTracer,
    build_live_service,
    build_s2s_pipeline,
)
from voice_gateway.pipeline.turn_stop import (
    IncompleteUtteranceStopStrategy,
    is_incomplete_utterance,
)
from voice_gateway.providers.factory import build_stt_processor, build_tts_processor
from voice_gateway.providers.failover import (
    ProviderHealthRegistry,
    build_failover_switcher,
    classify_provider_error,
)
from voice_gateway.providers.fake import FakeLiveS2SService, FakeSTTService, FakeTTSService
from voice_gateway.providers.gemini import ResilientGeminiTTSService, RotatingGeminiSTTService
from voice_gateway.providers.nvidia import (
    ResilientNvidiaSTTService,
    ResilientNvidiaTTSService,
    _parse_language,
)
from voice_gateway.sdk.local_test import LocalTextHarness
from voice_gateway.session.models import SessionRecord
from voice_gateway.session.store import MemorySessionStore
from voice_gateway.tracing.report import load_jsonl
from voice_gateway.tracing.turn_tracer import (
    AsyncRotatingJSONLWriter,
    BoundedFrameIdCache,
    TurnTracer,
)

# ── 1. Provider Failover, Error Classification, Factory & Circuit Breaker ────


def test_classify_provider_error_covers_grpc_http_and_timeouts() -> None:
    class _FakeGrpcErr(Exception):
        def __init__(self, code_name: str) -> None:
            super().__init__(f"gRPC {code_name}")
            self._code_name = code_name

        def code(self) -> Any:
            return SimpleNamespace(name=self._code_name)

    for code_name, expected_cat, expected_timeout in [
        ("UNAUTHENTICATED", ErrorCategory.AUTHENTICATION, False),
        ("PERMISSION_DENIED", ErrorCategory.AUTHORIZATION, False),
        ("RESOURCE_EXHAUSTED", ErrorCategory.RATE_LIMIT, False),
        ("UNAVAILABLE", ErrorCategory.SERVER, False),
        ("DEADLINE_EXCEEDED", ErrorCategory.CONNECTIVITY, True),
    ]:
        cat, should_failover, is_timeout = classify_provider_error(_FakeGrpcErr(code_name))
        assert cat == expected_cat
        assert should_failover is True
        assert is_timeout is expected_timeout

    for msg, expected_cat in [
        ("HTTP 401 Unauthorized", ErrorCategory.AUTHENTICATION),
        ("HTTP 403 Forbidden", ErrorCategory.AUTHORIZATION),
        ("429 Too Many Requests", ErrorCategory.RATE_LIMIT),
        ("503 Service Unavailable", ErrorCategory.SERVER),
        ("500 Internal Server Error", ErrorCategory.SERVER),
        ("504 Gateway Timeout", ErrorCategory.CONNECTIVITY),
    ]:
        cat, should_failover, _ = classify_provider_error(None, msg)
        assert cat == expected_cat
        assert should_failover is True

    cat_to, sf_to, is_to = classify_provider_error(TimeoutError("hung"))
    assert cat_to == ErrorCategory.CONNECTIVITY and sf_to is True and is_to is True

    # Port number containing 503 shouldn't false-match 503
    cat_benign, sf_benign, _ = classify_provider_error(None, "connected on port 5030")
    assert cat_benign == ErrorCategory.UNKNOWN and sf_benign is False


@pytest.mark.asyncio
async def test_resilient_nvidia_stt_fails_over_immediately_on_grpc_error() -> None:
    svc = ResilientNvidiaSTTService(
        api_key="k",
        max_consecutive_reconnects=2,
        name="nv_stt",
    )
    loop = asyncio.get_running_loop()
    it = AudioChunkIterator(loop)
    svc._audio_iterator = it  # noqa: SLF001
    svc._request_reconnect = AsyncMock()  # noqa: SLF001
    pushed_errors: list[tuple[str, bool]] = []

    async def _fake_push_error(
        error_msg: str,
        exception: Exception | None = None,
        fatal: bool = False,
        category: ErrorCategory | None = None,
        force_treat_as_permanent: bool = False,
    ) -> None:
        pushed_errors.append((error_msg, force_treat_as_permanent))
        if force_treat_as_permanent or (category and category.is_permanent):
            await svc.set_usable(False)

    svc.push_error = _fake_push_error  # type: ignore[method-assign]

    # Unclassified drops reconnect up to max_consecutive_reconnects, then trip permanently
    await svc._handle_stream_drop(it, "server closed the gRPC stream")  # noqa: SLF001
    await svc._handle_stream_drop(it, "server closed the gRPC stream")  # noqa: SLF001
    assert svc._request_reconnect.await_count == 2  # noqa: SLF001
    assert svc.is_usable is True

    await svc._handle_stream_drop(it, "server closed the gRPC stream")  # noqa: SLF001
    assert svc.is_usable is False
    assert pushed_errors[-1][1] is True

    # Immediate permanent failover on gRPC UNAUTHENTICATED / UNAVAILABLE / RESOURCE_EXHAUSTED
    for reason in ("gRPC UNAUTHENTICATED: bad key", "gRPC UNAVAILABLE: down", "429 quota"):
        svc2 = ResilientNvidiaSTTService(api_key="k", name="nv_stt_2")
        svc2._audio_iterator = it  # noqa: SLF001
        svc2._request_reconnect = AsyncMock()  # noqa: SLF001
        captured: list[bool] = []

        async def _capture(
            error_msg: str,
            exception: Exception | None = None,
            fatal: bool = False,
            category: ErrorCategory | None = None,
            force_treat_as_permanent: bool = False,
            _svc: ResilientNvidiaSTTService = svc2,
            _cap: list[bool] = captured,
        ) -> None:
            _cap.append(force_treat_as_permanent)
            await _svc.set_usable(False)

        svc2.push_error = _capture  # type: ignore[method-assign]
        await svc2._handle_stream_drop(it, reason)  # noqa: SLF001
        assert svc2._request_reconnect.await_count == 0  # noqa: SLF001
        assert svc2.is_usable is False
        assert captured == [True]


@pytest.mark.asyncio
async def test_resilient_tts_providers_fail_over_immediately_on_error_and_timeout() -> None:
    health = ProviderHealthRegistry()

    # 1. ResilientGeminiTTSService yielding 429 ErrorFrame -> immediate failover on first turn
    class _FailingGeminiTTS(ResilientGeminiTTSService):
        def __init__(self, mode: str, **kwargs: Any) -> None:
            super().__init__(api_key="fake-key", use_genai=True, request_timeout_s=0.05, **kwargs)
            self._mode = mode

        async def _run_genai_tts(self, text: str, context_id: str) -> AsyncIterator[Frame]:
            if self._mode == "429":
                yield ErrorFrame(error="Gemini GenAI TTS generation error: 429 RESOURCE_EXHAUSTED")
                return
            await asyncio.sleep(1.0)
            yield ErrorFrame(error="never")

    primary_429 = _FailingGeminiTTS("429", name="gemini_tts_429")
    backup = FakeTTSService(name="backup_tts")
    switcher = build_failover_switcher([primary_429, backup], kind="tts", health=health)

    await run_test(
        switcher,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="First turn fails 429."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.06),
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="Second turn on backup."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.06),
        ],
    )
    assert primary_429.is_usable is False
    assert "Second turn on backup." in backup.synthesized_texts
    assert len(health.failover_events) == 1
    assert health.failover_events[0]["from"] == "gemini_tts_429"
    assert health.failover_events[0]["to"] == "backup_tts"

    # 2. ResilientGeminiTTSService hanging -> times out at request_timeout_s & fails over
    health2 = ProviderHealthRegistry()
    primary_hang = _FailingGeminiTTS("hang", name="gemini_tts_hang")
    backup2 = FakeTTSService(name="backup_tts_2")
    switcher2 = build_failover_switcher([primary_hang, backup2], kind="tts", health=health2)
    await run_test(
        switcher2,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="Hung turn."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.12),
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="Recovered turn."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.06),
        ],
    )
    assert primary_hang.is_usable is False
    assert "Recovered turn." in backup2.synthesized_texts
    assert len(health2.failover_events) == 1

    # 3. ResilientNvidiaTTSService receiving gRPC UNAVAILABLE in run_tts -> fails over immediately
    class _FailingNvidiaTTS(ResilientNvidiaTTSService):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(api_key="fake-nv", request_timeout_s=0.05, **kwargs)

        async def setup(self, setup: Any) -> None:
            # Skip real Riva client initialization in unit test
            await super(ResilientNvidiaTTSService, self).setup(setup)  # type: ignore[misc]

        async def _run_tts_per_sentence(self, text: str, context_id: str) -> AsyncIterator[Frame]:
            raise RuntimeError("gRPC UNAVAILABLE: upstream down")
            yield  # pragma: no cover

    health3 = ProviderHealthRegistry()
    nv_primary = _FailingNvidiaTTS(name="nv_tts_fail")
    nv_primary._service = SimpleNamespace()  # noqa: SLF001
    nv_primary._settings.synthesis_mode = (  # noqa: SLF001
        ResilientNvidiaTTSService.__mro__[1]._settings_class.synthesis_mode.default  # type: ignore[attr-defined]
        if hasattr(ResilientNvidiaTTSService.__mro__[1], "_settings_class")
        else nv_primary._settings.synthesis_mode
    )
    from pipecat.services.nvidia.tts import NvidiaTTSSynthesisMode

    nv_primary._settings.synthesis_mode = NvidiaTTSSynthesisMode.PER_SENTENCE  # noqa: SLF001
    backup3 = FakeTTSService(name="gemini_backup")
    switcher3 = build_failover_switcher([nv_primary, backup3], kind="tts", health=health3)
    await run_test(
        switcher3,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="Fail nvidia."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.06),
            LLMFullResponseStartFrame(),
            LLMTextFrame(text="Speak on backup."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.06),
        ],
    )
    assert nv_primary.is_usable is False
    assert "Speak on backup." in backup3.synthesized_texts
    assert len(health3.failover_events) == 1


def test_factory_skips_unconfigured_fallbacks_and_inherits_settings() -> None:
    only_google = Secrets(GOOGLE_API_KEY=SecretStr("g-key"), NVIDIA_API_KEY=None)
    stt_cfg = STTConfig(
        provider="gemini",
        languages=["en-IN", "en-US"],
        vocabulary=["Pipecat", "WebRTC"],
        fallbacks=[STTProviderSpec(provider="nvidia", model="nemotron-asr-streaming")],
    )
    # Missing NVIDIA fallback key must NOT crash session start!
    proc = build_stt_processor(stt_cfg, only_google)
    assert isinstance(proc, RotatingGeminiSTTService)

    # Missing primary NVIDIA key falls back cleanly to configured Gemini fallback
    tts_cfg = TTSConfig(
        provider="nvidia",
        sample_rate=24000,
        fallbacks=[TTSProviderSpec(provider="gemini", model="gemini-3.8-flash-lite-tts")],
    )
    tts_proc = build_tts_processor(tts_cfg, only_google)
    assert isinstance(tts_proc, ResilientGeminiTTSService)

    # When both keys exist, fallback inherits languages & vocabulary from primary
    both = Secrets(
        GOOGLE_API_KEY=SecretStr("g-key"),
        NVIDIA_API_KEY=SecretStr("n-key"),
    )
    sw = build_stt_processor(stt_cfg, both)
    assert isinstance(sw, ServiceSwitcher)
    nv_svc = sw.services[1]
    assert nv_svc._settings.language == Language.EN_IN  # noqa: SLF001
    assert "Pipecat" in nv_svc._settings.boosted_lm_words  # noqa: SLF001

    # When NO providers are configured, still raises ValueError
    empty = Secrets(GOOGLE_API_KEY=None, NVIDIA_API_KEY=None)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        build_stt_processor(stt_cfg, empty)


def test_provider_health_circuit_breaker_cooldown_half_open_and_bounded_events() -> None:
    now = [100.0]
    health = ProviderHealthRegistry(
        cooldown_s=30.0,
        failure_threshold=2,
        max_failover_events=5,
        clock=lambda: now[0],
    )

    # Trigger failover on primary#0 -> opens circuit for canonical "primary"
    health.record_failover("tts", "primary#0", "backup#0")
    assert health.circuit_state("primary#99") == "open"
    assert health.is_cooling_down("primary#99") is True
    assert "timestamp" in health.failover_events[0]

    # New session orders [backup, primary] while primary is cooling down
    p1 = FakeTTSService(name="primary#1")
    b1 = FakeTTSService(name="backup#1")
    sw1 = build_failover_switcher([p1, b1], kind="tts", health=health)
    assert isinstance(sw1, ServiceSwitcher)
    assert sw1.services[0].name == "backup#1"

    # After cooldown elapses -> half-open: FIRST new session gets probe on primary
    now[0] = 135.0
    assert health.circuit_state("primary#2") == "half_open"
    p2 = FakeTTSService(name="primary#2")
    b2 = FakeTTSService(name="backup#2")
    sw2 = build_failover_switcher([p2, b2], kind="tts", health=health)
    assert isinstance(sw2, ServiceSwitcher)
    assert sw2.services[0].name == "primary#2"

    # Concurrent session while probe is in flight stays on backup (no stampede)
    p3 = FakeTTSService(name="primary#3")
    b3 = FakeTTSService(name="backup#3")
    sw3 = build_failover_switcher([p3, b3], kind="tts", health=health)
    assert isinstance(sw3, ServiceSwitcher)
    assert sw3.services[0].name == "backup#3"

    # Probe succeeds -> circuit closes!
    health.record_success("primary#2")
    assert health.circuit_state("primary#4") == "closed"
    assert health.is_cooling_down("primary#4") is False

    # Bounded failover_events deque
    for i in range(10):
        health.record_failover("tts", f"p{i}", "backup")
    assert len(health.failover_events) == 5


def test_nvidia_parse_language_logs_warning_on_unknown_code() -> None:
    warnings: list[str] = []
    sink_id = logger.add(lambda msg: warnings.append(str(msg)), level="WARNING")
    try:
        lang = _parse_language("xx-ZZ")
        assert lang == Language.EN_US
        assert any("xx-ZZ" in w for w in warnings)
    finally:
        logger.remove(sink_id)


# ── 2. RotatingGeminiSTTService Fixes ────────────────────────────────────────


@pytest.mark.asyncio
async def test_rotating_gemini_stt_out_of_band_concurrency_and_failure_safety() -> None:
    now = [100.0]
    svc = RotatingGeminiSTTService(
        api_key="test-key",
        rotate_after_s=540.0,
        awaiting_final_timeout_s=0.05,
        clock=lambda: now[0],
    )
    svc._session_opened_at = 100.0  # noqa: SLF001
    svc.push_frame = AsyncMock()  # type: ignore[method-assign]
    svc._send_finalization_signal = AsyncMock()  # noqa: SLF001

    reconnect_task_ids: list[asyncio.Task[Any] | None] = []
    reconnect_started = asyncio.Event()
    allow_finish = asyncio.Event()

    async def _slow_reconnect() -> None:
        reconnect_task_ids.append(asyncio.current_task())
        reconnect_started.set()
        await allow_finish.wait()

    svc._request_reconnect = _slow_reconnect  # type: ignore[method-assign]
    now[0] = 700.0

    # Simulate calling _maybe_rotate_in_silence from INSIDE _receive_task
    receive_task_holder: list[asyncio.Task[Any]] = []

    async def _fake_receive() -> bool:
        return await svc._maybe_rotate_in_silence()  # noqa: SLF001

    recv_task = asyncio.create_task(_fake_receive())
    svc._receive_task = recv_task  # noqa: SLF001
    receive_task_holder.append(recv_task)
    scheduled = await recv_task
    assert scheduled is True

    await asyncio.wait_for(reconnect_started.wait(), timeout=1.0)
    # Reconnect MUST have run on a separate task, NEVER on _receive_task!
    assert reconnect_task_ids[0] is not recv_task

    # Concurrent second trigger while rotation is in progress is ignored
    assert await svc._maybe_rotate_in_silence() is False  # noqa: SLF001
    allow_finish.set()
    await asyncio.sleep(0.02)
    assert svc.rotation_count == 1
    assert len(reconnect_task_ids) == 1

    # Failed reconnect must NOT increment rotation_count or reset _session_opened_at
    now[0] = 1400.0
    prev_opened_at = svc._session_opened_at  # noqa: SLF001

    async def _failing_reconnect() -> None:
        svc._last_reconnect_failed = True  # noqa: SLF001

    svc._request_reconnect = _failing_reconnect  # type: ignore[method-assign]
    svc._receive_task = None  # noqa: SLF001
    assert await svc._maybe_rotate_in_silence() is False  # noqa: SLF001
    assert svc.rotation_count == 1
    assert svc._session_opened_at == prev_opened_at  # noqa: SLF001
    assert svc.is_rotation_due() is True


@pytest.mark.asyncio
async def test_rotating_gemini_stt_clears_stale_awaiting_final_on_vad_false_positive() -> None:
    now = [100.0]
    svc = RotatingGeminiSTTService(
        api_key="test-key",
        rotate_after_s=540.0,
        awaiting_final_timeout_s=0.05,
        clock=lambda: now[0],
    )
    svc._session_opened_at = 100.0  # noqa: SLF001
    svc._request_reconnect = AsyncMock()  # noqa: SLF001
    svc._send_finalization_signal = AsyncMock()  # noqa: SLF001
    svc.push_frame = AsyncMock()  # type: ignore[method-assign]

    now[0] = 700.0
    # VAD false positive (cough/click): VAD stop sets _awaiting_final=True, no transcript arrives
    await svc.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert svc.awaiting_final is True
    assert svc.rotation_count == 0

    # After awaiting_final_timeout_s, stale flag clears and rotation triggers automatically!
    await asyncio.sleep(0.10)
    assert svc.awaiting_final is False
    assert svc.rotation_count == 1
    svc._request_reconnect.assert_awaited_once()  # noqa: SLF001


# ── 3. Pipeline Permanent Failure, S2S, Disconnect, ONNX Cache & DataChannel ─


class _NullIOProcessor(FrameProcessor):
    def __init__(self, *, record_messages: list[dict[str, Any]] | None = None) -> None:
        super().__init__()
        self._record_messages = record_messages

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if (
            self._record_messages is not None
            and isinstance(frame, OutputTransportMessageUrgentFrame)
            and isinstance(frame.message, dict)
        ):
            self._record_messages.append(frame.message)
        await self.push_frame(frame, direction)


class _DummyTransport(BaseTransport):
    def __init__(self) -> None:
        super().__init__()
        self.sent_messages: list[dict[str, Any]] = []
        self._in = _NullIOProcessor()
        self._out = _NullIOProcessor(record_messages=self.sent_messages)

    def input(self) -> FrameProcessor:
        return self._in

    def output(self) -> FrameProcessor:
        return self._out


@pytest.mark.asyncio
async def test_cascade_pipeline_unusable_policy_ends_and_notifies(tmp_path: Path) -> None:
    reg = AgentRegistry()
    reg.register(EchoAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="unusable-1", agent_id="echo"))
    agent_sess = await bridge.open_session(agent_id="echo", session_id="unusable-1")

    transport = _DummyTransport()
    ended_reasons: list[str] = []

    async def _on_end(reason: str) -> None:
        ended_reasons.append(reason)

    cfg = GatewayConfig()
    cfg.tracing.log_dir = str(tmp_path)
    cfg.turn_taking.use_smart_turn = False
    failing_stt = FakeSTTService(fail_after_calls=0)
    bundle = build_voice_pipeline(
        transport=transport,
        agent_session=agent_sess,
        store=store,
        config=cfg,
        secrets=Secrets(),
        stt_override=failing_stt,
        tts_override=FakeTTSService(),
        enable_vad=False,
        on_session_end=_on_end,
    )
    assert bundle.task._processor_unusable_policy == ProcessorUnusablePolicy.END  # noqa: SLF001
    assert bundle.task._idle_timeout_secs == DEFAULT_IDLE_TIMEOUT_SECS  # noqa: SLF001

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(bundle.task)
    run_task = asyncio.create_task(runner.run())
    await asyncio.sleep(0.03)
    await bundle.task.queue_frame(
        InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
    )
    # Pipeline MUST exit cleanly on its own (no 5-minute hang!)
    await asyncio.wait_for(run_task, timeout=2.0)

    assert ended_reasons == ["provider_error"]
    rec = await store.get("unusable-1")
    assert rec is not None and rec.status == "ended" and rec.end_reason == "provider_error"
    msg_types = [m.get("type") for m in transport.sent_messages]
    assert "caption.system" in msg_types
    assert "session.ended" in msg_types


@pytest.mark.asyncio
async def test_s2s_live_service_compression_unusable_policy_and_callback_safety(
    tmp_path: Path,
) -> None:
    live = build_live_service(S2SConfig(), Secrets(GOOGLE_API_KEY="test-key"))
    cwc = live._settings.context_window_compression  # noqa: SLF001
    assert cwc is not None and cwc.enabled is True

    reg = AgentRegistry()
    reg.register(EchoAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="s2s-unusable", agent_id="echo", voice_mode="s2s"))
    agent_sess = await bridge.open_session(agent_id="echo", session_id="s2s-unusable")

    transport = _DummyTransport()
    health = ProviderHealthRegistry()
    cfg = GatewayConfig()
    cfg.tracing.log_dir = str(tmp_path)
    llm = FakeLiveS2SService()
    bundle = build_s2s_pipeline(
        transport=transport,
        agent_session=agent_sess,
        store=store,
        config=cfg,
        secrets=Secrets(),
        health=health,
        llm_override=llm,
        enable_vad=False,
    )
    assert bundle.task._processor_unusable_policy == ProcessorUnusablePolicy.END  # noqa: SLF001
    assert bundle.task._idle_timeout_secs == DEFAULT_IDLE_TIMEOUT_SECS  # noqa: SLF001

    # Verify _ask_agent ALWAYS invokes result_callback even when relay.ask raises
    bundle.relay.ask = AsyncMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
    cb = AsyncMock()
    params = SimpleNamespace(arguments={"user_text": "hello"}, result_callback=cb)
    await llm._handlers["ask_agent"](params)  # noqa: SLF001
    cb.assert_awaited_once()
    payload = cb.call_args[0][0]
    assert payload["action"] == "reply" and "problem" in payload["reply"].lower()

    # Loopback worker also sets idle timeout and END policy
    lb = build_loopback_pipeline(transport)
    assert lb._idle_timeout_secs == DEFAULT_IDLE_TIMEOUT_SECS  # noqa: SLF001
    assert lb._processor_unusable_policy == ProcessorUnusablePolicy.END  # noqa: SLF001


@pytest.mark.asyncio
async def test_agent_bridge_handles_unavailable_sends_close_error_reader_crash_and_post_final() -> (
    None
):
    # 1. AgentUnavailable on Interim + TranscriptFinal + failing close()
    class _OfflineSession:
        session_id = "sess-offline"
        agent_id = "echo"
        is_connected = False

        def __init__(self) -> None:
            self.reader_cancelled = False

        async def send(self, event: Any) -> None:
            raise AgentUnavailable("reconnecting")

        async def events(self) -> AsyncIterator[Any]:
            try:
                await asyncio.sleep(10.0)
                if False:  # pragma: no cover
                    yield None
            except asyncio.CancelledError:
                self.reader_cancelled = True
                raise

        async def wait_reconnected(self, timeout_s: float) -> bool:
            await asyncio.sleep(0.01)
            return False

        async def close(self, reason: str = "normal") -> None:
            raise RuntimeError("close exploded")

    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="sess-offline", agent_id="echo"))
    sess = _OfflineSession()
    proc = AgentBridgeProcessor(
        session=sess,  # type: ignore[arg-type]
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(reconnect_wait_s=0.02),
        emit_captions=False,
        on_session_end=None,  # Verify upstream EndWorkerFrame path!
    )
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "hello there"})
    down, up = await run_test(
        proc,
        frames_to_send=[
            InterimTranscriptionFrame(text="hel", user_id="u", timestamp=""),
            LLMContextFrame(context=ctx),
            SleepFrame(sleep=0.08),
        ],
    )
    assert sess.reader_cancelled is True
    assert any(isinstance(f, EndWorkerFrame) for f in up)
    assert any(isinstance(f, LLMTextFrame) and "lost connection" in f.text.lower() for f in down)

    # 2. Fatal reader crash triggers on_session_end
    class _CrashingReaderSession:
        session_id = "sess-crash"
        agent_id = "echo"
        is_connected = True

        async def send(self, event: Any) -> None:
            return None

        async def events(self) -> AsyncIterator[Any]:
            await asyncio.sleep(0.02)
            raise RuntimeError("corrupt transport")
            yield  # pragma: no cover

        async def wait_reconnected(self, timeout_s: float) -> bool:
            return False

        async def close(self, reason: str = "normal") -> None:
            return None

    await store.create(SessionRecord(session_id="sess-crash", agent_id="echo"))
    crash_reasons: list[str] = []

    async def _on_crash_end(reason: str) -> None:
        crash_reasons.append(reason)

    proc2 = AgentBridgeProcessor(
        session=_CrashingReaderSession(),  # type: ignore[arg-type]
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(),
        emit_captions=False,
        on_session_end=_on_crash_end,
    )
    await run_test(proc2, frames_to_send=[SleepFrame(sleep=0.08)])
    assert crash_reasons == ["agent_reader_error"]

    # 3. Post-final duplicate Speak is dropped
    class _DupSpeakSession:
        session_id = "sess-dup"
        agent_id = "echo"
        is_connected = True

        def __init__(self) -> None:
            self._q: asyncio.Queue[Any] = asyncio.Queue()

        async def send(self, event: Any) -> None:
            if isinstance(event, TranscriptFinal):
                await self._q.put(
                    Speak(
                        agent_id="echo",
                        session_id="sess-dup",
                        seq=2,
                        turn_id=event.turn_id,
                        text="Final answer.",
                        final=True,
                    )
                )
                await self._q.put(
                    Speak(
                        agent_id="echo",
                        session_id="sess-dup",
                        seq=3,
                        turn_id=event.turn_id,
                        text="Duplicate post-final ghost.",
                        final=True,
                    )
                )

        async def events(self) -> AsyncIterator[Any]:
            while True:
                item = await self._q.get()
                if item is None:
                    break
                yield item

        async def wait_reconnected(self, timeout_s: float) -> bool:
            return False

        async def close(self, reason: str = "normal") -> None:
            await self._q.put(None)

    await store.create(SessionRecord(session_id="sess-dup", agent_id="echo"))
    proc3 = AgentBridgeProcessor(
        session=_DupSpeakSession(),  # type: ignore[arg-type]
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(),
        emit_captions=False,
    )
    ctx3 = LLMContext()
    ctx3.add_message({"role": "user", "content": "ping"})
    down3, _ = await run_test(
        proc3,
        frames_to_send=[LLMContextFrame(context=ctx3), SleepFrame(sleep=0.06)],
    )
    spoken3 = [getattr(f, "text", "") for f in down3 if hasattr(f, "text")]
    assert any("Final answer." in t for t in spoken3)
    assert all("Duplicate post-final ghost." not in t for t in spoken3)


@pytest.mark.asyncio
async def test_s2s_relay_disconnect_blocked_session_end_immediate_grace_and_shutdown() -> None:
    class _S2SSession:
        session_id = "s2s-disc"
        agent_id = "faq"
        is_connected = True

        def __init__(self) -> None:
            self._q: asyncio.Queue[Any] = asyncio.Queue()
            self.fail_send = False
            self.reconnect_ok = False
            self.reader_cancelled = False

        async def send(self, event: Any) -> None:
            if self.fail_send and isinstance(event, TranscriptFinal):
                raise AgentUnavailable("socket down")
            if isinstance(event, TranscriptFinal):
                if event.text == "drop mid turn":
                    # Disconnect with turn_id=None must wake pending queue immediately!
                    await self._q.put(
                        ErrorEvent(
                            agent_id="faq",
                            session_id="s2s-disc",
                            seq=2,
                            code="agent_disconnected",
                            message="dropped",
                            turn_id=None,
                        )
                    )
                elif event.text == "try end then reply":
                    # Blocked SessionEnded must NOT kill reader!
                    await self._q.put(
                        SessionEnded(
                            agent_id="faq",
                            session_id="s2s-disc",
                            seq=3,
                            reason="agent_tried",
                        )
                    )
                    await self._q.put(
                        Speak(
                            agent_id="faq",
                            session_id="s2s-disc",
                            seq=4,
                            turn_id=event.turn_id,
                            text="Still alive after blocked end.",
                            final=True,
                        )
                    )

        async def events(self) -> AsyncIterator[Any]:
            try:
                while True:
                    item = await self._q.get()
                    if item is None:
                        break
                    yield item
            except asyncio.CancelledError:
                self.reader_cancelled = True
                raise

        async def wait_reconnected(self, timeout_s: float) -> bool:
            await asyncio.sleep(0.01)
            return self.reconnect_ok

        async def close(self, reason: str = "normal") -> None:
            raise RuntimeError("close failure")

    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="s2s-disc", agent_id="faq", voice_mode="s2s"))
    sess = _S2SSession()
    relay = AgentTurnRelay(
        session=sess,  # type: ignore[arg-type]
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(reconnect_wait_s=0.02),
        policy=AgentPolicyConfig(allow_agent_end_session=False),
        tool_timeout_s=5.0,
    )
    # 1. Blocked SessionEnded must NOT break _read_events loop
    res_ok = await relay.ask("try end then reply")
    assert res_ok.reply == "Still alive after blocked end."
    assert relay.pending_end_reason is None

    # 2. Mid-turn agent_disconnected (turn_id=None) wakes immediately (well under 5.0s timeout)
    t0 = asyncio.get_running_loop().time()
    res_disc = await relay.ask("drop mid turn")
    elapsed = asyncio.get_running_loop().time() - t0
    assert elapsed < 1.0
    assert res_disc.action == "end"
    assert res_disc.end_reason == "agent_disconnected"
    assert relay.pending_end_reason == "agent_disconnected"

    # 3. shutdown() cancels reader even when session.close() raises
    await relay.shutdown("done")
    assert sess.reader_cancelled is True

    # 4. S2SSessionProcessor arms _end_after_grace IMMEDIATELY when pending_end_reason is set
    # even when Gemini emits NO TTSAudioRawFrame!
    await store.create(SessionRecord(session_id="s2s-grace", agent_id="faq", voice_mode="s2s"))
    sess2 = _S2SSession()
    sess2.fail_send = True
    ended: list[str] = []

    async def _on_s2s_end(reason: str) -> None:
        ended.append(reason)

    relay2 = AgentTurnRelay(
        session=sess2,  # type: ignore[arg-type]
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(reconnect_wait_s=0.01),
    )
    proc = S2SSessionProcessor(
        relay=relay2,
        store=store,
        on_session_end=_on_s2s_end,
        end_grace_s=0.04,
    )
    res_unavail = await relay2.ask("hello while offline")
    assert res_unavail.action == "end"
    await asyncio.sleep(0.08)
    assert ended == ["agent_disconnected"]
    await relay2.shutdown("done")
    assert proc._ended is True  # noqa: SLF001


def test_datachannel_guard_and_onnx_model_caching() -> None:
    # Oversized payload truncation
    huge = {"type": "caption.assistant", "text": "x" * 20000}
    trimmed = sanitize_caption_payload(huge, max_bytes=1024)
    assert len(json.dumps(trimmed).encode("utf-8")) <= 1024
    assert trimmed["text"].endswith("...")

    # DataChannel guard drops backpressured interim partials and suppresses closed errors
    sent: list[Any] = []
    dc = SimpleNamespace(readyState="open", bufferedAmount=100_000)
    conn = SimpleNamespace(
        _data_channel=dc,
        send_app_message=lambda msg: sent.append(msg),
    )
    transport = SimpleNamespace(_client=SimpleNamespace(_webrtc_connection=conn))
    install_safe_datachannel_guard(transport, max_bytes=1024, backpressure_bytes=65536)
    checker = make_datachannel_backpressure_checker(transport, threshold_bytes=65536)
    assert checker() is True

    # Interim partial dropped under backpressure; final message still delivered & truncated
    conn.send_app_message({"type": "caption.user", "text": "par", "final": False})
    assert sent == []
    conn.send_app_message({"type": "caption.assistant", "text": "a" * 5000, "final": True})
    assert len(sent) == 1
    assert len(json.dumps(sent[0]).encode("utf-8")) <= 1024

    # Closed DataChannel never raises
    dc.readyState = "closed"
    conn.send_app_message({"type": "session.ended", "reason": "done"})
    assert len(sent) == 1

    # Shared read-only ONNX InferenceSession caching with isolated per-session state
    cfg = TurnTakingConfig()
    v1 = create_vad_analyzer(cfg)
    v2 = create_vad_analyzer(cfg)
    assert v1._model.session is v2._model.session  # noqa: SLF001
    assert v1._model is not v2._model  # noqa: SLF001

    st1 = create_smart_turn_analyzer(cfg)
    st2 = create_smart_turn_analyzer(cfg)
    assert st1._session is st2._session  # noqa: SLF001
    assert st1 is not st2


# ── 4. Slow-Filler, Turn-Overlap & HeardTextTap Races ────────────────────────


@pytest.mark.asyncio
async def test_slow_filler_isolated_from_heard_tap_tracer_and_playback_finished() -> None:
    class _DelayedReplyAgent(AgentHandler):
        agent_id: ClassVar[str] = "delayed"

        def __init__(self) -> None:
            self.playback_finished_turns: list[str] = []

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            await asyncio.sleep(0.08)
            yield "Actual real answer."

        async def on_playback_finished(self, event: PlaybackFinished) -> None:
            self.playback_finished_turns.append(event.turn_id)

    agent = _DelayedReplyAgent()
    reg = AgentRegistry()
    reg.register(agent)
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="filler-iso", agent_id="delayed"))
    agent_sess = await bridge.open_session(agent_id="delayed", session_id="filler-iso")

    heard_tap = HeardTextTap()
    tracer = TurnTracer(session_id="filler-iso", agent_id="delayed", output_path=None)
    proc = AgentBridgeProcessor(
        session=agent_sess,
        store=store,
        heard_tap=heard_tap,
        bridge_config=BridgeConfig(
            slow_filler_s=0.03,
            turn_timeout_s=1.0,
            slow_filler_text="Just a moment.",
        ),
        tracer=tracer,
        emit_captions=False,
    )

    class _PlaybackTap(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)
            if isinstance(frame, TTSStoppedFrame):
                await self.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)

    tts = FakeTTSService(chunks_per_utterance=1, chunk_duration_ms=20)
    pipeline = Pipeline([proc, tts, _PlaybackTap(), heard_tap])
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "explain distributed locks"})

    await run_test(
        pipeline,
        frames_to_send=[
            VADUserStoppedSpeakingFrame(),
            TranscriptionFrame(text="explain distributed locks", user_id="u", timestamp=""),
            LLMContextFrame(context=ctx),
            SleepFrame(sleep=0.22),
        ],
        observers=[tracer],
    )

    # Filler must NOT appear in saved transcript or TurnTracer assistant_text!
    rec = await store.get("filler-iso")
    assert rec is not None
    asst = [e for e in rec.transcript if e.role == "assistant"]
    assert len(asst) == 1
    assert asst[0].text == "Actual real answer."
    assert "Just a moment." not in asst[0].text
    assert len(agent.playback_finished_turns) == 1
    assert len(tracer.completed_turns) == 1
    assert tracer.completed_turns[0].assistant_text == "Actual real answer."


@pytest.mark.asyncio
async def test_turn_overlap_cancels_prior_uses_full_text_and_bounds_cancelled() -> None:
    sent_events: list[Any] = []

    class _ManualSession:
        session_id = "overlap-1"
        agent_id = "echo"
        is_connected = True

        def __init__(self) -> None:
            self._q: asyncio.Queue[Any] = asyncio.Queue()

        async def send(self, event: Any) -> None:
            sent_events.append(event)
            if isinstance(event, TranscriptFinal) and event.text == "second question":
                await self._q.put(
                    Speak(
                        agent_id="echo",
                        session_id="overlap-1",
                        seq=5,
                        turn_id=event.turn_id,
                        text="Sentence one.",
                        final=False,
                    )
                )
                await self._q.put(
                    Speak(
                        agent_id="echo",
                        session_id="overlap-1",
                        seq=6,
                        turn_id=event.turn_id,
                        text="Sentence two.",
                        final=True,
                    )
                )

        async def events(self) -> AsyncIterator[Any]:
            while True:
                item = await self._q.get()
                if item is None:
                    break
                yield item

        async def wait_reconnected(self, timeout_s: float) -> bool:
            return False

        async def close(self, reason: str = "normal") -> None:
            await self._q.put(None)

    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="overlap-1", agent_id="echo"))
    heard_tap = HeardTextTap()
    proc = AgentBridgeProcessor(
        session=_ManualSession(),  # type: ignore[arg-type]
        store=store,
        heard_tap=heard_tap,
        bridge_config=BridgeConfig(slow_filler_s=0.0, turn_timeout_s=5.0),
        emit_captions=False,
    )

    # Pre-seed >300 cancelled turn IDs to confirm bounded eviction (<= 256)
    for i in range(300):
        proc._mark_turn_cancelled(f"old-{i}")  # noqa: SLF001
    assert len(proc.cancelled_turns) == 256

    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "first question"})
    ctx1 = LLMContext(messages=list(ctx.get_messages()))
    ctx.add_message({"role": "user", "content": "second question"})
    ctx2 = LLMContext(messages=list(ctx.get_messages()))

    # Simulate HeardTextTap only seeing sentence 1 before BotStoppedSpeakingFrame races upstream!
    async def _seed_partial_heard() -> None:
        await asyncio.sleep(0.06)
        tid = proc.active_turn_id
        if tid:
            heard_tap._buffers[tid] = ["Sentence one."]  # noqa: SLF001

    seed_task = asyncio.create_task(_seed_partial_heard())
    await run_test(
        proc,
        frames_to_send=[
            LLMContextFrame(context=ctx1),
            SleepFrame(sleep=0.02),
            # Second turn arrives while first turn is still waiting!
            LLMContextFrame(context=ctx2),
            SleepFrame(sleep=0.08),
            BotStoppedSpeakingFrame(),
            SleepFrame(sleep=0.02),
        ],
    )
    await seed_task

    # Prior turn MUST have triggered UserInterrupted
    interrupted_events = [e for e in sent_events if isinstance(e, UserInterrupted)]
    assert len(interrupted_events) == 1

    # Non-interrupted BotStoppedSpeakingFrame saved BOTH sentences (not truncated HeardTextTap!)
    rec = await store.get("overlap-1")
    assert rec is not None
    asst = [e for e in rec.transcript if e.role == "assistant"]
    assert len(asst) == 1
    assert asst[0].text == "Sentence one. Sentence two."
    assert asst[0].interrupted is False


# ── 5. Guardrails, Backchannel & Turn-Stopping ───────────────────────────────


def test_guardrails_negation_markdown_urls_fences_profanity_clear_and_loop() -> None:
    phrases = AgentPolicyConfig().user_exit_phrases
    # Negated exit phrases must NOT end the session!
    for negated in (
        "please don't end the session",
        "do not stop the interview",
        "never end this session",
        "I didn't say end the session",
        "I won't end the interview",
        "cannot close the session right now",
    ):
        assert is_user_exit_command(negated, phrases) is False, f"False exit on {negated!r}"

    # Direct commands still match
    assert is_user_exit_command("please end the session", phrases) is True
    assert is_user_exit_command("stop the interview now", phrases) is True

    # snake_case identifiers & math preserved; bold/italic stripped; trailing URL punct preserved
    cleaned = sanitize_spoken_text(
        "Check **user_id** and `session_token`, compute 2 * 3, see https://redis.io."
    )
    assert "user_id" in cleaned
    assert "session_token" in cleaned
    assert "2 * 3" in cleaned
    assert "https://" not in cleaned
    assert cleaned.endswith(".")
    assert "**" not in cleaned

    # NFKC fullwidth evasion & common inflections caught without false positives
    assert contains_profanity("This is ｆｕｃｋｅｄ up") is True
    assert contains_profanity("That was shitty") is True
    assert contains_profanity("total assholes") is True
    assert contains_profanity("classic assessment") is False

    # Multi-chunk code fences stripped statefully across chunks
    guard = SessionPolicyGuard(AgentPolicyConfig(strip_markdown=True))
    c1 = guard.filter_agent_chunk("t1", "Before code:\n```python\nsecret_a = 1")
    c2 = guard.filter_agent_chunk("t1", "secret_b = 2")
    c3 = guard.filter_agent_chunk("t1", "secret_c = 3\n``` After code.")
    assert c1.text == "Before code:"
    assert c2.text == ""
    assert c3.text == "After code."
    guard.finalize_agent_turn("t1")

    # clear_turn prevents per-turn dict leaks on interrupt/timeout/error
    guard.filter_agent_chunk("leaked", "partial ```python")
    assert "leaked" in guard._turn_char_counts  # noqa: SLF001
    guard.clear_turn("leaked")
    assert "leaked" not in guard._turn_char_counts  # noqa: SLF001
    assert "leaked" not in guard._turn_reply_parts  # noqa: SLF001
    assert "leaked" not in guard._turn_in_code_fence  # noqa: SLF001

    # Static fallback replies (e.g. FAQ UNKNOWN_ANSWER) do NOT trip loop breaker
    loop_guard = SessionPolicyGuard(AgentPolicyConfig(max_consecutive_duplicate_replies=2))
    for i in range(4):
        loop_guard.filter_agent_chunk(f"u{i}", UNKNOWN_ANSWER)
        assert loop_guard.finalize_agent_turn(f"u{i}") is False


@pytest.mark.asyncio
async def test_proactive_max_session_duration_ends_cascade_and_s2s_without_user_input() -> None:
    reg = AgentRegistry()
    reg.register(EchoAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()

    # Cascade proactive duration timer
    await store.create(SessionRecord(session_id="dur-c", agent_id="echo"))
    sess_c = await bridge.open_session(agent_id="echo", session_id="dur-c")
    cascade_ends: list[str] = []

    async def _on_c_end(r: str) -> None:
        cascade_ends.append(r)

    proc = AgentBridgeProcessor(
        session=sess_c,
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(),
        policy=AgentPolicyConfig(max_session_duration_s=0.05),
        emit_captions=False,
        on_session_end=_on_c_end,
    )
    await run_test(proc, frames_to_send=[SleepFrame(sleep=0.12)])
    assert cascade_ends == ["max_session_duration_reached"]

    # S2S proactive duration timer
    await store.create(SessionRecord(session_id="dur-s", agent_id="echo", voice_mode="s2s"))
    sess_s = await bridge.open_session(agent_id="echo", session_id="dur-s")
    s2s_ends: list[str] = []

    async def _on_s_end(r: str) -> None:
        s2s_ends.append(r)

    relay = AgentTurnRelay(
        session=sess_s,
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(),
        policy=AgentPolicyConfig(max_session_duration_s=0.05),
    )
    s2s_proc = S2SSessionProcessor(relay=relay, store=store, on_session_end=_on_s_end)
    await run_test(s2s_proc, frames_to_send=[SleepFrame(sleep=0.12)])
    assert s2s_ends == ["max_session_duration_reached"]


@pytest.mark.asyncio
async def test_backchannel_override_words_and_interruption_reset() -> None:
    lexicon = frozenset({"mm-hmm", "yeah", "okay", "yes", "ok"})
    for cmd in ("Stop!", "Wait!", "Hold", "Pause", "No!", "Cancel", "Quiet"):
        assert is_backchannel_text(cmd, lexicon, min_interruption_words=2) is False

    bf = BackchannelFilterProcessor(
        enabled=True,
        backchannel_words=list(lexicon),
        min_interruption_words=2,
    )
    down, _ = await run_test(
        bf,
        frames_to_send=[
            BotStartedSpeakingFrame(),
            SleepFrame(sleep=0.01),
            TranscriptionFrame(text="Stop!", user_id="u", timestamp=""),
            InterruptionFrame(),
            # After InterruptionFrame, bot_speaking must be False so "yes" passes!
            TranscriptionFrame(text="yes", user_id="u", timestamp=""),
        ],
    )
    texts = [f.text for f in down if isinstance(f, TranscriptionFrame)]
    assert texts == ["Stop!", "yes"]
    assert bf.bot_speaking is False

    # Override start strategy triggers immediately while bot speaks
    strat = InterruptionOverrideUserTurnStartStrategy()
    started: list[Any] = []

    @strat.event_handler("on_user_turn_started")
    async def _on_start(_s: Any, params: Any) -> None:
        started.append(params)

    await strat.process_frame(BotStartedSpeakingFrame())
    await strat.process_frame(InterimTranscriptionFrame(text="wait", user_id="u", timestamp=""))
    assert len(started) == 1


@pytest.mark.asyncio
async def test_turn_stop_exemptions_lagging_interim_grace_create_task_and_no_pii_logs() -> None:
    # Wh-questions, punctuated imperatives, short complete replies & predicates pass with 0ms hold
    for phrase in (
        "How are you?",
        "Who are you?",
        "What is it?",
        "Help me!",
        "Not really.",
        "Probably not.",
        "I can.",
        "That sounds reasonable",
    ):
        assert is_incomplete_utterance(phrase) is False, f"False hold on {phrase!r}"

    # Lagging interim ("I would use Redis") must wait for final ("I would use Redis and")
    strat = IncompleteUtteranceStopStrategy(hold_secs=0.12, interim_grace_secs=0.08)
    stopped: list[Any] = []
    debug_logs: list[str] = []
    sink_id = logger.add(lambda msg: debug_logs.append(str(msg)), level="DEBUG")

    @strat.event_handler("on_user_turn_stopped")
    async def _on_stopped(_s: Any, params: Any) -> None:
        stopped.append(params)

    try:
        await strat.handle_user_turn_started()
        await strat.process_frame(VADUserStartedSpeakingFrame())
        await strat.process_frame(
            InterimTranscriptionFrame(text="I would use Redis", user_id="u", timestamp="")
        )
        await strat.process_frame(VADUserStoppedSpeakingFrame())
        # Must NOT release immediately on lagging interim!
        assert len(stopped) == 0
        assert strat.decision_scheduled is True

        # Final transcript lands with trailing "and" -> switches into incomplete hold!
        await asyncio.sleep(0.02)
        await strat.process_frame(
            TranscriptionFrame(
                text="I would use Redis SECRET_PII_TOKEN and", user_id="u", timestamp=""
            )
        )
        assert len(stopped) == 0
        assert strat.decision_scheduled is True

        # Hold expires -> releases without logging raw transcript PII
        await asyncio.sleep(0.16)
        assert len(stopped) == 1
        assert all("SECRET_PII_TOKEN" not in line for line in debug_logs)
    finally:
        logger.remove(sink_id)

    # Verify create_task() is used when task_manager is wired
    tm = MagicMock()
    created_tasks: list[asyncio.Task[Any]] = []

    def _fake_create_task(coro: Any, name: str, ctx: Any = None) -> asyncio.Task[Any]:
        t = asyncio.create_task(coro, name=name)
        created_tasks.append(t)
        return t

    async def _fake_cancel_task(task: asyncio.Task[Any]) -> None:
        task.cancel()

    tm.create_task.side_effect = _fake_create_task
    tm.cancel_task.side_effect = _fake_cancel_task
    strat2 = IncompleteUtteranceStopStrategy(hold_secs=0.1)
    await strat2.setup(SimpleNamespace(task_manager=tm))  # type: ignore[arg-type]
    await strat2.handle_user_turn_started()
    await strat2.process_frame(VADUserStartedSpeakingFrame())
    await strat2.process_frame(VADUserStoppedSpeakingFrame())
    await strat2.process_frame(TranscriptionFrame(text="So", user_id="u", timestamp=""))
    assert tm.create_task.called
    await strat2.cleanup()


# ── 6. Non-Blocking Bounded Tracing & Corrupt-Tolerant Report Loader ─────────


@pytest.mark.asyncio
async def test_bounded_lru_completed_turns_s2s_health_rotation_and_load_jsonl(
    tmp_path: Path,
) -> None:
    # 1. BoundedFrameIdCache evicts oldest entry without wiping newer IDs
    cache = BoundedFrameIdCache(maxsize=3)
    assert cache.add_and_check_seen(1) is False
    assert cache.add_and_check_seen(2) is False
    assert cache.add_and_check_seen(3) is False
    assert cache.add_and_check_seen(4) is False
    assert 1 not in cache
    assert 2 in cache and 3 in cache and 4 in cache

    # 2. S2STurnTracer caps completed_turns and records ErrorFrame on ProviderHealthRegistry
    health = ProviderHealthRegistry()
    s2s_tracer = S2STurnTracer(
        session_id="s-trace",
        agent_id="faq",
        output_path=None,
        health=health,
        max_completed_turns=3,
    )
    err_proc = FakeTTSService(name="gemini_live_s2s")
    await err_proc.set_usable(False)
    err_frame = ErrorFrame(error="live timeout", processor=err_proc, exception=TimeoutError("to"))
    await s2s_tracer.on_push_frame(
        FramePushed(
            source=err_proc,
            destination=object(),
            frame=err_frame,
            direction=FrameDirection.UPSTREAM,
            timestamp=1,
        )
    )
    snap = health.snapshot()
    assert snap["providers"]["gemini_live_s2s"]["errors"] == 1
    assert snap["providers"]["gemini_live_s2s"]["timeouts"] == 1

    for i in range(5):
        s2s_tracer.on_tool_start(f"t-{i}", f"hello {i}")
        s2s_tracer.on_tool_end(f"reply {i}")
        s2s_tracer._record_and_flush()  # noqa: SLF001
    assert len(s2s_tracer.completed_turns) == 3
    assert [t.turn_id for t in s2s_tracer.completed_turns] == ["t-2", "t-3", "t-4"]

    # 3. AsyncRotatingJSONLWriter rotates on max_bytes and enforces 0o600 permissions
    log_path = tmp_path / "turns.jsonl"
    writer = AsyncRotatingJSONLWriter(log_path, max_bytes=1024, backup_count=2)
    for i in range(40):
        writer.enqueue(json.dumps({"turn_id": f"t-{i}", "payload": "x" * 80}))
    assert writer.flush(timeout=2.0) is True
    assert log_path.exists()
    assert (tmp_path / "turns.jsonl.1").exists()
    mode = stat.S_IMODE(os.stat(log_path).st_mode)
    assert mode == 0o600

    # 4. load_jsonl skips corrupt/truncated/non-dict lines cleanly
    corrupt_path = tmp_path / "corrupt.jsonl"
    corrupt_path.write_text(
        '{"total_e2e_ms": 100.0}\n{truncated json line\n[1, 2, 3]\n{"total_e2e_ms": 200.0}\n',
        encoding="utf-8",
    )
    rows = load_jsonl(corrupt_path)
    assert len(rows) == 2
    assert [r["total_e2e_ms"] for r in rows] == [100.0, 200.0]


# ── 7. Built-in Agents & MultiAgentInterviewPanelAdapter ─────────────────────


@pytest.mark.asyncio
async def test_interview_panel_adapter_hardening() -> None:
    fake_panel = FastAPI()
    attempts = [0]

    @fake_panel.post("/api/sessions", status_code=201)
    async def create_sess(
        job_role: str = Form(...),
        job_description: str = Form(...),
        difficulty: str = Form(default="medium"),
        voice_mode: bool = Form(default=False),
        max_turns: int = Form(default=6),
    ):
        return {"session_id": "panel-1"}

    @fake_panel.post("/api/sessions/{sid}/turn")
    async def panel_turn(sid: str):
        attempts[0] += 1
        if attempts[0] == 1:
            return JSONResponse({"detail": "transient error"}, status_code=503)

        async def gen():
            # Decimals ("3." + "5") must NOT split mid-token!
            tokens = [
                {"type": "token", "content": "Target p95 is 3."},
                {"type": "token", "content": "5 ms today. "},
                {"type": "token", "content": "Any questions?"},
            ]
            for item in tokens:
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    now = [10.0]
    transport = httpx.ASGITransport(app=fake_panel)
    async with httpx.AsyncClient(transport=transport, base_url="http://panel.local") as client:
        adapter = MultiAgentInterviewPanelAdapter(
            http_client=client,
            session_ttl_s=60.0,
            clock=lambda: now[0],
        )
        # Default timeout is strictly below default gateway turn_timeout_s (15.0s)
        assert adapter._timeout_s < 15.0  # noqa: SLF001

        # Invalid agent_config (max_turns="not-an-int") must NOT crash on_session_started!
        await adapter.on_session_started(
            SessionStarted(
                agent_id="interview",
                session_id="s-cfg",
                seq=1,
                agent_config={"max_turns": "not-an-int", "job_role": "SRE"},
            )
        )
        assert adapter._sessions["s-cfg"].max_turns == 6  # noqa: SLF001

        # First attempt returns 503 -> must NOT mark turn_id processed so retry succeeds!
        ctx = TurnContext(agent_id="interview", session_id="s-cfg", turn_id="t-retry")
        ev = TranscriptFinal(
            agent_id="interview",
            session_id="s-cfg",
            seq=2,
            turn_id="t-retry",
            text="hello",
        )
        with pytest.raises(httpx.HTTPStatusError):
            _ = [c async for c in adapter.on_turn(ctx, ev)]
        assert "t-retry" not in adapter._sessions["s-cfg"].processed_turn_ids  # noqa: SLF001

        # Retry succeeds and preserves decimal "3.5" intact
        chunks = [c async for c in adapter.on_turn(ctx, ev)]
        assert chunks == ["Target p95 is 3.5 ms today.", "Any questions?"]
        assert "t-retry" in adapter._sessions["s-cfg"].processed_turn_ids  # noqa: SLF001

        # on_user_interrupted with mismatched turn_id must NOT clear active pending_turn_id
        adapter._sessions["s-cfg"].pending_turn_id = "t-active"  # noqa: SLF001
        await adapter.on_user_interrupted(
            UserInterrupted(
                agent_id="interview",
                session_id="s-cfg",
                seq=3,
                turn_id="t-other",
                heard_text="",
            )
        )
        assert adapter._sessions["s-cfg"].pending_turn_id == "t-active"  # noqa: SLF001

        # Session TTL eviction
        now[0] = 100.0
        assert adapter.evict_expired_sessions() == 1
        assert "s-cfg" not in adapter._sessions  # noqa: SLF001

    # Shared internal client is reused across calls and closed cleanly via aclose()
    standalone = MultiAgentInterviewPanelAdapter(panel_base_url="http://127.0.0.1:9999")
    c_a = standalone._get_client()  # noqa: SLF001
    c_b = standalone._get_client()  # noqa: SLF001
    assert c_a is c_b
    await standalone.aclose()
    assert c_a.is_closed is True


@pytest.mark.asyncio
async def test_interview_and_faq_agents_scoring_advance_cap_ttl_and_interrupt() -> None:
    # Word-boundary scoring: "wer" must NOT match "answer", "were", or "however"
    assert _score_answer("my answer were however simple", "wer") == 2
    assert _score_answer("we measured WER on benchmark", "wer,benchmark") == 4

    now = [100.0]
    agent = InterviewPanelAgent(chunk_delay_s=0.03, session_ttl_s=60.0, clock=lambda: now[0])
    await agent.on_session_started(SessionStarted(agent_id="interview", session_id="int-h", seq=1))

    # Cancel BEFORE question chunk (chunk index 1) is yielded -> question_index stays 0!
    ctx = TurnContext(agent_id="interview", session_id="int-h", turn_id="t-1")
    ev = TranscriptFinal(
        agent_id="interview", session_id="int-h", seq=2, turn_id="t-1", text="ready"
    )
    yielded: list[str] = []
    async for chunk in agent.on_turn(ctx, ev):
        yielded.append(chunk)
        ctx.cancelled.set()
    assert len(yielded) == 1
    state = agent.get_state("int-h")
    assert state is not None
    assert state.question_index == 0

    # Mismatched interrupt turn_id does NOT clobber pending_turn_id
    state.pending_turn_id = "t-active"
    await agent.on_user_interrupted(
        UserInterrupted(
            agent_id="interview", session_id="int-h", seq=3, turn_id="t-stale", heard_text=""
        )
    )
    assert state.pending_turn_id == "t-active"

    # Checkpoint history capped at 40
    state.history = [{"role": "user", "text": f"m{i}"} for i in range(80)]
    assert len(state.to_checkpoint()["history"]) == 40

    # TTL eviction cleans up abandoned sessions
    now[0] = 200.0
    assert agent.evict_expired_sessions() == 1
    assert agent.get_state("int-h") is None

    # FAQAgent TTL eviction + pending_turn_id check on on_user_interrupted
    faq_now = [50.0]
    faq = FAQAgent(session_ttl_s=30.0, clock=lambda: faq_now[0])
    harness = LocalTextHarness(faq, session_id="faq-h")
    await harness.start()
    faq._pending["faq-h"] = ("t-live", "some text")  # noqa: SLF001
    await faq.on_user_interrupted(
        UserInterrupted(agent_id="faq", session_id="faq-h", seq=2, turn_id="t-old", heard_text="")
    )
    assert "faq-h" in faq._pending  # noqa: SLF001
    faq_now[0] = 90.0
    assert faq.evict_expired_sessions() == 1
    assert "faq-h" not in faq._history  # noqa: SLF001
    await harness.close()


@pytest.mark.asyncio
async def test_nvidia_tts_setup_config_timeout_does_not_block_and_fails_over():
    """Timeout in GetRivaSynthesisConfig setup must not block; run_tts pushes permanent error."""
    from types import SimpleNamespace

    from voice_gateway.providers.nvidia import ResilientNvidiaTTSService

    svc = ResilientNvidiaTTSService(api_key="nv-test", setup_timeout_s=0.1)

    def _hanging_config(*_args, **_kwargs):
        raise TimeoutError("Deadline Exceeded")

    svc._service = SimpleNamespace(  # noqa: SLF001
        auth=SimpleNamespace(get_auth_metadata=lambda: []),
        stub=SimpleNamespace(GetRivaSynthesisConfig=_hanging_config),
    )
    cfg = await svc._create_synthesis_config()  # noqa: SLF001
    assert cfg is None
    assert svc._startup_config_error is not None  # noqa: SLF001

    pushed: list[tuple] = []

    async def _fake_push_error(
        error_msg="", exception=None, category=None, force_treat_as_permanent=False
    ):
        pushed.append((error_msg, exception, category, force_treat_as_permanent))

    svc.push_error = _fake_push_error  # type: ignore[method-assign]
    frames = [f async for f in svc.run_tts("Hello", "ctx-1")]
    assert frames == []
    assert len(pushed) == 1
    assert pushed[0][3] is True
