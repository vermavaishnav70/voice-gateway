"""Config loading, Deepgram/Gemini/NVIDIA provider construction, and 10-min STT rotation tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.google.tts import GeminiTTSService
from pipecat.services.nvidia.stt import NvidiaSTTService
from pipecat.services.nvidia.tts import NvidiaTTSService
from pydantic import SecretStr

from voice_gateway.config import (
    Secrets,
    STTConfig,
    STTProviderSpec,
    TTSConfig,
    TTSProviderSpec,
    load_config,
)
from voice_gateway.providers.deepgram import (
    ResilientDeepgramSTTService,
    ResilientDeepgramTTSService,
)
from voice_gateway.providers.factory import build_stt_processor, build_tts_processor
from voice_gateway.providers.gemini import RotatingGeminiSTTService


def test_default_toml_config_uses_expected_models() -> None:
    cfg, _secrets = load_config(Path("config/gateway.toml"))
    assert cfg.stt.provider == "deepgram"
    assert cfg.stt.model == "nova-3"
    assert [f.provider for f in cfg.stt.fallbacks] == ["gemini", "nvidia"]
    assert cfg.tts.provider == "deepgram"
    assert cfg.tts.model == "aura-2-thalia-en"
    assert cfg.tts.voice == "aura-2-thalia-en"
    assert [f.provider for f in cfg.tts.fallbacks] == ["gemini", "nvidia"]
    assert cfg.tracing.log_transcripts is True


def test_build_deepgram_gemini_and_nvidia_providers_from_config() -> None:
    secrets = Secrets(
        DEEPGRAM_API_KEY=SecretStr("test-deepgram-key"),
        GOOGLE_API_KEY=SecretStr("test-google-key"),
        NVIDIA_API_KEY=SecretStr("test-nvidia-key"),
    )

    dg_stt = build_stt_processor(
        STTConfig(
            provider="deepgram",
            model="nova-3",
            languages=["en-IN", "en-US"],
            vocabulary=["Pipecat", "WebRTC"],
        ),
        secrets,
    )
    assert isinstance(dg_stt, DeepgramSTTService)
    assert isinstance(dg_stt, ResilientDeepgramSTTService)

    dg_tts = build_tts_processor(
        TTSConfig(provider="deepgram", model="aura-2-thalia-en", voice="aura-2-thalia-en"),
        secrets,
    )
    assert isinstance(dg_tts, DeepgramTTSService)
    assert isinstance(dg_tts, ResilientDeepgramTTSService)

    stt = build_stt_processor(
        STTConfig(provider="gemini", model="gemini-3.5-transcribe-live"), secrets
    )
    assert isinstance(stt, RotatingGeminiSTTService)

    tts = build_tts_processor(
        TTSConfig(provider="gemini", model="gemini-3.8-flash-lite-tts", voice="Kore"),
        secrets,
    )
    assert isinstance(tts, GeminiTTSService)

    nv_stt = build_stt_processor(
        STTConfig(provider="nvidia", model="nemotron-asr-streaming"),
        secrets,
    )
    assert isinstance(nv_stt, NvidiaSTTService)

    nv_tts = build_tts_processor(
        TTSConfig(
            provider="nvidia",
            model="magpie-tts-multilingual",
            voice="Magpie-Multilingual.EN-US.Aria",
        ),
        secrets,
    )
    assert isinstance(nv_tts, NvidiaTTSService)


def test_fallbacks_wrap_in_service_switcher() -> None:
    secrets = Secrets(
        GOOGLE_API_KEY=SecretStr("test-google-key"),
        NVIDIA_API_KEY=SecretStr("test-nvidia-key"),
    )
    stt_cfg = STTConfig(
        provider="gemini",
        model="gemini-3.5-transcribe-live",
        fallbacks=[STTProviderSpec(provider="nvidia", model="nemotron-asr-streaming")],
    )
    tts_cfg = TTSConfig(
        provider="gemini",
        model="gemini-3.8-flash-lite-tts",
        fallbacks=[
            TTSProviderSpec(provider="gemini", model="gemini-3.8-flash-tts"),
            TTSProviderSpec(provider="nvidia", model="magpie-tts-multilingual"),
        ],
    )
    assert isinstance(build_stt_processor(stt_cfg, secrets), ServiceSwitcher)
    assert isinstance(build_tts_processor(tts_cfg, secrets), ServiceSwitcher)


def test_missing_keys_raise_clear_error() -> None:
    empty_secrets = Secrets(DEEPGRAM_API_KEY=None, GOOGLE_API_KEY=None, NVIDIA_API_KEY=None)
    with pytest.raises(ValueError, match="DEEPGRAM_API_KEY"):
        build_stt_processor(STTConfig(provider="deepgram", model="nova-3"), empty_secrets)
    with pytest.raises(ValueError, match="DEEPGRAM_API_KEY"):
        build_tts_processor(TTSConfig(provider="deepgram", model="aura-2-thalia-en"), empty_secrets)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        build_stt_processor(STTConfig(provider="gemini"), empty_secrets)
    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        build_tts_processor(TTSConfig(provider="nvidia"), empty_secrets)


def test_deepgram_missing_key_falls_back_to_gemini_when_configured() -> None:
    secrets = Secrets(
        DEEPGRAM_API_KEY=None,
        GOOGLE_API_KEY=SecretStr("test-google-key"),
        NVIDIA_API_KEY=None,
    )
    stt = build_stt_processor(
        STTConfig(
            provider="deepgram",
            model="nova-3",
            fallbacks=[STTProviderSpec(provider="gemini", model="gemini-3.5-transcribe-live")],
        ),
        secrets,
    )
    assert isinstance(stt, RotatingGeminiSTTService)

    tts = build_tts_processor(
        TTSConfig(
            provider="deepgram",
            model="aura-2-thalia-en",
            fallbacks=[TTSProviderSpec(provider="gemini", model="gemini-3.8-flash-lite-tts")],
        ),
        secrets,
    )
    assert isinstance(tts, GeminiTTSService)


@pytest.mark.asyncio
async def test_resilient_deepgram_tts_promotes_errors_to_permanent() -> None:
    svc = ResilientDeepgramTTSService(
        api_key="dg-test",
        settings=DeepgramTTSService.Settings(voice="aura-2-thalia-en"),
        request_timeout_s=0.1,
    )

    async def _failing_super_run_tts(self_inner, text, context_id):
        yield ErrorFrame(error="HTTP 429 Too Many Requests")

    pushed: list[tuple] = []

    async def _capture_push_error(
        error_msg="", exception=None, fatal=False, category=None, force_treat_as_permanent=False
    ):
        pushed.append((error_msg, exception, category, force_treat_as_permanent))

    svc.push_error = _capture_push_error  # type: ignore[method-assign]
    orig = DeepgramTTSService.run_tts
    DeepgramTTSService.run_tts = _failing_super_run_tts  # type: ignore[method-assign]
    try:
        frames = [f async for f in svc.run_tts("Hello", "ctx-1")]
    finally:
        DeepgramTTSService.run_tts = orig  # type: ignore[method-assign]

    assert frames == []
    assert len(pushed) == 1
    assert pushed[0][3] is True


@pytest.mark.asyncio
async def test_rotating_gemini_stt_rotates_only_in_silence() -> None:
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    svc = RotatingGeminiSTTService(
        api_key="test-key",
        rotate_after_s=540.0,
        clock=fake_clock,
    )
    # Simulate an opened session at t=100
    svc._session_opened_at = fake_clock()
    svc._request_reconnect = AsyncMock()
    svc._send_finalization_signal = AsyncMock()
    svc.push_frame = AsyncMock()

    # Advance past 540s WHILE user is speaking -> must NOT rotate mid-utterance
    await svc.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    now[0] = 700.0
    assert svc.is_rotation_due() is True
    rotated = await svc._maybe_rotate_in_silence()
    assert rotated is False
    assert svc.rotation_count == 0
    svc._request_reconnect.assert_not_awaited()

    # User stops speaking -> still awaiting final transcript, must NOT rotate yet
    await svc.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    rotated = await svc._maybe_rotate_in_silence()
    assert rotated is False
    assert svc.rotation_count == 0

    # Final transcript arrives during silence -> NOW rotates cleanly once!
    svc._awaiting_final = False
    rotated = await svc._maybe_rotate_in_silence()
    assert rotated is True
    assert svc.rotation_count == 1
    svc._request_reconnect.assert_awaited_once()

    # Immediately afterwards, age is reset so it won't rotate again until +540s
    assert svc.is_rotation_due() is False
