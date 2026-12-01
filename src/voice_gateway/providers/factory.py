"""Config-driven factory for STT and TTS pipelines (single or failover chain)."""

from __future__ import annotations

from collections.abc import Callable

from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService

from voice_gateway.config import (
    Secrets,
    STTConfig,
    STTProviderSpec,
    TTSConfig,
    TTSProviderSpec,
)
from voice_gateway.providers.failover import ProviderHealthRegistry, build_failover_switcher
from voice_gateway.providers.fake import FakeSTTService, FakeTTSService
from voice_gateway.providers.gemini import build_gemini_stt, build_gemini_tts
from voice_gateway.providers.nvidia import build_nvidia_stt, build_nvidia_tts


def build_single_stt(
    spec: STTProviderSpec,
    secrets: Secrets,
    *,
    clock: Callable[[], float] | None = None,
) -> STTService:
    if spec.provider == "gemini":
        return build_gemini_stt(spec, secrets, clock=clock)
    if spec.provider == "nvidia":
        return build_nvidia_stt(spec, secrets)
    if spec.provider == "fake":
        return FakeSTTService()
    raise ValueError(f"Unsupported STT provider: {spec.provider}")


def build_single_tts(spec: TTSProviderSpec, secrets: Secrets) -> TTSService:
    if spec.provider == "gemini":
        return build_gemini_tts(spec, secrets)
    if spec.provider == "nvidia":
        return build_nvidia_tts(spec, secrets)
    if spec.provider == "fake":
        return FakeTTSService(sample_rate=spec.sample_rate)
    raise ValueError(f"Unsupported TTS provider: {spec.provider}")


def build_stt_processor(
    cfg: STTConfig,
    secrets: Secrets,
    *,
    health: ProviderHealthRegistry | None = None,
    clock: Callable[[], float] | None = None,
) -> FrameProcessor:
    specs: list[STTProviderSpec] = [cfg, *cfg.fallbacks]
    services: list[FrameProcessor] = [
        build_single_stt(spec, secrets, clock=clock) for spec in specs
    ]
    return build_failover_switcher(services, kind="stt", health=health)


def build_tts_processor(
    cfg: TTSConfig,
    secrets: Secrets,
    *,
    health: ProviderHealthRegistry | None = None,
) -> FrameProcessor:
    specs: list[TTSProviderSpec] = [cfg, *cfg.fallbacks]
    services: list[FrameProcessor] = [build_single_tts(spec, secrets) for spec in specs]
    return build_failover_switcher(services, kind="tts", health=health)
