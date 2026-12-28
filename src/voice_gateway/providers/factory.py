"""Config-driven factory for STT and TTS pipelines (single or failover chain)."""

from __future__ import annotations

from collections.abc import Callable

from loguru import logger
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
from voice_gateway.providers.deepgram import build_deepgram_stt, build_deepgram_tts
from voice_gateway.providers.failover import ProviderHealthRegistry, build_failover_switcher
from voice_gateway.providers.fake import FakeSTTService, FakeTTSService
from voice_gateway.providers.gemini import build_gemini_stt, build_gemini_tts
from voice_gateway.providers.nvidia import build_nvidia_stt, build_nvidia_tts


def _inherit_stt_spec(primary: STTConfig, fallback: STTProviderSpec) -> STTProviderSpec:
    """Inherit unspecified languages/vocabulary from primary STT into a fallback spec."""
    updates: dict = {}
    if not fallback.languages and primary.languages:
        updates["languages"] = list(primary.languages)
    if not fallback.vocabulary and primary.vocabulary:
        updates["vocabulary"] = list(primary.vocabulary)
    return fallback.model_copy(update=updates) if updates else fallback


def _inherit_tts_spec(primary: TTSConfig, fallback: TTSProviderSpec) -> TTSProviderSpec:
    """Inherit primary sample_rate if fallback did not override it."""
    updates: dict = {}
    if (
        "sample_rate" not in fallback.model_fields_set
        and primary.sample_rate != fallback.sample_rate
    ):
        updates["sample_rate"] = primary.sample_rate
    if "language" not in fallback.model_fields_set and primary.language != fallback.language:
        updates["language"] = primary.language
    return fallback.model_copy(update=updates) if updates else fallback


def build_single_stt(
    spec: STTProviderSpec,
    secrets: Secrets,
    *,
    clock: Callable[[], float] | None = None,
) -> STTService:
    if spec.provider == "deepgram":
        return build_deepgram_stt(spec, secrets)
    if spec.provider == "gemini":
        return build_gemini_stt(spec, secrets, clock=clock)
    if spec.provider == "nvidia":
        return build_nvidia_stt(spec, secrets)
    if spec.provider == "fake":
        return FakeSTTService()
    raise ValueError(f"Unsupported STT provider: {spec.provider}")


def build_single_tts(spec: TTSProviderSpec, secrets: Secrets) -> TTSService:
    if spec.provider == "deepgram":
        return build_deepgram_tts(spec, secrets)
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
    specs: list[STTProviderSpec] = [cfg, *(_inherit_stt_spec(cfg, fb) for fb in cfg.fallbacks)]
    services: list[FrameProcessor] = []
    first_error: ValueError | None = None

    for idx, spec in enumerate(specs):
        role = "primary" if idx == 0 else f"fallback[{idx - 1}]"
        try:
            services.append(build_single_stt(spec, secrets, clock=clock))
        except ValueError as exc:
            if first_error is None:
                first_error = exc
            if len(specs) > 1:
                logger.warning(
                    f"Skipping unconfigured STT {role} provider '{spec.provider}': {exc}"
                )

    if not services:
        if first_error is not None:
            raise first_error
        raise ValueError("No STT providers configured")

    return build_failover_switcher(services, kind="stt", health=health)


def build_tts_processor(
    cfg: TTSConfig,
    secrets: Secrets,
    *,
    health: ProviderHealthRegistry | None = None,
) -> FrameProcessor:
    specs: list[TTSProviderSpec] = [cfg, *(_inherit_tts_spec(cfg, fb) for fb in cfg.fallbacks)]
    services: list[FrameProcessor] = []
    first_error: ValueError | None = None

    for idx, spec in enumerate(specs):
        role = "primary" if idx == 0 else f"fallback[{idx - 1}]"
        try:
            services.append(build_single_tts(spec, secrets))
        except ValueError as exc:
            if first_error is None:
                first_error = exc
            if len(specs) > 1:
                logger.warning(
                    f"Skipping unconfigured TTS {role} provider '{spec.provider}': {exc}"
                )

    if not services:
        if first_error is not None:
            raise first_error
        raise ValueError("No TTS providers configured")

    return build_failover_switcher(services, kind="tts", health=health)
