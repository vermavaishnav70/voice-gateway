"""STT and TTS provider builders (Gemini, NVIDIA Riva, Fake) and failover."""

from voice_gateway.providers.factory import (
    build_single_stt,
    build_single_tts,
    build_stt_processor,
    build_tts_processor,
)
from voice_gateway.providers.failover import (
    ProviderHealthRegistry,
    build_failover_switcher,
    canonical_provider_name,
    classify_provider_error,
)
from voice_gateway.providers.fake import FakeSTTService, FakeTTSService
from voice_gateway.providers.gemini import ResilientGeminiTTSService, RotatingGeminiSTTService
from voice_gateway.providers.nvidia import ResilientNvidiaSTTService, ResilientNvidiaTTSService

__all__ = [
    "FakeSTTService",
    "FakeTTSService",
    "ProviderHealthRegistry",
    "ResilientGeminiTTSService",
    "ResilientNvidiaSTTService",
    "ResilientNvidiaTTSService",
    "RotatingGeminiSTTService",
    "build_failover_switcher",
    "build_single_stt",
    "build_single_tts",
    "build_stt_processor",
    "build_tts_processor",
    "canonical_provider_name",
    "classify_provider_error",
]
