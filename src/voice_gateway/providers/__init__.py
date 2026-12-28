"""STT and TTS provider builders (Deepgram, Gemini, NVIDIA Riva, Fake) and failover."""

from voice_gateway.providers.deepgram import (
    ResilientDeepgramSTTService,
    ResilientDeepgramTTSService,
    build_deepgram_stt,
    build_deepgram_tts,
)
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
    "ResilientDeepgramSTTService",
    "ResilientDeepgramTTSService",
    "ResilientGeminiTTSService",
    "ResilientNvidiaSTTService",
    "ResilientNvidiaTTSService",
    "RotatingGeminiSTTService",
    "build_deepgram_stt",
    "build_deepgram_tts",
    "build_failover_switcher",
    "build_single_stt",
    "build_single_tts",
    "build_stt_processor",
    "build_tts_processor",
    "canonical_provider_name",
    "classify_provider_error",
]
