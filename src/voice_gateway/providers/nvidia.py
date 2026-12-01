"""NVIDIA Riva STT and TTS builders (Pipecat 1.17.0 `pipecat.services.nvidia`).

Used as primary or Gate 5 fallback provider alongside Gemini.
"""

from __future__ import annotations

from pipecat.services.nvidia.stt import NvidiaSTTService
from pipecat.services.nvidia.tts import NvidiaTTSService
from pipecat.transcriptions.language import Language

from voice_gateway.config import Secrets, STTProviderSpec, TTSProviderSpec


def _parse_language(code: str | None) -> Language:
    if not code:
        return Language.EN_US
    try:
        return Language(code)
    except ValueError:
        return Language.EN_US


def build_nvidia_stt(spec: STTProviderSpec, secrets: Secrets) -> NvidiaSTTService:
    api_key = secrets.nvidia_api_key.get_secret_value() if secrets.nvidia_api_key else None
    if spec.nvidia_use_ssl and not api_key:
        raise ValueError(
            "NVIDIA_API_KEY must be set in environment / .env for NVIDIA cloud STT "
            "(or set nvidia_use_ssl=false for a local Riva server)"
        )

    lang = _parse_language(spec.languages[0] if spec.languages else "en-US")
    settings_kwargs: dict = {
        "language": lang,
        "interim_results": True,
        "automatic_punctuation": True,
    }
    if spec.vocabulary:
        settings_kwargs["boosted_lm_words"] = list(spec.vocabulary)

    return NvidiaSTTService(
        api_key=api_key,
        server=spec.nvidia_server,
        use_ssl=spec.nvidia_use_ssl,
        model_function_map={
            "function_id": spec.nvidia_function_id,
            "model_name": spec.model,
        },
        sample_rate=16000,
        settings=NvidiaSTTService.Settings(**settings_kwargs),
    )


def build_nvidia_tts(spec: TTSProviderSpec, secrets: Secrets) -> NvidiaTTSService:
    api_key = secrets.nvidia_api_key.get_secret_value() if secrets.nvidia_api_key else None
    if spec.nvidia_use_ssl and not api_key:
        raise ValueError(
            "NVIDIA_API_KEY must be set in environment / .env for NVIDIA cloud TTS "
            "(or set nvidia_use_ssl=false for a local Riva server)"
        )

    lang = _parse_language(spec.language)
    return NvidiaTTSService(
        api_key=api_key,
        server=spec.nvidia_server,
        use_ssl=spec.nvidia_use_ssl,
        sample_rate=spec.sample_rate,
        model_function_map={
            "function_id": spec.nvidia_function_id,
            "model_name": spec.model,
        },
        settings=NvidiaTTSService.Settings(
            voice=spec.voice,
            language=lang,
        ),
    )
