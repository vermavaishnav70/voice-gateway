"""Deepgram STT (Nova) and TTS (Aura) builders (Pipecat 1.17.0 `pipecat.services.deepgram`).

Includes `ResilientDeepgramSTTService` and `ResilientDeepgramTTSService`, which enforce
request timeouts and classify auth/quota/5xx/connectivity errors as permanent so Pipecat's
`ServiceSwitcherStrategyFailover` switches immediately instead of stalling turns.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory

from voice_gateway.config import Secrets, STTProviderSpec, TTSProviderSpec
from voice_gateway.providers.failover import classify_provider_error

DEFAULT_DEEPGRAM_TTS_TIMEOUT_S = 15.0


def _parse_deepgram_language(languages: list[str], model: str) -> Language | str:
    if not languages:
        return Language.EN
    base_langs = {lang.split("-")[0].lower() for lang in languages if lang.strip()}
    if len(base_langs) > 1 and "nova-3" in model.lower():
        return "multi"
    code = languages[0]
    try:
        return Language(code)
    except ValueError:
        logger.warning(
            f"Unrecognized Deepgram language code {code!r}; falling back to {Language.EN.value}"
        )
        return Language.EN


class ResilientDeepgramSTTService(DeepgramSTTService):
    """DeepgramSTTService that promotes failover-worthy errors to permanent ErrorFrames."""

    async def push_error(
        self,
        error_msg: str = "",
        exception: Exception | None = None,
        fatal: bool = False,
        category: ErrorCategory | None = None,
        force_treat_as_permanent: bool = False,
    ) -> None:
        inferred_cat, should_failover, _is_timeout = classify_provider_error(exception, error_msg)
        await super().push_error(
            error_msg=error_msg,
            exception=exception,
            fatal=fatal,
            category=category or inferred_cat,
            force_treat_as_permanent=force_treat_as_permanent or should_failover,
        )


class ResilientDeepgramTTSService(DeepgramTTSService):
    """DeepgramTTSService with explicit request timeouts and immediate failover errors."""

    def __init__(
        self,
        *,
        request_timeout_s: float = DEFAULT_DEEPGRAM_TTS_TIMEOUT_S,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._request_timeout_s = max(0.1, request_timeout_s)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        gen = super().run_tts(text, context_id)
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(gen.__anext__(), timeout=self._request_timeout_s)
                except StopAsyncIteration:
                    break
                except TimeoutError as exc:
                    await self.push_error(
                        error_msg=f"{self} TTS request timed out after {self._request_timeout_s}s",
                        exception=exc,
                        category=ErrorCategory.CONNECTIVITY,
                        force_treat_as_permanent=True,
                    )
                    return
                if isinstance(frame, ErrorFrame):
                    category, should_failover, _is_timeout = classify_provider_error(
                        frame.exception, frame.error
                    )
                    if should_failover:
                        await self.push_error(
                            error_msg=frame.error,
                            exception=frame.exception,
                            category=category,
                            force_treat_as_permanent=True,
                        )
                        return
                yield frame
        except Exception as exc:
            category, should_failover, _is_timeout = classify_provider_error(exc, str(exc))
            await self.push_error(
                error_msg=f"{self} TTS error: {exc}",
                exception=exc,
                category=category,
                force_treat_as_permanent=should_failover or True,
            )
        finally:
            await gen.aclose()


def _resolve_deepgram_base_url(spec_url: str, env_url: str | None) -> str | None:
    raw = (spec_url or env_url or "").strip().rstrip("/")
    if not raw:
        return None
    if raw.startswith("https://"):
        return "wss://" + raw[len("https://") :]
    if raw.startswith("http://"):
        return "ws://" + raw[len("http://") :]
    if "://" not in raw:
        return f"wss://{raw}"
    return raw


def build_deepgram_stt(spec: STTProviderSpec, secrets: Secrets) -> DeepgramSTTService:
    if not secrets.deepgram_api_key:
        raise ValueError("DEEPGRAM_API_KEY must be set in environment / .env for Deepgram STT")

    model = spec.model or "nova-3"
    language = _parse_deepgram_language(spec.languages, model)

    settings_kwargs: dict = {
        "model": model,
        "language": language,
        "interim_results": True,
        "punctuate": True,
        "smart_format": True,
    }
    if spec.vocabulary:
        terms = spec.vocabulary[:100]
        if "nova-3" in model.lower():
            settings_kwargs["keyterm"] = terms
        else:
            settings_kwargs["keywords"] = terms

    init_kwargs: dict = {
        "api_key": secrets.deepgram_api_key.get_secret_value(),
        "settings": DeepgramSTTService.Settings(**settings_kwargs),
    }
    base_url = _resolve_deepgram_base_url(spec.deepgram_base_url, secrets.deepgram_base_url)
    if base_url:
        init_kwargs["base_url"] = base_url

    return ResilientDeepgramSTTService(**init_kwargs)


def build_deepgram_tts(spec: TTSProviderSpec, secrets: Secrets) -> DeepgramTTSService:
    if not secrets.deepgram_api_key:
        raise ValueError("DEEPGRAM_API_KEY must be set in environment / .env for Deepgram TTS")

    voice = spec.voice or spec.model or "aura-2-thalia-en"
    init_kwargs: dict = {
        "api_key": secrets.deepgram_api_key.get_secret_value(),
        "sample_rate": spec.sample_rate,
        "settings": DeepgramTTSService.Settings(voice=voice),
    }
    base_url = _resolve_deepgram_base_url(spec.deepgram_base_url, secrets.deepgram_base_url)
    if base_url:
        init_kwargs["base_url"] = base_url

    return ResilientDeepgramTTSService(**init_kwargs)
