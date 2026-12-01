"""Gemini STT (`gemini-3.5-transcribe-live`) and TTS (`gemini-3.8-flash-lite-tts`) builders.

Includes `RotatingGeminiSTTService`, which proactively rotates the Gemini Live
session before its 10-minute session duration cap — strictly during silence
(never mid-utterance) so no spoken words are lost.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Callable

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.services.google.tts import GeminiTTSService
from pipecat.transcriptions.language import Language

from voice_gateway.config import Secrets, STTProviderSpec, TTSProviderSpec


def _resolve_language_hints(codes: list[str]) -> list[Language | str]:
    """Convert BCP-47 strings to Pipecat Language enums where available, else keep string."""
    resolved: list[Language | str] = []
    for code in codes:
        try:
            resolved.append(Language(code))
        except ValueError:
            resolved.append(code)
    return resolved


class RotatingGeminiSTTService(GeminiSTTService):
    """Gemini Live STT that rotates the Live WebSocket before the 10-minute cap.

    Rotation is deferred whenever the user is speaking or when a final
    transcript for the just-ended utterance is still in flight. Once silence
    resumes and the utterance has finalized, the Live session reconnects
    cleanly so long conversations (e.g. 45-minute mock interviews) never hit
    Gemini's 10-minute Live transcription limit.
    """

    def __init__(
        self,
        *,
        api_key: str,
        rotate_after_s: float = 540.0,
        clock: Callable[[], float] | None = None,
        sample_rate: int | None = None,
        settings: GeminiSTTService.Settings | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            api_key=api_key,
            sample_rate=sample_rate,
            settings=settings,
            **kwargs,
        )
        self._rotate_after_s = rotate_after_s
        self._clock: Callable[[], float] = clock or time.monotonic
        self._session_opened_at: float | None = None
        self._user_speaking: bool = False
        self._awaiting_final: bool = False
        self._rotation_count: int = 0

    @property
    def rotation_count(self) -> int:
        return self._rotation_count

    @property
    def user_speaking(self) -> bool:
        return self._user_speaking

    def is_rotation_due(self) -> bool:
        if self._rotate_after_s <= 0 or self._session_opened_at is None:
            return False
        return (self._clock() - self._session_opened_at) >= self._rotate_after_s

    async def _open_session(self):
        session = await super()._open_session()
        self._session_opened_at = self._clock()
        return session

    async def _maybe_rotate_in_silence(self) -> bool:
        """Trigger a clean reconnect iff age >= threshold and user is silent."""
        if self._user_speaking or self._awaiting_final or not self.is_rotation_due():
            return False
        age = self._clock() - (self._session_opened_at or self._clock())
        logger.info(
            f"{self}: rotating Gemini Live STT session during silence "
            f"(age={age:.1f}s >= {self._rotate_after_s:.1f}s)"
        )
        self._rotation_count += 1
        # Reset timestamp before reconnect so rapid audio frames don't double-trigger
        self._session_opened_at = self._clock()
        await self._request_reconnect()
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._user_speaking = True
            self._awaiting_final = False
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_speaking = False
            self._awaiting_final = True

        await super().process_frame(frame, direction)

    async def _handle_input_transcription(self, transcription, message):
        await super()._handle_input_transcription(transcription, message)
        self._awaiting_final = False
        await self._maybe_rotate_in_silence()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        await self._maybe_rotate_in_silence()
        async for frame in super().run_stt(audio):
            yield frame


def build_gemini_stt(
    spec: STTProviderSpec,
    secrets: Secrets,
    *,
    clock: Callable[[], float] | None = None,
) -> RotatingGeminiSTTService:
    if secrets.google_api_key is None or not secrets.google_api_key.get_secret_value():
        raise ValueError("GOOGLE_API_KEY must be set in environment / .env for Gemini STT")

    languages = _resolve_language_hints(spec.languages)
    settings_kwargs: dict = {
        "model": spec.model,
        "languages": languages,
        "language_auto": None if languages else True,
    }
    if spec.vocabulary:
        settings_kwargs["adaptation_phrases"] = list(spec.vocabulary)

    return RotatingGeminiSTTService(
        api_key=secrets.google_api_key.get_secret_value(),
        rotate_after_s=spec.rotate_after_s,
        clock=clock,
        sample_rate=16000,
        settings=GeminiSTTService.Settings(**settings_kwargs),
    )


def build_gemini_tts(spec: TTSProviderSpec, secrets: Secrets) -> GeminiTTSService:
    if secrets.google_api_key is None or not secrets.google_api_key.get_secret_value():
        raise ValueError("GOOGLE_API_KEY must be set in environment / .env for Gemini TTS")

    return GeminiTTSService(
        api_key=secrets.google_api_key.get_secret_value(),
        use_genai=True,
        sample_rate=spec.sample_rate,
        settings=GeminiTTSService.Settings(
            model=spec.model,
            voice=spec.voice,
            language=spec.language,
            prompt=spec.style,
        ),
    )
