"""Gemini STT (`gemini-3.5-transcribe-live`) and TTS (`gemini-3.8-flash-lite-tts`) builders.

Includes:
- `RotatingGeminiSTTService`: proactively rotates the Gemini Live session before its
  10-minute cap strictly during silence, scheduled out-of-band (never awaiting reconnect
  inside `_receive_task`), guarded against concurrent rotations, and protected against
  stale `_awaiting_final` caused by VAD false positives.
- `ResilientGeminiTTSService`: enforces explicit request/stream timeouts and classifies
  HTTP/gRPC failures as permanent so failover switches immediately on the first failure.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncGenerator, Callable, Coroutine
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.services.google.tts import GeminiTTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory

from voice_gateway.config import Secrets, STTProviderSpec, TTSProviderSpec
from voice_gateway.providers.failover import classify_provider_error

DEFAULT_GEMINI_TTS_TIMEOUT_S = 15.0
DEFAULT_AWAITING_FINAL_TIMEOUT_S = 2.5
DEFAULT_GEMINI_STT_RECONNECT_TIMEOUT_S = 15.0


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
    resumes and the utterance has finalized (or a short fallback timer clears a
    VAD false positive), rotation runs out-of-band via a dedicated task so
    `_receive_task` never attempts to cancel itself.
    """

    def __init__(
        self,
        *,
        api_key: str,
        rotate_after_s: float = 540.0,
        awaiting_final_timeout_s: float = DEFAULT_AWAITING_FINAL_TIMEOUT_S,
        reconnect_timeout_s: float = DEFAULT_GEMINI_STT_RECONNECT_TIMEOUT_S,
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
        self._awaiting_final_timeout_s = max(0.0, awaiting_final_timeout_s)
        self._reconnect_timeout_s = max(0.1, reconnect_timeout_s)
        self._clock: Callable[[], float] = clock or time.monotonic
        self._session_opened_at: float | None = None
        self._user_speaking: bool = False
        self._awaiting_final: bool = False
        self._rotation_count: int = 0
        self._rotation_lock = asyncio.Lock()
        self._rotation_in_progress: bool = False
        self._rotation_task: asyncio.Task[Any] | None = None
        self._awaiting_final_task: asyncio.Task[Any] | None = None
        self._open_session_seq: int = 0
        self._last_reconnect_failed: bool = False

    @property
    def rotation_count(self) -> int:
        return self._rotation_count

    @property
    def user_speaking(self) -> bool:
        return self._user_speaking

    @property
    def awaiting_final(self) -> bool:
        return self._awaiting_final

    def is_rotation_due(self) -> bool:
        if self._rotate_after_s <= 0 or self._session_opened_at is None:
            return False
        return (self._clock() - self._session_opened_at) >= self._rotate_after_s

    def _spawn_task(self, coro: Coroutine[Any, Any, Any], *, name: str) -> asyncio.Task[Any]:
        if getattr(self, "_task_manager", None) is not None:
            return self.create_task(coro, name=name)
        return asyncio.create_task(coro, name=name)

    async def _cancel_bg_task(self, task: asyncio.Task[Any] | None) -> None:
        if task is None or task.done() or task is asyncio.current_task():
            return
        if getattr(self, "_task_manager", None) is not None:
            with contextlib.suppress(Exception):
                await self.cancel_task(task)
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    def _cancel_awaiting_final_timer_nowait(self) -> None:
        task = self._awaiting_final_task
        self._awaiting_final_task = None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def _start_awaiting_final_timer(self) -> None:
        self._cancel_awaiting_final_timer_nowait()
        if self._awaiting_final_timeout_s <= 0:
            return

        async def _clear_if_stale() -> None:
            try:
                await asyncio.sleep(self._awaiting_final_timeout_s)
                if self._awaiting_final and not self._user_speaking:
                    logger.debug(
                        f"{self}: clearing stale _awaiting_final after "
                        f"{self._awaiting_final_timeout_s:.1f}s without transcript"
                    )
                    self._awaiting_final = False
                    self._schedule_rotation()
            except asyncio.CancelledError:
                return
            finally:
                if self._awaiting_final_task is asyncio.current_task():
                    self._awaiting_final_task = None

        self._awaiting_final_task = self._spawn_task(
            _clear_if_stale(), name="gemini-stt-awaiting-final-timeout"
        )

    async def _open_session(self):
        session = await super()._open_session()
        self._session_opened_at = self._clock()
        self._open_session_seq += 1
        return session

    async def _do_reconnect(self):
        self._last_reconnect_failed = False
        try:
            await asyncio.wait_for(super()._do_reconnect(), timeout=self._reconnect_timeout_s)
        except Exception:
            self._last_reconnect_failed = True
            raise

    async def _perform_rotation(self) -> bool:
        """Execute a serialized reconnect and record rotation ONLY after it succeeds."""
        async with self._rotation_lock:
            if self._user_speaking or self._awaiting_final or not self.is_rotation_due():
                return False
            age = self._clock() - (self._session_opened_at or self._clock())
            logger.info(
                f"{self}: rotating Gemini Live STT session during silence "
                f"(age={age:.1f}s >= {self._rotate_after_s:.1f}s)"
            )
            seq_before = self._open_session_seq
            self._last_reconnect_failed = False
            try:
                await self._request_reconnect()
            except Exception as exc:
                self._last_reconnect_failed = True
                logger.warning(f"{self}: Gemini Live STT rotation failed: {exc}")
                return False

            if self._last_reconnect_failed:
                logger.warning(
                    f"{self}: Gemini Live STT rotation did not complete; keeping rotation due"
                )
                return False

            # Real reconnect updates _session_opened_at inside _open_session(); if
            # _request_reconnect was stubbed in tests, update the clock here after success.
            if self._open_session_seq == seq_before:
                self._session_opened_at = self._clock()
            self._rotation_count += 1
            return True

    def _schedule_rotation(self) -> bool:
        """Schedule an out-of-band rotation task so `_receive_task` never self-cancels."""
        if (
            self._user_speaking
            or self._awaiting_final
            or self._rotation_in_progress
            or self._rotation_lock.locked()
            or not self.is_rotation_due()
        ):
            return False

        self._rotation_in_progress = True

        async def _runner() -> None:
            try:
                await self._perform_rotation()
            except asyncio.CancelledError:
                return
            finally:
                self._rotation_in_progress = False
                if self._rotation_task is asyncio.current_task():
                    self._rotation_task = None

        self._rotation_task = self._spawn_task(_runner(), name="gemini-stt-rotate")
        return True

    async def _maybe_rotate_in_silence(self) -> bool:
        """Trigger a clean reconnect iff age >= threshold and user is silent.

        If invoked from inside `_receive_task`, schedules rotation out-of-band instead
        of awaiting `_request_reconnect()` directly (which would fail self-cancellation
        and spawn a duplicate receive loop).
        """
        if (
            self._user_speaking
            or self._awaiting_final
            or self._rotation_in_progress
            or self._rotation_lock.locked()
            or not self.is_rotation_due()
        ):
            return False

        if self._receive_task is not None and asyncio.current_task() is self._receive_task:
            return self._schedule_rotation()

        self._rotation_in_progress = True
        try:
            return await self._perform_rotation()
        finally:
            self._rotation_in_progress = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._user_speaking = True
            self._awaiting_final = False
            self._cancel_awaiting_final_timer_nowait()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_speaking = False
            self._awaiting_final = True
            self._start_awaiting_final_timer()

        await super().process_frame(frame, direction)

    async def _handle_input_transcription(self, transcription, message):
        await super()._handle_input_transcription(transcription, message)
        self._awaiting_final = False
        self._cancel_awaiting_final_timer_nowait()
        # Runs inside `_receive_task`: ALWAYS schedule rotation out-of-band!
        self._schedule_rotation()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        self._schedule_rotation()
        async for frame in super().run_stt(audio):
            yield frame

    async def _cancel_rotation_tasks(self) -> None:
        await self._cancel_bg_task(self._awaiting_final_task)
        self._awaiting_final_task = None
        await self._cancel_bg_task(self._rotation_task)
        self._rotation_task = None
        self._rotation_in_progress = False

    async def stop(self, frame: EndFrame):
        await self._cancel_rotation_tasks()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        await self._cancel_rotation_tasks()
        await super().cancel(frame)

    async def cleanup(self):
        await self._cancel_rotation_tasks()
        await super().cleanup()


class ResilientGeminiTTSService(GeminiTTSService):
    """GeminiTTSService with explicit stream timeouts and immediate failover errors."""

    def __init__(
        self,
        *,
        request_timeout_s: float = DEFAULT_GEMINI_TTS_TIMEOUT_S,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._request_timeout_s = max(0.1, request_timeout_s)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        gen = super().run_tts(text, context_id)
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(gen.__anext__(), timeout=self._request_timeout_s)
                except StopAsyncIteration:
                    break
                except TimeoutError as exc:
                    await self.push_error(
                        error_msg=(f"{self} Gemini TTS timed out after {self._request_timeout_s}s"),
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
                error_msg=f"{self} Gemini TTS error: {exc}",
                exception=exc,
                category=category,
                force_treat_as_permanent=should_failover or True,
            )
        finally:
            await gen.aclose()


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

    return ResilientGeminiTTSService(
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
