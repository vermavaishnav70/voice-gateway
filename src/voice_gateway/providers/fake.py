"""Deterministic Fake STT and TTS services for zero-cost automated & load tests."""

from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import AsyncGenerator, Awaitable, Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.utils.text.base_text_aggregator import TextType


def generate_pcm_silence(duration_ms: int, sample_rate: int = 24000) -> bytes:
    """Return 16-bit mono PCM silence of the requested duration."""
    n_samples = int(sample_rate * (duration_ms / 1000.0))
    return b"\x00\x00" * n_samples


def generate_pcm_tone(
    duration_ms: int,
    *,
    sample_rate: int = 24000,
    freq_hz: float = 440.0,
    amplitude: int = 4000,
) -> bytes:
    """Return a clean 16-bit mono PCM sine wave (never recorded user audio)."""
    n_samples = int(sample_rate * (duration_ms / 1000.0))
    buf = bytearray(n_samples * 2)
    for i in range(n_samples):
        val = int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
        struct.pack_into("<h", buf, i * 2, val)
    return bytes(buf)


class FakeSTTService(STTService):
    """Deterministic STT service for contract, failover, and concurrency tests.

    Supports scripted transcripts, simulated latency, and forced failure/timeout
    injection to exercise Gate 5 failover cleanly.
    """

    def __init__(
        self,
        *,
        scripted_transcripts: list[str] | None = None,
        emit_interim: bool = True,
        latency_s: float = 0.0,
        fail_after_calls: int | None = None,
        fail_with_timeout: bool = False,
        sample_rate: int = 16000,
        **kwargs,
    ) -> None:
        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=0.05,
            settings=STTSettings(model="fake-stt", language=None),
            **kwargs,
        )
        self._scripted = list(scripted_transcripts or [])
        self._emit_interim = emit_interim
        self._latency_s = latency_s
        self._fail_after_calls = fail_after_calls
        self._fail_with_timeout = fail_with_timeout
        self._call_count = 0
        self.received_chunks = 0

    def can_generate_metrics(self) -> bool:
        return True

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        self._call_count += 1
        self.received_chunks += 1
        if self._latency_s > 0:
            await asyncio.sleep(self._latency_s)

        if self._fail_after_calls is not None and self._call_count > self._fail_after_calls:
            if self._fail_with_timeout:
                err_msg = f"{self.name}: simulated STT timeout"
                exc: Exception = TimeoutError(err_msg)
            else:
                err_msg = f"{self.name}: simulated STT provider error"
                exc = RuntimeError(err_msg)
            await self.push_error(
                error_msg=err_msg,
                exception=exc,
                force_treat_as_permanent=True,
            )
            return

        if not self._scripted:
            yield None
            return

        text = self._scripted.pop(0)
        ts = datetime.now(UTC).isoformat()
        if self._emit_interim and " " in text:
            first_part = text.split(" ", 1)[0]
            yield InterimTranscriptionFrame(
                text=first_part,
                user_id="user",
                timestamp=ts,
            )
        yield TranscriptionFrame(
            text=text,
            user_id="user",
            timestamp=ts,
            finalized=True,
        )


class FakeTTSService(TTSService):
    """Deterministic TTS service emitting synthetic PCM frames without network calls."""

    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        chunk_duration_ms: int = 60,
        chunks_per_utterance: int = 3,
        latency_s: float = 0.0,
        chunk_interval_s: float = 0.0,
        fail_after_calls: int | None = None,
        fail_with_timeout: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            sample_rate=sample_rate,
            push_text_frames=True,
            settings=TTSSettings(model="fake-tts", voice="fake", language=None),
            **kwargs,
        )
        self._chunk_duration_ms = chunk_duration_ms
        self._chunks_per_utterance = chunks_per_utterance
        self._latency_s = latency_s
        self._chunk_interval_s = chunk_interval_s
        self._fail_after_calls = fail_after_calls
        self._fail_with_timeout = fail_with_timeout
        self._call_count = 0
        self.synthesized_texts: list[str] = []

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        self._call_count += 1
        if self._latency_s > 0:
            await asyncio.sleep(self._latency_s)

        if self._fail_after_calls is not None and self._call_count > self._fail_after_calls:
            if self._fail_with_timeout:
                err_msg = f"{self.name}: simulated TTS timeout"
                exc: Exception = TimeoutError(err_msg)
            else:
                err_msg = f"{self.name}: simulated TTS provider error"
                exc = RuntimeError(err_msg)
            await self.push_error(
                error_msg=err_msg,
                exception=exc,
                force_treat_as_permanent=True,
            )
            return

        self.synthesized_texts.append(text)
        yield TTSStartedFrame(context_id=context_id)
        pcm = generate_pcm_tone(self._chunk_duration_ms, sample_rate=self.sample_rate)
        for idx in range(self._chunks_per_utterance):
            if idx > 0 and self._chunk_interval_s > 0:
                await asyncio.sleep(self._chunk_interval_s)
            yield TTSAudioRawFrame(
                audio=pcm,
                sample_rate=self.sample_rate,
                num_channels=1,
                context_id=context_id,
            )
        yield TTSStoppedFrame(context_id=context_id)


class FakeLiveS2SService(FrameProcessor):
    """Deterministic stand-in for the Gemini Live S2S service (no network, no cost).

    Mimics the contract the real service has with the gateway: it owns the registered
    `ask_agent` tool, calls it once per simulated user turn, then "speaks" the returned
    reply as `TTSStartedFrame` / `TTSTextFrame` / `TTSAudioRawFrame` / `TTSStoppedFrame`.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        model_latency_s: float = 0.0,
        chunk_duration_ms: int = 60,
        chunk_interval_s: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._sample_rate = sample_rate
        self._model_latency_s = model_latency_s
        self._chunk_duration_ms = chunk_duration_ms
        self._chunk_interval_s = chunk_interval_s
        self._handlers: dict[str, Callable[[Any], Awaitable[None]]] = {}
        self.spoken: list[str] = []
        self.tool_calls: list[str] = []

    def register_function(
        self, name: str, handler: Callable[[Any], Awaitable[None]], **_kw
    ) -> None:
        self._handlers[name] = handler

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def simulate_user_turn(self, text: str, *, tool_name: str = "ask_agent") -> dict | None:
        """Drive one turn: VAD stop -> tool call -> spoken reply -> bot stopped."""
        await self.push_frame(VADUserStoppedSpeakingFrame())
        if self._model_latency_s > 0:
            await asyncio.sleep(self._model_latency_s)
        captured: dict[str, Any] = {}

        async def _result_callback(result: Any, **_kw: Any) -> None:
            captured["result"] = result

        params = SimpleNamespace(
            function_name=tool_name,
            tool_call_id=f"call-{len(self.tool_calls) + 1}",
            arguments={"user_text": text},
            result_callback=_result_callback,
        )
        self.tool_calls.append(text)
        await self._handlers[tool_name](params)
        result = captured.get("result") or {}
        reply = str(result.get("reply", "")).strip()
        if not reply or result.get("action") == "silent":
            return result
        await self._speak(reply)
        return result

    async def _speak(self, reply: str) -> None:
        self.spoken.append(reply)
        pcm = generate_pcm_tone(self._chunk_duration_ms, sample_rate=self._sample_rate)
        await self.push_frame(TTSStartedFrame())
        await self.push_frame(
            TTSAudioRawFrame(audio=pcm, sample_rate=self._sample_rate, num_channels=1)
        )
        await self.push_frame(TTSTextFrame(text=reply, text_type=TextType.SENTENCE))
        if self._chunk_interval_s > 0:
            await asyncio.sleep(self._chunk_interval_s)
        await self.push_frame(TTSStoppedFrame())
        await self.push_frame(BotStoppedSpeakingFrame())
