"""Deterministic Fake STT and TTS services for zero-cost automated & load tests."""

from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import AsyncGenerator
from datetime import UTC, datetime

from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService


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
