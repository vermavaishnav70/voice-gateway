"""Unit tests for LeadingSilenceTrimmerProcessor."""

from __future__ import annotations

import array
import sys

import pytest
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from voice_gateway.pipeline.silence_trim import LeadingSilenceTrimmerProcessor


def _pcm_bytes(samples: list[int]) -> bytes:
    arr = array.array("h", samples)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _pcm_samples(raw: bytes) -> list[int]:
    arr = array.array("h")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def _capture_processor(proc: LeadingSilenceTrimmerProcessor) -> list[Frame]:
    pushed: list[Frame] = []

    async def _push(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        if direction == FrameDirection.DOWNSTREAM:
            pushed.append(frame)

    proc.push_frame = _push  # type: ignore[method-assign]
    return pushed


@pytest.mark.asyncio
async def test_drops_pure_leading_silence_and_trims_onset_with_fade_in() -> None:
    proc = LeadingSilenceTrimmerProcessor(peak_threshold=110, max_trim_ms=350.0, fade_in_ms=5.0)
    out = _capture_processor(proc)
    sr = 24000
    chunk_20ms = sr // 50  # 480 samples

    await proc.process_frame(TTSStartedFrame(), FrameDirection.DOWNSTREAM)
    # 200ms pure silence (10 chunks of 20ms) -> dropped completely
    for _ in range(10):
        await proc.process_frame(
            TTSAudioRawFrame(audio=_pcm_bytes([0] * chunk_20ms), sample_rate=sr, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
    assert len(out) == 1  # only TTSStartedFrame so far

    # Mixed chunk: 10ms silence (240 samples) + 10ms speech (240 samples at amplitude 5000)
    mixed = [10] * 240 + [5000] * 240
    await proc.process_frame(
        TTSAudioRawFrame(audio=_pcm_bytes(mixed), sample_rate=sr, num_channels=1),
        FrameDirection.DOWNSTREAM,
    )
    assert len(out) == 2
    trimmed_frame = out[1]
    assert isinstance(trimmed_frame, TTSAudioRawFrame)
    trimmed = _pcm_samples(trimmed_frame.audio)
    assert len(trimmed) == 240
    # First sample ramped to 0 by 5ms fade-in; tail stays full amplitude
    assert trimmed[0] == 0
    assert trimmed[-1] == 5000

    # Subsequent quiet frame inside same utterance passes untouched (trimming finished)
    await proc.process_frame(
        TTSAudioRawFrame(audio=_pcm_bytes([0] * chunk_20ms), sample_rate=sr, num_channels=1),
        FrameDirection.DOWNSTREAM,
    )
    assert len(out) == 3

    await proc.process_frame(TTSStoppedFrame(), FrameDirection.DOWNSTREAM)


@pytest.mark.asyncio
async def test_trim_cap_stops_dropping_after_max_trim_ms() -> None:
    proc = LeadingSilenceTrimmerProcessor(peak_threshold=110, max_trim_ms=100.0, fade_in_ms=5.0)
    out = _capture_processor(proc)
    sr = 24000
    chunk_50ms = sr // 20  # 1200 samples

    await proc.process_frame(TTSStartedFrame(), FrameDirection.DOWNSTREAM)
    # 100ms dropped (2 chunks)
    for _ in range(2):
        await proc.process_frame(
            TTSAudioRawFrame(audio=_pcm_bytes([0] * chunk_50ms), sample_rate=sr, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
    assert len(out) == 1

    # Next silent chunk passes through because 100ms cap reached
    await proc.process_frame(
        TTSAudioRawFrame(audio=_pcm_bytes([0] * chunk_50ms), sample_rate=sr, num_channels=1),
        FrameDirection.DOWNSTREAM,
    )
    assert len(out) == 2


@pytest.mark.asyncio
async def test_interruption_resets_trimming_state() -> None:
    proc = LeadingSilenceTrimmerProcessor()
    out = _capture_processor(proc)
    sr = 24000
    chunk = sr // 50

    await proc.process_frame(TTSStartedFrame(), FrameDirection.DOWNSTREAM)
    await proc.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    # After interruption, silent audio passes through (not mid-utterance trimming)
    await proc.process_frame(
        TTSAudioRawFrame(audio=_pcm_bytes([0] * chunk), sample_rate=sr, num_channels=1),
        FrameDirection.DOWNSTREAM,
    )
    assert len(out) == 3
