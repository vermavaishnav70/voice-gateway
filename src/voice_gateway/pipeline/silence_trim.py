"""Trim leading silence from streaming TTS audio frames to cut TTFA latency."""

from __future__ import annotations

import array
import sys

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# -50 dBFS in signed 16-bit PCM (32767 * 10^(-50/20) ~= 103.6)
DEFAULT_SILENCE_PEAK_THRESHOLD = 110
DEFAULT_MAX_TRIM_MS = 350.0
DEFAULT_FADE_IN_MS = 5.0
_SUBWINDOW_MS = 5.0


class LeadingSilenceTrimmerProcessor(FrameProcessor):
    """Strip leading near-silent PCM samples at the start of each TTS utterance.

    Neural streaming TTS engines (e.g. Deepgram Aura-2) commonly prepend 200-330 ms
    of room-tone / vocoder warm-up silence at the start of every utterance. Dropping
    leading sub-windows below `peak_threshold` (capped at `max_trim_ms`) and applying
    a short linear fade-in removes that dead air without clipping consonants or
    introducing clicks.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        peak_threshold: int = DEFAULT_SILENCE_PEAK_THRESHOLD,
        max_trim_ms: float = DEFAULT_MAX_TRIM_MS,
        fade_in_ms: float = DEFAULT_FADE_IN_MS,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._enabled = enabled
        self._peak_threshold = max(1, int(peak_threshold))
        self._max_trim_ms = max(0.0, float(max_trim_ms))
        self._fade_in_ms = max(0.0, float(fade_in_ms))
        self._trimming = False
        self._trimmed_ms = 0.0

    def _reset(self, *, trimming: bool) -> None:
        self._trimming = trimming
        self._trimmed_ms = 0.0

    def _apply_fade_in(self, samples: array.array, sample_rate: int, num_channels: int) -> None:
        if self._fade_in_ms <= 0.0 or not samples:
            return
        fade_frames = max(1, int(round(sample_rate * (self._fade_in_ms / 1000.0))))
        total_frames = len(samples) // num_channels
        n_frames = min(fade_frames, total_frames)
        for i in range(n_frames):
            gain = i / n_frames
            base = i * num_channels
            for ch in range(num_channels):
                samples[base + ch] = int(samples[base + ch] * gain)

    def _trim_audio_frame(self, frame: TTSAudioRawFrame) -> TTSAudioRawFrame | None:
        audio = frame.audio
        if not audio or len(audio) < 2:
            return frame

        sample_rate = max(1, int(frame.sample_rate or 24000))
        num_channels = max(1, int(frame.num_channels or 1))
        bytes_per_frame = 2 * num_channels
        usable_bytes = (len(audio) // bytes_per_frame) * bytes_per_frame
        if usable_bytes == 0:
            return frame

        samples = array.array("h")
        samples.frombytes(audio[:usable_bytes])
        if sys.byteorder != "little":
            samples.byteswap()

        subwindow_frames = max(1, int(round(sample_rate * (_SUBWINDOW_MS / 1000.0))))
        subwindow_samples = subwindow_frames * num_channels
        threshold = self._peak_threshold
        total_samples = len(samples)

        cut_sample = 0
        while cut_sample < total_samples and self._trimmed_ms < self._max_trim_ms:
            end_sample = min(cut_sample + subwindow_samples, total_samples)
            window = samples[cut_sample:end_sample]
            peak = max(abs(min(window)), abs(max(window))) if window else 0
            if peak >= threshold:
                break
            dropped_frames = (end_sample - cut_sample) // num_channels
            self._trimmed_ms += (dropped_frames / sample_rate) * 1000.0
            cut_sample = end_sample

        if cut_sample >= total_samples:
            # Entire chunk was leading silence; drop it and keep trimming if under cap.
            if self._trimmed_ms >= self._max_trim_ms:
                self._trimming = False
            return None

        # Speech detected (or trim cap hit): stop trimming for the rest of this utterance.
        self._trimming = False
        if cut_sample == 0:
            return frame

        trimmed = samples[cut_sample:]
        self._apply_fade_in(trimmed, sample_rate, num_channels)
        if sys.byteorder != "little":
            trimmed.byteswap()

        new_frame = TTSAudioRawFrame(
            audio=trimmed.tobytes(),
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
            context_id=frame.context_id,
        )
        if frame.pts is not None:
            new_frame.pts = frame.pts
        return new_frame

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if not self._enabled or direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSStartedFrame):
            self._reset(trimming=True)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSStoppedFrame | InterruptionFrame):
            self._reset(trimming=False)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSAudioRawFrame) and self._trimming:
            trimmed = self._trim_audio_frame(frame)
            if trimmed is not None:
                await self.push_frame(trimmed, direction)
            return

        await self.push_frame(frame, direction)
