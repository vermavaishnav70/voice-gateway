"""Real Gemini API smoke test (skipped unless `-m real` AND `GOOGLE_API_KEY` is set).

Synthesizes a short sentence with Gemini TTS (`gemini-3.8-flash-lite-tts`), then
transcribes that audio back with Gemini Transcribe (`gemini-3.5-transcribe`), and
asserts WER < 15% without weakening any target.
"""

from __future__ import annotations

import os
import wave
from pathlib import Path

import pytest
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from evals.transcription.run_wer import TARGET_MAX_WER, compute_wer, transcribe_file_gemini
from voice_gateway.config import Secrets, TTSConfig
from voice_gateway.providers.factory import build_tts_processor


@pytest.mark.real
@pytest.mark.asyncio
async def test_gemini_tts_to_stt_roundtrip(tmp_path: Path) -> None:
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        pytest.skip("GOOGLE_API_KEY not set")

    secrets = Secrets()
    tts = build_tts_processor(
        TTSConfig(provider="gemini", model="gemini-3.8-flash-lite-tts", voice="Kore"),
        secrets,
    )
    reference = "The voice gateway streams browser audio over WebRTC with low latency."

    down, _up = await run_test(
        tts,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(text=reference),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=3.0),
        ],
    )
    audio_chunks = [f.audio for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio_chunks, "Gemini TTS returned no audio frames"

    wav_path = tmp_path / "roundtrip.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"".join(audio_chunks))

    transcript = await transcribe_file_gemini(wav_path, api_key=api_key)
    wer = compute_wer(reference, transcript)
    assert wer < TARGET_MAX_WER, f"Roundtrip WER={wer:.1%} (ref={reference!r}, hyp={transcript!r})"
