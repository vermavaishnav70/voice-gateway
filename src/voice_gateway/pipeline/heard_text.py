"""Tracks text that actually reached playback (`TTSTextFrame`) per turn_id."""

from __future__ import annotations

from pipecat.frames.frames import Frame, TTSTextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class HeardTextTap(FrameProcessor):
    """Records `TTSTextFrame`s as they pass downstream (post-audio in Pipecat).

    Because Gemini TTS (and other non-word-timestamp TTS services in Pipecat)
    queues each sentence's `TTSTextFrame` behind its audio chunks, any sentence
    interrupted before finishing playback never arrives here. Thus `heard_text()`
    matches what the user actually heard within one sentence.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._current_turn_id: str | None = None
        self._buffers: dict[str, list[str]] = {}

    def start_turn(self, turn_id: str) -> None:
        self._current_turn_id = turn_id
        self._buffers[turn_id] = []

    def get_heard_text(self, turn_id: str | None = None) -> str:
        tid = turn_id or self._current_turn_id
        if not tid or tid not in self._buffers:
            return ""
        return " ".join(part.strip() for part in self._buffers[tid] if part.strip())

    def clear_turn(self, turn_id: str) -> None:
        self._buffers.pop(turn_id, None)
        if self._current_turn_id == turn_id:
            self._current_turn_id = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSTextFrame) and self._current_turn_id is not None:
            text = frame.text.strip()
            if text:
                self._buffers.setdefault(self._current_turn_id, []).append(text)
        await self.push_frame(frame, direction)
