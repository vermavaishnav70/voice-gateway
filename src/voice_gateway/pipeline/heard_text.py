"""Tracks text that actually reached playback (`TTSTextFrame`) per turn_id."""

from __future__ import annotations

from collections import OrderedDict

from pipecat.frames.frames import Frame, TTSTextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

_DEFAULT_MAX_TRACKED_TURNS = 64


def _norm_key(text: str) -> str:
    return " ".join(text.strip().lower().split())


class HeardTextTap(FrameProcessor):
    """Records `TTSTextFrame`s as they pass downstream (post-audio in Pipecat).

    Because Gemini TTS (and other non-word-timestamp TTS services in Pipecat)
    queues each sentence's `TTSTextFrame` behind its audio chunks, any sentence
    interrupted before finishing playback never arrives here. Thus `heard_text()`
    matches what the user actually heard within one sentence.

    Supports ignoring transient slow-filler system utterances so they never
    pollute a turn's `heard_text`.
    """

    def __init__(self, *, max_tracked_turns: int = _DEFAULT_MAX_TRACKED_TURNS, **kwargs) -> None:
        super().__init__(**kwargs)
        self._max_tracked_turns = max(1, max_tracked_turns)
        self._current_turn_id: str | None = None
        self._buffers: OrderedDict[str, list[str]] = OrderedDict()
        self._ignored_fillers: OrderedDict[str, list[str]] = OrderedDict()

    def start_turn(self, turn_id: str) -> None:
        self._current_turn_id = turn_id
        self._buffers[turn_id] = []
        self._buffers.move_to_end(turn_id)
        while len(self._buffers) > self._max_tracked_turns:
            evicted, _ = self._buffers.popitem(last=False)
            self._ignored_fillers.pop(evicted, None)

    def ignore_text_once(self, turn_id: str, text: str) -> None:
        """Suppress the next `TTSTextFrame` matching `text` for `turn_id` (e.g. slow filler)."""
        key = _norm_key(text)
        if not key:
            return
        self._ignored_fillers.setdefault(turn_id, []).append(key)
        self._ignored_fillers.move_to_end(turn_id)
        while len(self._ignored_fillers) > self._max_tracked_turns:
            self._ignored_fillers.popitem(last=False)

    def get_heard_text(self, turn_id: str | None = None) -> str:
        tid = turn_id or self._current_turn_id
        if not tid or tid not in self._buffers:
            return ""
        return " ".join(part.strip() for part in self._buffers[tid] if part.strip())

    def clear_turn(self, turn_id: str) -> None:
        self._buffers.pop(turn_id, None)
        self._ignored_fillers.pop(turn_id, None)
        if self._current_turn_id == turn_id:
            self._current_turn_id = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSTextFrame) and self._current_turn_id is not None:
            text = frame.text.strip()
            if text:
                ignored = self._ignored_fillers.get(self._current_turn_id)
                key = _norm_key(text)
                if ignored and key in ignored:
                    ignored.remove(key)
                    if not ignored:
                        self._ignored_fillers.pop(self._current_turn_id, None)
                else:
                    self._buffers.setdefault(self._current_turn_id, []).append(text)
        await self.push_frame(frame, direction)
