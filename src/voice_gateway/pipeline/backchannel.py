"""Backchannel filtering processor and interruption override strategy (Gate 3).

Prevents short acknowledgments ("mm-hmm", "uh-huh", "yeah", "okay") spoken while
the assistant is talking from triggering false interruptions, converting them to
Pipecat's `UserBackchannelFrame` instead — while always letting explicit stop/control
words ("stop", "wait", "hold", "pause", "no", "cancel", "quiet") interrupt immediately.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
    UserBackchannelFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start.base_user_turn_start_strategy import BaseUserTurnStartStrategy

_NON_WORD_RE = re.compile(r"[^\w\s'-]+")

DEFAULT_INTERRUPTION_OVERRIDE_WORDS: frozenset[str] = frozenset(
    {"stop", "wait", "hold", "pause", "no", "cancel", "quiet"}
)


def normalize_tokens(text: str) -> list[str]:
    cleaned = _NON_WORD_RE.sub(" ", text.lower()).strip()
    return [tok for tok in cleaned.split() if tok]


def is_backchannel_text(
    text: str,
    backchannel_lexicon: frozenset[str],
    *,
    min_interruption_words: int = 2,
    interruption_override_words: frozenset[str] = DEFAULT_INTERRUPTION_OVERRIDE_WORDS,
) -> bool:
    """Return True if `text` is a backchannel or too short to count as a real interruption."""
    tokens = normalize_tokens(text)
    if not tokens:
        return True
    # Explicit stop/control words ALWAYS bypass backchannel filtering & min_interruption_words
    if any(tok in interruption_override_words for tok in tokens):
        return False
    # Pure backchannel phrases (e.g. "mm-hmm", "yeah okay", "uh-huh right")
    if all(
        tok in backchannel_lexicon or tok.replace("-", "") in backchannel_lexicon for tok in tokens
    ):
        return True
    # Single-word non-backchannel utterances can also be suppressed if min_interruption_words > 1
    non_bc = [
        tok
        for tok in tokens
        if tok not in backchannel_lexicon and tok.replace("-", "") not in backchannel_lexicon
    ]
    return len(non_bc) < min_interruption_words


class BackchannelFilterProcessor(FrameProcessor):
    """Converts backchannel transcriptions during bot speech into `UserBackchannelFrame`.

    When `enabled=False` (i.e. `interruption_strategy == "vad"`), acts as a transparent
    pass-through so both interruption modes can be measured cleanly.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        backchannel_words: list[str] | None = None,
        min_interruption_words: int = 2,
        interruption_override_words: Iterable[str] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._enabled = enabled
        self._lexicon: frozenset[str] = frozenset(
            w.lower().strip() for w in (backchannel_words or [])
        )
        self._override_words: frozenset[str] = (
            frozenset(w.lower().strip() for w in interruption_override_words if w.strip())
            if interruption_override_words is not None
            else DEFAULT_INTERRUPTION_OVERRIDE_WORDS
        )
        self._min_interruption_words = min_interruption_words
        self._bot_speaking = False
        self.suppressed_count = 0

    @property
    def bot_speaking(self) -> bool:
        return self._bot_speaking

    @property
    def interruption_override_words(self) -> frozenset[str]:
        return self._override_words

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, BotStoppedSpeakingFrame | InterruptionFrame):
            self._bot_speaking = False
            await self.push_frame(frame, direction)
            return

        if (
            self._enabled
            and self._bot_speaking
            and isinstance(frame, TranscriptionFrame | InterimTranscriptionFrame)
        ) and is_backchannel_text(
            frame.text,
            self._lexicon,
            min_interruption_words=self._min_interruption_words,
            interruption_override_words=self._override_words,
        ):
            self.suppressed_count += 1
            if isinstance(frame, TranscriptionFrame):
                await self.push_frame(
                    UserBackchannelFrame(
                        text=frame.text,
                        user_id=frame.user_id,
                        timestamp=frame.timestamp,
                    ),
                    direction,
                )
            return

        await self.push_frame(frame, direction)


class InterruptionOverrideUserTurnStartStrategy(BaseUserTurnStartStrategy):
    """Immediately starts an interruption when an override command word is spoken during playback.

    Bypasses `MinWordsUserTurnStartStrategy` for single-word control commands such as
    "Stop!", "Wait!", "Hold", "Pause", "No!", "Cancel", or "Quiet".
    """

    def __init__(
        self,
        *,
        override_words: Iterable[str] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._override_words: frozenset[str] = (
            frozenset(w.lower().strip() for w in override_words if w.strip())
            if override_words is not None
            else DEFAULT_INTERRUPTION_OVERRIDE_WORDS
        )
        self._bot_speaking = False

    async def handle_user_turn_started(self) -> None:
        self._bot_speaking = False

    async def process_frame(self, frame: Frame) -> ProcessFrameResult | None:
        await super().process_frame(frame)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame | InterruptionFrame):
            self._bot_speaking = False
        elif (
            self._bot_speaking
            and isinstance(frame, TranscriptionFrame | InterimTranscriptionFrame)
            and any(tok in self._override_words for tok in normalize_tokens(frame.text))
        ):
            await self.report_user_turn_started()
        return None
