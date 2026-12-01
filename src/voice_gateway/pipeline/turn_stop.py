"""Pause-safe user turn stop strategy (`IncompleteUtteranceStopStrategy`).

Paired with SmartTurn v3 under Pipecat's `StrategyMode.ALL`:
- Complete utterances release immediately (0 ms added latency).
- Solo hesitation starters ("So", "Um", "Well", "Like", "Actually", "Okay so")
  or utterances ending on incomplete trailing conjunctions/prepositions/fillers
  ("and", "but", "because", "to", "that", "um", "uh", or trailing comma) hold
  the turn open for `hold_secs` so thinking pauses merge into one turn instead
  of letting the bot interrupt mid-thought.
"""

from __future__ import annotations

import asyncio
import contextlib
import re

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_stop.base_user_turn_stop_strategy import BaseUserTurnStopStrategy

_STRIP_PUNCT_RE = re.compile(r"[^\w\s'-]+")

DEFAULT_HESITATION_STARTERS: frozenset[str] = frozenset(
    {
        "so",
        "um",
        "uh",
        "uhh",
        "umm",
        "hmm",
        "hm",
        "well",
        "like",
        "actually",
        "basically",
        "okay",
        "ok",
        "alright",
        "right",
        "yeah",
        "yep",
        "wait",
        "let",
        "mean",
        "i",
        "think",
    }
)

DEFAULT_HESITATION_PHRASES: frozenset[str] = frozenset(
    {
        "i mean",
        "i think",
        "let me think",
        "let me see",
        "one second",
        "hold on",
        "give me a second",
        "okay so",
        "ok so",
        "yeah so",
        "well so",
        "um so",
        "uh so",
        "so um",
        "so uh",
        "so like",
        "like um",
    }
)

DEFAULT_INCOMPLETE_TAILS: frozenset[str] = frozenset(
    {
        "and",
        "but",
        "or",
        "nor",
        "so",
        "because",
        "since",
        "while",
        "although",
        "though",
        "unless",
        "until",
        "if",
        "when",
        "where",
        "which",
        "that",
        "who",
        "whom",
        "whose",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "into",
        "about",
        "as",
        "by",
        "like",
        "the",
        "a",
        "an",
        "my",
        "our",
        "your",
        "their",
        "this",
        "these",
        "those",
        "um",
        "uh",
        "umm",
        "uhh",
        "hmm",
        "hm",
    }
)


def is_incomplete_utterance(
    text: str,
    *,
    hesitation_starters: frozenset[str] = DEFAULT_HESITATION_STARTERS,
    hesitation_phrases: frozenset[str] = DEFAULT_HESITATION_PHRASES,
    incomplete_tails: frozenset[str] = DEFAULT_INCOMPLETE_TAILS,
) -> bool:
    """Return True if `text` looks like a thinking pause or unfinished clause."""
    stripped = text.strip()
    if not stripped:
        return True

    # Trailing comma, ellipsis, or dash strongly signals continuation
    if stripped.endswith((",", "...", "…", "-", "—")):
        return True

    cleaned = _STRIP_PUNCT_RE.sub(" ", stripped.lower()).strip()
    tokens = [t for t in cleaned.split() if t]
    if not tokens:
        return True

    normalized_phrase = " ".join(tokens)
    if normalized_phrase in hesitation_phrases:
        return True

    # Solo 1-2 word hesitation starters (e.g., "So", "Um", "Well like", "Yeah um")
    # Allow explicit 1-word acknowledgments ("okay", "ok", "yeah", "right") to pass through.
    if (
        len(tokens) <= 2
        and all(tok in hesitation_starters for tok in tokens)
        and tokens not in (["okay"], ["ok"], ["yeah"], ["right"])
    ):
        return True

    # Ends with a hanging conjunction, preposition, article, or filler ("... and", "... um")
    return tokens[-1] in incomplete_tails


class IncompleteUtteranceStopStrategy(BaseUserTurnStopStrategy):
    """Holds end-of-turn during thinking pauses (`"So..."`, `"Um..."`, trailing `"and"`).

    Designed to run alongside `TurnAnalyzerUserTurnStopStrategy` (SmartTurn v3)
    in `StrategyMode.ALL`:
    - Complete utterances immediately call `report_user_turn_stopped()` (0 ms added).
    - Incomplete utterances start a cancellable grace timer (`hold_secs`). If the
      user resumes speaking, the timer cancels and the turn stays open.
    """

    def __init__(
        self,
        *,
        hold_secs: float = 1.8,
        hesitation_starters: frozenset[str] = DEFAULT_HESITATION_STARTERS,
        hesitation_phrases: frozenset[str] = DEFAULT_HESITATION_PHRASES,
        incomplete_tails: frozenset[str] = DEFAULT_INCOMPLETE_TAILS,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._hold_secs = max(0.0, hold_secs)
        self._hesitation_starters = hesitation_starters
        self._hesitation_phrases = hesitation_phrases
        self._incomplete_tails = incomplete_tails

        self._segments: list[str] = []
        self._interim: str = ""
        self._vad_speaking: bool = False
        self._vad_stopped: bool = False
        self._reported: bool = False
        self._hold_task: asyncio.Task[None] | None = None

    @property
    def decision_scheduled(self) -> bool:
        return self._hold_task is not None and not self._hold_task.done()

    def current_text(self) -> str:
        parts = list(self._segments)
        if self._interim:
            parts.append(self._interim)
        return " ".join(p.strip() for p in parts if p.strip()).strip()

    async def _cancel_hold(self) -> None:
        task = self._hold_task
        self._hold_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _reset_turn(self, *, clear_vad_speaking: bool) -> None:
        self._segments.clear()
        self._interim = ""
        self._vad_stopped = False
        self._reported = False
        if clear_vad_speaking:
            self._vad_speaking = False
        await self._cancel_hold()

    async def handle_user_turn_started(self) -> None:
        await self._reset_turn(clear_vad_speaking=False)

    async def handle_user_turn_stopped(self) -> None:
        await self._reset_turn(clear_vad_speaking=True)

    async def cleanup(self) -> None:
        await self._cancel_hold()
        await super().cleanup()

    async def _hold_then_release(self) -> None:
        try:
            await asyncio.sleep(self._hold_secs)
            if not self._vad_speaking and not self._reported:
                self._reported = True
                logger.debug(
                    f"{self}: incomplete-utterance hold ({self._hold_secs}s) elapsed; "
                    f"releasing turn [{self.current_text()!r}]"
                )
                await self.report_user_turn_stopped()
        except asyncio.CancelledError:
            return
        finally:
            self._hold_task = None

    async def _evaluate(self) -> None:
        if self._vad_speaking or not self._vad_stopped or self._reported:
            return
        text = self.current_text()
        if not text:
            # Wait for transcript to arrive before deciding
            return

        incomplete = is_incomplete_utterance(
            text,
            hesitation_starters=self._hesitation_starters,
            hesitation_phrases=self._hesitation_phrases,
            incomplete_tails=self._incomplete_tails,
        )
        if not incomplete or self._hold_secs <= 0:
            await self._cancel_hold()
            self._reported = True
            await self.report_user_turn_stopped()
            return

        # Hold the turn open for `hold_secs` so the user can finish their thought
        if self._hold_task is None or self._hold_task.done():
            logger.debug(
                f"{self}: holding turn for {self._hold_secs}s on incomplete utterance [{text!r}]"
            )
            self._hold_task = asyncio.create_task(
                self._hold_then_release(),
                name=f"{self}-incomplete-hold",
            )

    async def process_frame(self, frame: Frame) -> ProcessFrameResult | None:
        await super().process_frame(frame)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._vad_speaking = True
            self._vad_stopped = False
            self._reported = False
            await self._cancel_hold()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._vad_speaking = False
            self._vad_stopped = True
            await self._evaluate()
        elif isinstance(frame, InterimTranscriptionFrame):
            if frame.text.strip():
                self._interim = frame.text.strip()
                # New interim speech cancels any pending hold timer
                if self._hold_task is not None and not self._hold_task.done():
                    await self._cancel_hold()
        elif isinstance(frame, TranscriptionFrame):
            if frame.text.strip():
                self._segments.append(frame.text.strip())
                self._interim = ""
                await self._evaluate()
        return None
