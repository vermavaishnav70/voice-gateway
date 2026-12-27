"""Pause-safe user turn start/stop strategies.

Includes `SilentVADUserTurnStartStrategy` and `IncompleteUtteranceStopStrategy`.

Fixes two real-world turn-taking failure modes:
1. `SilentVADUserTurnStartStrategy`: starts a user turn on `VADUserStartedSpeakingFrame`
   only when the bot is NOT speaking. This preserves `BackchannelFilterProcessor` +
   `MinWordsUserTurnStartStrategy` interruption protection while the bot speaks, while
   ensuring every normal user turn starts on VAD so SmartTurn v3 and
   `IncompleteUtteranceStopStrategy` always see the full `VADStart -> audio -> VADStop ->
   Transcription` lifecycle without state resets.
2. `IncompleteUtteranceStopStrategy`: paired with SmartTurn v3 under Pipecat's
   `StrategyMode.ALL`:
   - Complete utterances (including wh-questions like "How are you?", punctuated short
     replies like "Not really.", "I can.", "Help me!") release immediately (0 ms added).
   - Thinking pauses, hesitation starters ("So", "Um", "Well", "Okay so"), hanging
     modal/question openers ("Can you", "Can I", "Could you", "What is"), trailing
     conjunctions/prepositions/articles/auxiliaries ("and", "the", "like", "is", "to"),
     and verbless subject fragments ("Both the major architecture") hold the turn open
     for `hold_secs` so natural thinking pauses merge into one complete turn.
   - Waits for a final `TranscriptionFrame` (or short grace window) before releasing on
     lagging interims so a mid-sentence trailing word isn't cut off early.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Coroutine
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start.base_user_turn_start_strategy import BaseUserTurnStartStrategy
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
        "you know",
        "kind of",
        "sort of",
    }
)

DEFAULT_INCOMPLETE_TAILS: frozenset[str] = frozenset(
    {
        # Conjunctions & subordinators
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
        "whether",
        "than",
        # Prepositions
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
        "between",
        "through",
        "during",
        "without",
        "against",
        "within",
        # Articles, determiners & possessives
        "the",
        "a",
        "an",
        "my",
        "our",
        "your",
        "their",
        "his",
        "her",
        "its",
        "this",
        "these",
        "those",
        "both",
        "either",
        "neither",
        # Fillers & hedges
        "like",
        "um",
        "uh",
        "umm",
        "uhh",
        "hmm",
        "hm",
        "just",
        "also",
        "very",
        "really",
        "actually",
        "basically",
        "literally",
        "not",
    }
)

# Auxiliaries/modals/copulas that require a following verb or complement unless part
# of a short yes/no or complete pronoun reply (e.g., "Yes I do", "I can.").
_TRAILING_AUXILIARIES: frozenset[str] = frozenset(
    {
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "being",
        "been",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "must",
    }
)

_SHORT_YES_NO_PREFIXES: frozenset[str] = frozenset({"yes", "yeah", "yep", "no", "nope"})

_WH_QUESTION_WORDS: frozenset[str] = frozenset({"who", "what", "where", "how", "when", "which"})
_COPULA_VERBS: frozenset[str] = frozenset({"is", "are", "was", "were"})
_SUBJECT_PRONOUNS: frozenset[str] = frozenset(
    {"i", "you", "we", "they", "he", "she", "it", "that", "this"}
)

# Complete short conversational replies that end on words in _INCOMPLETE_TAILS / pronouns
_COMPLETE_SHORT_REPLIES: frozenset[str] = frozenset(
    {
        "not really",
        "probably not",
        "definitely not",
        "certainly not",
        "of course not",
        "maybe not",
        "why not",
        "guess not",
        "hope not",
        "think not",
        "i guess not",
        "i hope not",
        "i think not",
        "help me",
        "trust me",
        "excuse me",
        "pardon me",
        "forgive me",
        "believe me",
        "follow me",
        "thank you",
        "got it",
        "got you",
    }
)

# Openers where ending on a pronoun ("Can you", "Can I", "Could you", "Tell me", "What do you")
# strongly indicates an unfinished question or request.
_OPENING_AUX_OR_IMPERATIVE: frozenset[str] = frozenset(
    {
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "do",
        "does",
        "did",
        "are",
        "is",
        "was",
        "were",
        "have",
        "has",
        "had",
        "let",
        "tell",
        "give",
        "show",
        "help",
        "ask",
    }
)

_TRAILING_PRONOUNS: frozenset[str] = frozenset(
    {"i", "you", "we", "they", "he", "she", "it", "me", "us", "them"}
)

# Determiner/quantifier leads that often begin a subject phrase before a mid-thought pause
# (e.g., "Both the major architecture", "The major architectural tradeoff").
_SUBJECT_FRAGMENT_LEADS: frozenset[str] = frozenset(
    {
        "both",
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "my",
        "our",
        "your",
        "their",
        "first",
        "second",
        "third",
        "another",
        "every",
        "each",
    }
)

# Common verbs/predicates indicating a determiner-led phrase already has a clause predicate.
_COMMON_PREDICATE_WORDS: frozenset[str] = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "may",
        "might",
        "must",
        "use",
        "uses",
        "used",
        "work",
        "works",
        "worked",
        "run",
        "runs",
        "ran",
        "make",
        "makes",
        "made",
        "take",
        "takes",
        "took",
        "get",
        "gets",
        "got",
        "give",
        "gives",
        "gave",
        "go",
        "goes",
        "went",
        "need",
        "needs",
        "needed",
        "want",
        "wants",
        "wanted",
        "help",
        "helps",
        "helped",
        "handle",
        "handles",
        "handled",
        "send",
        "sends",
        "sent",
        "fail",
        "fails",
        "failed",
        "pass",
        "passes",
        "passed",
        "stop",
        "stops",
        "stopped",
        "start",
        "starts",
        "started",
        "keep",
        "keeps",
        "kept",
        "let",
        "lets",
        "show",
        "shows",
        "showed",
        "tell",
        "tells",
        "told",
        "mean",
        "means",
        "meant",
        "think",
        "thinks",
        "thought",
        "know",
        "knows",
        "knew",
        "see",
        "sees",
        "saw",
        "say",
        "says",
        "said",
        "sound",
        "sounds",
        "look",
        "looks",
        "seem",
        "seems",
        "feel",
        "feels",
        "appear",
        "appears",
        "become",
        "becomes",
        "remain",
        "remains",
        "matter",
        "matters",
        "exist",
        "exists",
        "depend",
        "depends",
        "include",
        "includes",
        "contain",
        "contains",
        "require",
        "requires",
        "support",
        "supports",
        "allow",
        "allows",
        "provide",
        "provides",
        "return",
        "returns",
        "create",
        "creates",
        "come",
        "comes",
        "stay",
        "stays",
        "fit",
        "fits",
        "match",
        "matches",
        "hold",
        "holds",
        "done",
        "ready",
        "good",
        "fine",
        "great",
        "correct",
        "wrong",
        "true",
        "false",
        "better",
        "worse",
        "faster",
        "slower",
        "reasonable",
        "fair",
        "clear",
        "solid",
        "possible",
        "impossible",
        "likely",
        "unlikely",
        "simple",
        "easy",
        "hard",
        "helpful",
        "useful",
        "important",
        "accurate",
        "complete",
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
    has_terminal_punct = stripped.endswith((".", "?", "!"))

    # Exempt complete wh-questions like "How are you?", "Who are you?", "What is it?"
    if (
        len(tokens) == 3
        and tokens[0] in _WH_QUESTION_WORDS
        and tokens[1] in _COPULA_VERBS
        and tokens[2] in _TRAILING_PRONOUNS
    ):
        return False

    # Exempt well-known complete short replies ("Not really.", "Probably not.", "Help me!")
    if normalized_phrase in _COMPLETE_SHORT_REPLIES:
        return False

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

    last = tokens[-1]

    # Ends with a hanging conjunction, preposition, article, or filler
    if last in incomplete_tails:
        return True

    # Ends with a hanging auxiliary/modal ("The tradeoff is", "We can", "What is")
    # unless it's a short yes/no reply ("Yes I do", "Yes we can") or a punctuated
    # pronoun+auxiliary reply ("I can.", "It is.", "We will.").
    if last in _TRAILING_AUXILIARIES:
        if len(tokens) <= 3 and tokens[0] in _SHORT_YES_NO_PREFIXES:
            return False
        return not (
            stripped.endswith((".", "!")) and len(tokens) == 2 and tokens[0] in _SUBJECT_PRONOUNS
        )

    # Short unfinished question/request opener ending on a pronoun
    # (e.g., "Can you", "Can I", "Could you", "What do you", "Tell me", "Let me")
    # Punctuated imperatives/statements like "Help me!" or "Trust me." are complete.
    if (
        2 <= len(tokens) <= 3
        and last in _TRAILING_PRONOUNS
        and tokens[-2] in _OPENING_AUX_OR_IMPERATIVE
        and not stripped.endswith(("!", "."))
    ):
        return True

    # Unpunctuated determiner-led subject fragment with no predicate verb
    # (e.g., "Both the major architecture", "The major architectural tradeoff")
    return (
        2 <= len(tokens) <= 5
        and not has_terminal_punct
        and tokens[0] in _SUBJECT_FRAGMENT_LEADS
        and not any(tok in _COMMON_PREDICATE_WORDS for tok in tokens[1:])
        and not any(tok.endswith(("ed", "ing")) for tok in tokens[1:])
    )


class SilentVADUserTurnStartStrategy(BaseUserTurnStartStrategy):
    """Starts a user turn on VAD only when the bot is NOT speaking.

    When the bot is silent, starting immediately on `VADUserStartedSpeakingFrame`
    ensures downstream stop strategies (SmartTurn v3 and
    `IncompleteUtteranceStopStrategy`) observe the full VAD start -> audio -> VAD stop
    -> transcription lifecycle instead of having their state reset when the first
    transcription arrives late.

    When the bot IS speaking, VAD is ignored so `MinWordsUserTurnStartStrategy` and
    `BackchannelFilterProcessor` continue blocking coughs and short backchannels.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._bot_speaking = False

    async def handle_user_turn_started(self) -> None:
        self._bot_speaking = False

    async def process_frame(self, frame: Frame) -> ProcessFrameResult | None:
        await super().process_frame(frame)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame | InterruptionFrame):
            self._bot_speaking = False
        elif isinstance(frame, VADUserStartedSpeakingFrame) and not self._bot_speaking:
            await self.report_user_turn_started()
        return None


class IncompleteUtteranceStopStrategy(BaseUserTurnStopStrategy):
    """Holds end-of-turn during thinking pauses (`"So..."`, `"Can you"`, trailing `"and"`).

    Designed to run alongside `TurnAnalyzerUserTurnStopStrategy` (SmartTurn v3)
    in `StrategyMode.ALL`:
    - Complete final utterances immediately call `report_user_turn_stopped()` (0 ms added).
    - Lagging interims wait for `TranscriptionFrame` (up to `interim_grace_secs`) before
      concluding `incomplete=False` so late trailing words aren't cut off prematurely.
    - Incomplete utterances start a cancellable grace timer (`hold_secs`) managed via
      `self.create_task()`. If the user resumes speaking, the timer cancels and the turn
      stays open.
    """

    def __init__(
        self,
        *,
        hold_secs: float = 2.2,
        interim_grace_secs: float = 0.25,
        hesitation_starters: frozenset[str] = DEFAULT_HESITATION_STARTERS,
        hesitation_phrases: frozenset[str] = DEFAULT_HESITATION_PHRASES,
        incomplete_tails: frozenset[str] = DEFAULT_INCOMPLETE_TAILS,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._hold_secs = max(0.0, hold_secs)
        self._interim_grace_secs = max(0.0, interim_grace_secs)
        self._hesitation_starters = hesitation_starters
        self._hesitation_phrases = hesitation_phrases
        self._incomplete_tails = incomplete_tails

        self._segments: list[str] = []
        self._interim: str = ""
        self._vad_speaking: bool = False
        self._vad_stopped: bool = False
        self._has_final_since_vad_stop: bool = False
        self._reported: bool = False
        self._hold_task: asyncio.Task[None] | None = None
        self._interim_grace_task: asyncio.Task[None] | None = None

    @property
    def decision_scheduled(self) -> bool:
        return (self._hold_task is not None and not self._hold_task.done()) or (
            self._interim_grace_task is not None and not self._interim_grace_task.done()
        )

    def current_text(self) -> str:
        parts = list(self._segments)
        if self._interim:
            parts.append(self._interim)
        return " ".join(p.strip() for p in parts if p.strip()).strip()

    def _spawn_task(self, coro: Coroutine[Any, Any, Any], *, name: str) -> asyncio.Task[Any]:
        if getattr(self, "_task_manager", None) is not None:
            return self.create_task(coro, name=name)
        return asyncio.create_task(coro, name=name)

    async def _cancel_task_safe(self, task: asyncio.Task[Any] | None) -> None:
        if task is None or task.done() or task is asyncio.current_task():
            return
        if getattr(self, "_task_manager", None) is not None:
            with contextlib.suppress(Exception):
                await self.cancel_task(task)
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _cancel_hold(self) -> None:
        task = self._hold_task
        self._hold_task = None
        await self._cancel_task_safe(task)

    async def _cancel_interim_grace(self) -> None:
        task = self._interim_grace_task
        self._interim_grace_task = None
        await self._cancel_task_safe(task)

    async def _reset_turn(self, *, clear_vad_state: bool) -> None:
        self._segments.clear()
        self._interim = ""
        self._has_final_since_vad_stop = False
        self._reported = False
        if clear_vad_state:
            self._vad_speaking = False
            self._vad_stopped = False
        await self._cancel_hold()
        await self._cancel_interim_grace()

    async def handle_user_turn_started(self) -> None:
        # Preserve `_vad_speaking` and `_vad_stopped` in case the turn started
        # mid-utterance from a transcription (e.g. an interruption during bot speech).
        await self._reset_turn(clear_vad_state=False)

    async def handle_user_turn_stopped(self) -> None:
        await self._reset_turn(clear_vad_state=True)

    async def cleanup(self) -> None:
        await self._cancel_hold()
        await self._cancel_interim_grace()
        await super().cleanup()

    async def _hold_then_release(self) -> None:
        try:
            await asyncio.sleep(self._hold_secs)
            if not self._vad_speaking and not self._reported:
                self._reported = True
                word_count = len(self.current_text().split())
                logger.debug(
                    f"{self}: incomplete-utterance hold ({self._hold_secs}s) elapsed; "
                    f"releasing turn (words={word_count})"
                )
                await self.report_user_turn_stopped()
        except asyncio.CancelledError:
            return
        finally:
            if self._hold_task is asyncio.current_task():
                self._hold_task = None

    async def _wait_for_final_then_release(self) -> None:
        try:
            await asyncio.sleep(self._interim_grace_secs)
            if not self._vad_speaking and self._vad_stopped and not self._reported:
                text = self.current_text()
                if not text:
                    return
                incomplete = is_incomplete_utterance(
                    text,
                    hesitation_starters=self._hesitation_starters,
                    hesitation_phrases=self._hesitation_phrases,
                    incomplete_tails=self._incomplete_tails,
                )
                if not incomplete or self._hold_secs <= 0:
                    self._reported = True
                    await self.report_user_turn_stopped()
                elif self._hold_task is None or self._hold_task.done():
                    self._hold_task = self._spawn_task(
                        self._hold_then_release(),
                        name="incomplete-hold",
                    )
        except asyncio.CancelledError:
            return
        finally:
            if self._interim_grace_task is asyncio.current_task():
                self._interim_grace_task = None

    async def _evaluate(self, *, from_final: bool = False) -> None:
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

        # If we only have a lagging interim (no final TranscriptionFrame yet since VAD stopped),
        # wait briefly for the final transcript before concluding the utterance is complete.
        if (
            not from_final
            and not self._has_final_since_vad_stop
            and self._interim
            and not incomplete
            and self._interim_grace_secs > 0
        ):
            if self._interim_grace_task is None or self._interim_grace_task.done():
                self._interim_grace_task = self._spawn_task(
                    self._wait_for_final_then_release(),
                    name="interim-grace",
                )
            return

        if not incomplete or self._hold_secs <= 0:
            await self._cancel_hold()
            await self._cancel_interim_grace()
            self._reported = True
            await self.report_user_turn_stopped()
            return

        # Hold the turn open for `hold_secs` so the user can finish their thought
        await self._cancel_interim_grace()
        if self._hold_task is None or self._hold_task.done():
            logger.debug(
                f"{self}: holding turn for {self._hold_secs}s on incomplete utterance "
                f"(words={len(text.split())})"
            )
            self._hold_task = self._spawn_task(
                self._hold_then_release(),
                name="incomplete-hold",
            )

    async def process_frame(self, frame: Frame) -> ProcessFrameResult | None:
        await super().process_frame(frame)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._vad_speaking = True
            self._vad_stopped = False
            self._has_final_since_vad_stop = False
            self._reported = False
            await self._cancel_hold()
            await self._cancel_interim_grace()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._vad_speaking = False
            self._vad_stopped = True
            self._has_final_since_vad_stop = False
            await self._evaluate(from_final=False)
        elif isinstance(frame, InterimTranscriptionFrame):
            if frame.text.strip():
                self._interim = frame.text.strip()
                if self._vad_speaking:
                    if self._hold_task is not None and not self._hold_task.done():
                        await self._cancel_hold()
                    if self._interim_grace_task is not None and not self._interim_grace_task.done():
                        await self._cancel_interim_grace()
                elif self._vad_stopped:
                    await self._evaluate(from_final=False)
        elif isinstance(frame, TranscriptionFrame):
            if frame.text.strip():
                self._segments.append(frame.text.strip())
                self._interim = ""
                self._has_final_since_vad_stop = True
                await self._evaluate(from_final=True)
        return None
