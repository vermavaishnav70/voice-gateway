"""Layer 1 gateway-side agent policy & guardrails (agent-agnostic).

Enforces reusable safety, budget, capability, and output-hygiene policies
without leaking any domain logic (e.g. interview rubrics) into the gateway:
- Session turn & wall-clock duration limits
- Pre-agent noise filtering, spoken exit commands, and profanity/abuse handling
- Post-agent markdown/URL sanitization, per-turn character budget, and loop breaker
- Agent capability checks (e.g. `allow_agent_end_session`)
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from voice_gateway.config import AgentPolicyConfig

# Precompiled regexes for spoken-text sanitization
_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|mailto:)[^)]+\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")
_BOLD_ITALIC_RE = re.compile(r"(\*\*|__|\*|_)")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Word-boundary profanity lexicon (English + common Hinglish/Devanagari abuse)
DEFAULT_PROFANITY_WORDS: frozenset[str] = frozenset(
    {
        "fuck",
        "fucking",
        "fucker",
        "motherfucker",
        "shit",
        "bullshit",
        "bitch",
        "bastard",
        "asshole",
        "dickhead",
        "cunt",
        "madarchod",
        "bhenchod",
        "behenchod",
        "bhosdike",
        "bhosdi",
        "chutiya",
        "choot",
        "gandu",
        "harami",
        "मादरचोद",
        "बहनचोद",
        "भोसडी",
        "भोसडीके",
        "चूतिया",
        "गांडू",
    }
)


def normalize_for_match(text: str) -> str:
    """Lowercase and strip punctuation/symbols while preserving Unicode combining marks."""
    cleaned = "".join(
        " " if unicodedata.category(ch)[0] in ("P", "S", "C") else ch for ch in text.lower()
    ).strip()
    return _MULTI_SPACE_RE.sub(" ", cleaned)


def sanitize_spoken_text(text: str) -> str:
    """Strip markdown, code blocks, and bare URLs so TTS speaks clean prose."""
    out = _CODE_BLOCK_RE.sub(" ", text)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _BARE_URL_RE.sub("", out)
    out = _INLINE_CODE_RE.sub(r"\1", out)
    out = _HEADING_RE.sub("", out)
    out = _BULLET_RE.sub("", out)
    out = _BOLD_ITALIC_RE.sub("", out)
    return _MULTI_SPACE_RE.sub(" ", out).strip()


def contains_profanity(
    text: str,
    *,
    extra_words: list[str] | None = None,
) -> bool:
    """Token-level profanity check (avoids substring false positives)."""
    norm = normalize_for_match(text)
    if not norm:
        return False
    lexicon = DEFAULT_PROFANITY_WORDS
    if extra_words:
        lexicon = lexicon | frozenset(w.lower().strip() for w in extra_words if w.strip())
    tokens = norm.split()
    return any(tok in lexicon for tok in tokens)


_NON_COMMAND_EXIT_CONTEXTS = (
    "you should",
    "it should",
    "we should",
    "they should",
    "system should",
    "agent should",
    "if you",
    "when you",
    "if we",
    "when we",
    "at this",
    "on this",
    "route it",
    "then it",
    "suppose",
)

_COMMAND_EXIT_PREFIXES = (
    "please ",
    "okay ",
    "ok ",
    "alright ",
    "hey ",
    "can we ",
    "could we ",
    "let s ",
    "lets ",
    "i want ",
    "i d like ",
    "id like ",
    "we can ",
    "just ",
)


def is_user_exit_command(text: str, exit_phrases: list[str]) -> bool:
    """Return True if normalized user text is a short, direct spoken exit command."""
    norm = normalize_for_match(text)
    tokens = norm.split()
    if not tokens or len(tokens) > 10:
        return False
    padded = f" {norm} "
    if any(f" {ctx} " in padded for ctx in _NON_COMMAND_EXIT_CONTEXTS):
        return False
    if len(tokens) > 7 and not norm.startswith(_COMMAND_EXIT_PREFIXES):
        return False
    for phrase in exit_phrases:
        p = normalize_for_match(phrase)
        if p and f" {p} " in padded:
            return True
    return False


@dataclass(frozen=True)
class InputVerdict:
    action: Literal["allow", "drop", "warn_and_skip", "end_session"]
    reason: str = "ok"
    speak_text: str | None = None


@dataclass(frozen=True)
class OutputVerdict:
    text: str
    truncated: bool = False


class SessionPolicyGuard:
    """Stateful per-session Layer 1 policy enforcer."""

    def __init__(
        self,
        policy: AgentPolicyConfig,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._policy = policy
        self._clock = clock or time.monotonic
        self._started_at = self._clock()
        self._turn_count = 0
        self._profanity_strikes = 0

        # Per-turn output tracking
        self._turn_char_counts: dict[str, int] = {}
        self._turn_reply_parts: dict[str, list[str]] = {}
        self._last_reply_norm: str | None = None
        self._duplicate_streak: int = 0

    @property
    def policy(self) -> AgentPolicyConfig:
        return self._policy

    @property
    def turn_count(self) -> int:
        return self._turn_count

    @property
    def profanity_strikes(self) -> int:
        return self._profanity_strikes

    def can_agent_end_session(self) -> bool:
        return self._policy.allow_agent_end_session

    def check_user_input(self, text: str) -> InputVerdict:
        """Evaluate user text BEFORE forwarding `transcript.final` to the agent."""
        # 1. Session wall-clock limit
        if (
            self._policy.max_session_duration_s > 0
            and (self._clock() - self._started_at) >= self._policy.max_session_duration_s
        ):
            return InputVerdict(
                action="end_session",
                reason="max_session_duration_reached",
                speak_text=self._policy.session_limit_goodbye_text,
            )

        # 2. Drop tiny noise fragments
        cleaned = normalize_for_match(text)
        if len(cleaned) < self._policy.min_user_chars:
            return InputVerdict(action="drop", reason="below_min_user_chars")

        # 3. Spoken exit commands (never forwarded to or scored by the agent)
        if self._policy.enable_user_exit_phrases and is_user_exit_command(
            text, self._policy.user_exit_phrases
        ):
            return InputVerdict(
                action="end_session",
                reason="user_exit_command",
                speak_text=self._policy.user_exit_goodbye_text,
            )

        # 4. Profanity / abuse guardrail
        if self._policy.profanity_action != "pass" and contains_profanity(
            text, extra_words=self._policy.extra_profanity_words
        ):
            self._profanity_strikes += 1
            if (
                self._policy.profanity_action == "end_session"
                or self._profanity_strikes > self._policy.max_profanity_warnings
            ):
                return InputVerdict(
                    action="end_session",
                    reason="profanity_limit_exceeded",
                    speak_text=self._policy.profanity_end_text,
                )
            return InputVerdict(
                action="warn_and_skip",
                reason="profanity_warning",
                speak_text=self._policy.profanity_warning_text,
            )

        # 4b. Drop stray single-word noise / side-speech (e.g. "Sarah") when configured
        tokens = cleaned.split()
        if self._policy.min_user_words > 1 and len(tokens) < self._policy.min_user_words:
            allowed = frozenset(w.lower().strip() for w in self._policy.allowed_single_words)
            if not (len(tokens) == 1 and tokens[0] in allowed):
                return InputVerdict(action="drop", reason="below_min_user_words")

        # 5. Session max turns budget
        if self._policy.max_turns > 0 and self._turn_count >= self._policy.max_turns:
            return InputVerdict(
                action="end_session",
                reason="max_turns_reached",
                speak_text=self._policy.session_limit_goodbye_text,
            )

        self._turn_count += 1
        return InputVerdict(action="allow", reason="ok")

    def filter_agent_chunk(self, turn_id: str, text: str) -> OutputVerdict:
        """Sanitize and enforce per-turn character cap on an agent `speak` chunk."""
        out = sanitize_spoken_text(text) if self._policy.strip_markdown else text
        if not out:
            return OutputVerdict(text="", truncated=False)

        cap = self._policy.max_reply_chars_per_turn
        used = self._turn_char_counts.get(turn_id, 0)
        truncated = False
        if cap > 0:
            remaining = cap - used
            if remaining <= 0:
                return OutputVerdict(text="", truncated=True)
            if len(out) > remaining:
                cut = out[:remaining].rsplit(" ", 1)[0].strip() or out[:remaining]
                out = cut
                truncated = True

        self._turn_char_counts[turn_id] = cap if truncated else used + len(out)
        self._turn_reply_parts.setdefault(turn_id, []).append(out)
        return OutputVerdict(text=out, truncated=truncated)

    def finalize_agent_turn(self, turn_id: str) -> bool:
        """Finalize turn output; returns True if the duplicate-reply loop breaker tripped."""
        parts = self._turn_reply_parts.pop(turn_id, [])
        self._turn_char_counts.pop(turn_id, None)
        full_norm = normalize_for_match(" ".join(parts))
        if not full_norm:
            return False

        limit = self._policy.max_consecutive_duplicate_replies
        if limit <= 0:
            self._last_reply_norm = full_norm
            self._duplicate_streak = 0
            return False

        if full_norm == self._last_reply_norm:
            self._duplicate_streak += 1
        else:
            self._last_reply_norm = full_norm
            self._duplicate_streak = 0

        return self._duplicate_streak >= limit
