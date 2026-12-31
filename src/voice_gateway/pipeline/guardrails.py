"""Layer 1 gateway-side agent policy & guardrails (agent-agnostic).

Enforces reusable safety, budget, capability, and output-hygiene policies
without leaking any domain logic (e.g. interview rubrics) into the gateway:
- Session turn & wall-clock duration limits
- Pre-agent noise filtering, negation-safe spoken exit commands, and profanity/abuse handling
- Post-agent stateful markdown/code-fence/URL sanitization, char budget, and loop breaker
- Agent capability checks (e.g. `allow_agent_end_session`)
"""

from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from voice_gateway.config import AgentPolicyConfig

# Precompiled regexes for spoken-text sanitization
_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|mailto:)[^)]+\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_URL_TRAILING_PUNCT = ".,!?;:)]}"
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")
# Paired markdown bold/italic regexes that leave snake_case identifiers (`user_id`)
# and math expressions (`2 * 3`) intact.
_BOLD_STAR_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_BOLD_UNDER_RE = re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)")
_ITALIC_STAR_RE = re.compile(r"(?<!\w)\*(?=\S)(.+?)(?<=\S)\*(?!\w)")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_(?=\S)(.+?)(?<=\S)_(?!\w)")
_STRAY_DOUBLE_EMPH_RE = re.compile(r"(?<!\w)(?:\*\*|__)|(?:\*\*|__)(?!\w)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Word-boundary profanity lexicon (English + inflections + common Hinglish/Devanagari abuse)
DEFAULT_PROFANITY_WORDS: frozenset[str] = frozenset(
    {
        "fuck",
        "fucked",
        "fucker",
        "fuckers",
        "fucking",
        "fucks",
        "motherfucker",
        "motherfuckers",
        "motherfucking",
        "shit",
        "shits",
        "shitted",
        "shitting",
        "shitty",
        "bullshit",
        "bitch",
        "bitches",
        "bitching",
        "bitchy",
        "bastard",
        "bastards",
        "asshole",
        "assholes",
        "dickhead",
        "dickheads",
        "cunt",
        "cunts",
        "madarchod",
        "bhenchod",
        "behenchod",
        "bhosdike",
        "bhosdi",
        "chutiya",
        "chutiyas",
        "choot",
        "gandu",
        "harami",
        "haramis",
        "मादरचोद",
        "बहनचोद",
        "भोसडी",
        "भोसडीके",
        "चूतिया",
        "गांडू",
    }
)

# Short static fallback replies that should not trip the loop breaker when repeated naturally.
_DEFAULT_EXEMPT_LOOP_PHRASES: frozenset[str] = frozenset(
    {
        (
            "i don t know the answer to that from my faq knowledge base please contact "
            "support example com for help with that question"
        ),
        "it sounds like you got cut off go ahead and finish your thought",
        "sorry that took too long to answer please try again",
        "sorry i ran into a problem answering that could you repeat",
    }
)


def normalize_for_match(text: str) -> str:
    """NFKC-normalize, lowercase, and strip punctuation/symbols preserving combining marks."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    cleaned = "".join(
        " " if unicodedata.category(ch)[0] in ("P", "S", "C") else ch for ch in normalized
    ).strip()
    return _MULTI_SPACE_RE.sub(" ", cleaned)


def _strip_bare_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    trailing = ""
    while raw and raw[-1] in _URL_TRAILING_PUNCT:
        trailing = raw[-1] + trailing
        raw = raw[:-1]
    return trailing


def sanitize_spoken_text(text: str) -> str:
    """Strip markdown, code blocks, and bare URLs while preserving identifiers & punctuation."""
    out = _CODE_BLOCK_RE.sub(" ", text)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _BARE_URL_RE.sub(_strip_bare_url, out)
    out = _INLINE_CODE_RE.sub(r"\1", out)
    out = _HEADING_RE.sub("", out)
    out = _BULLET_RE.sub("", out)
    out = _BOLD_STAR_RE.sub(r"\1", out)
    out = _BOLD_UNDER_RE.sub(r"\1", out)
    out = _ITALIC_STAR_RE.sub(r"\1", out)
    out = _ITALIC_UNDER_RE.sub(r"\1", out)
    out = _STRAY_DOUBLE_EMPH_RE.sub("", out)
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    return out


def contains_profanity(
    text: str,
    *,
    extra_words: list[str] | None = None,
) -> bool:
    """Token-level profanity check with NFKC normalization (avoids substring false positives)."""
    norm = normalize_for_match(text)
    if not norm:
        return False
    lexicon = DEFAULT_PROFANITY_WORDS
    if extra_words:
        lexicon = lexicon | frozenset(
            normalize_for_match(w) for w in extra_words if normalize_for_match(w)
        )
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

# Normalized negation tokens/bigrams that reverse an exit phrase ("don't end the session").
_NEGATION_PATTERNS = (
    " don t ",
    " dont ",
    " do not ",
    " not ",
    " never ",
    " didn t ",
    " didnt ",
    " did not ",
    " won t ",
    " wont ",
    " will not ",
    " can t ",
    " cant ",
    " cannot ",
    " shouldn t ",
    " shouldnt ",
    " should not ",
)


def is_user_exit_command(text: str, exit_phrases: list[str]) -> bool:
    """Return True if normalized user text is a short, direct, non-negated spoken exit command."""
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
        if not p:
            continue
        needle = f" {p} "
        idx = padded.find(needle)
        if idx == -1:
            continue
        prefix_padded = f"{padded[: idx + 1]}"
        if any(neg in prefix_padded for neg in _NEGATION_PATTERNS):
            continue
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
        exempt_loop_phrases: frozenset[str] | None = None,
        min_loop_words: int = 4,
    ) -> None:
        self._policy = policy
        self._clock = clock or time.monotonic
        self._started_at = self._clock()
        self._turn_count = 0
        self._profanity_strikes = 0
        self._exempt_loop_phrases = (
            exempt_loop_phrases if exempt_loop_phrases is not None else _DEFAULT_EXEMPT_LOOP_PHRASES
        )
        self._min_loop_words = max(1, min_loop_words)

        # Per-turn output tracking
        self._turn_char_counts: dict[str, int] = {}
        self._turn_reply_parts: dict[str, list[str]] = {}
        self._turn_in_code_fence: dict[str, bool] = {}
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

    def remaining_duration_s(self) -> float | None:
        """Seconds remaining before `max_session_duration_s` expires, or None if disabled."""
        limit = self._policy.max_session_duration_s
        if limit <= 0:
            return None
        elapsed = self._clock() - self._started_at
        return max(0.0, limit - elapsed)

    def can_agent_end_session(self) -> bool:
        return self._policy.allow_agent_end_session

    def clear_turn(self, turn_id: str) -> None:
        """Release per-turn tracking state on interrupt, timeout, error, or overwrite."""
        self._turn_char_counts.pop(turn_id, None)
        self._turn_reply_parts.pop(turn_id, None)
        self._turn_in_code_fence.pop(turn_id, None)

    def _strip_code_fences_stateful(self, turn_id: str, text: str) -> str:
        """Strip ```` ```...``` ```` code fences even when opening/closing fences span chunks."""
        in_fence = self._turn_in_code_fence.get(turn_id, False)
        if not in_fence and "```" not in text:
            return text

        kept: list[str] = []
        pos = 0
        while True:
            idx = text.find("```", pos)
            if idx == -1:
                if not in_fence:
                    kept.append(text[pos:])
                break
            if not in_fence:
                kept.append(text[pos:idx])
                in_fence = True
            else:
                in_fence = False
            pos = idx + 3

        if in_fence:
            self._turn_in_code_fence[turn_id] = True
        else:
            self._turn_in_code_fence.pop(turn_id, None)

        return " ".join(part for part in kept if part)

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
        if self._policy.strip_markdown:
            unfenced = self._strip_code_fences_stateful(turn_id, text)
            out = sanitize_spoken_text(unfenced)
        else:
            out = text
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
        self._turn_in_code_fence.pop(turn_id, None)
        full_norm = normalize_for_match(" ".join(parts))
        if not full_norm:
            return False

        # Avoid false trips on known static fallback prompts or very short acknowledgments.
        if full_norm in self._exempt_loop_phrases or len(full_norm.split()) < self._min_loop_words:
            self._last_reply_norm = None
            self._duplicate_streak = 0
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


async def evaluate_user_input_guard(
    guard: SessionPolicyGuard,
    text: str,
    *,
    tracer: Any = None,
    on_drop: Callable[[InputVerdict], Awaitable[None]] | None = None,
    on_warn: Callable[[InputVerdict], Awaitable[None]] | None = None,
    on_end: Callable[[InputVerdict], Awaitable[None]] | None = None,
) -> InputVerdict:
    """Evaluate `guard.check_user_input(text)` and run shared drop/warn/end hooks."""
    verdict = guard.check_user_input(text)
    if verdict.action == "drop":
        if tracer is not None:
            tracer.discard_current()
        if on_drop is not None:
            await on_drop(verdict)
    elif verdict.action == "warn_and_skip":
        if on_warn is not None:
            await on_warn(verdict)
    elif verdict.action == "end_session":
        if on_end is not None:
            await on_end(verdict)
    return verdict


def start_duration_watchdog(
    guard: SessionPolicyGuard,
    *,
    name: str,
    on_expired: Callable[[str, str], Awaitable[None]],
) -> asyncio.Task[None] | None:
    """Schedule a proactive max-duration watchdog task when `max_session_duration_s` is enabled."""
    remaining = guard.remaining_duration_s()
    if remaining is None:
        return None

    async def _watchdog() -> None:
        try:
            if remaining > 0:
                await asyncio.sleep(remaining)
            await on_expired(
                "max_session_duration_reached",
                guard.policy.session_limit_goodbye_text,
            )
        except asyncio.CancelledError:
            return

    return asyncio.create_task(_watchdog(), name=name)
