"""Gate 3 FAQ bot — proves a second agent shares the gateway with zero gateway code changes.

Answers grounded questions from a curated knowledge base and explicitly states
when it does not know the answer instead of hallucinating.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, ClassVar

from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.contract.events import (
    PlaybackFinished,
    SessionEnded,
    SessionStarted,
    TranscriptFinal,
    UserInterrupted,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "can",
        "do",
        "does",
        "for",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "tell",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
    }
)

DEFAULT_SESSION_TTL_S = 3600.0
_MAX_IN_MEMORY_HISTORY = 100


@dataclass(frozen=True)
class FAQEntry:
    id: str
    keywords: frozenset[str]
    answer: str


DEFAULT_FAQ_ENTRIES: list[FAQEntry] = [
    FAQEntry(
        id="hours",
        keywords=frozenset({"hours", "open", "schedule", "business", "support", "time"}),
        answer=(
            "Our support team is available Monday through Friday from 9 AM to 6 PM Eastern time. "
            "Emergency on-call coverage runs 24 hours a day for production incidents."
        ),
    ),
    FAQEntry(
        id="pricing",
        keywords=frozenset({"price", "pricing", "cost", "plan", "plans", "subscription", "free"}),
        answer=(
            "We offer a free developer tier for prototyping, a Pro plan at 49 dollars per month, "
            "and custom Enterprise pricing with dedicated SLAs."
        ),
    ),
    FAQEntry(
        id="refund",
        keywords=frozenset({"refund", "refunds", "cancel", "cancellation", "money", "back"}),
        answer=(
            "You can cancel your subscription at any time from billing settings. "
            "Annual plans are eligible for a full refund within 14 days of purchase."
        ),
    ),
    FAQEntry(
        id="security",
        keywords=frozenset(
            {"security", "encrypt", "encryption", "audio", "privacy", "store", "data"}
        ),
        answer=(
            "All audio streams are encrypted in transit over WebRTC DTLS-SRTP and TLS. "
            "Raw audio is never stored on disk by default, and text transcripts follow "
            "your retention TTL."
        ),
    ),
    FAQEntry(
        id="webrtc",
        keywords=frozenset({"webrtc", "browser", "microphone", "audio", "codec", "latency"}),
        answer=(
            "The voice gateway streams browser microphone audio over WebRTC for low-latency "
            "full-duplex conversation, with target end-to-end reply latency under 2.5 seconds."
        ),
    ),
    FAQEntry(
        id="agents",
        keywords=frozenset({"agent", "agents", "sdk", "websocket", "connect", "plug", "protocol"}),
        answer=(
            "Any text-based agent can connect to the gateway over wss using a scoped bearer key "
            "and our Python SDK, or directly with the version 1 JSON event protocol."
        ),
    ),
    FAQEntry(
        id="languages",
        keywords=frozenset({"language", "languages", "multilingual", "spanish", "hindi", "french"}),
        answer=(
            "Speech recognition automatically detects over 85 languages including code-switching, "
            "and text-to-speech supports over 100 languages."
        ),
    ),
    FAQEntry(
        id="failover",
        keywords=frozenset(
            {"failover", "fallback", "outage", "backup", "nvidia", "gemini", "down"}
        ),
        answer=(
            "If the primary Gemini STT or TTS provider fails, the gateway automatically fails over "
            "to configured backup providers such as NVIDIA Riva so the next turn succeeds."
        ),
    ),
    FAQEntry(
        id="interruption",
        keywords=frozenset({"interrupt", "interruption", "barge", "stop", "backchannel", "mm"}),
        answer=(
            "You can interrupt the assistant mid-sentence at any time. "
            "Short acknowledgments like mm-hmm or okay are filtered so they do not "
            "cut off the reply."
        ),
    ),
    FAQEntry(
        id="contact",
        keywords=frozenset({"contact", "email", "human", "help", "ticket", "reach"}),
        answer=(
            "You can reach our team by emailing support@example.com or opening a ticket "
            "in the customer portal."
        ),
    ),
]

UNKNOWN_ANSWER = (
    "I don't know the answer to that from my FAQ knowledge base. "
    "Please contact support@example.com for help with that question."
)


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


class FAQAgent(AgentHandler):
    """Knowledge-base FAQ voice agent with explicit unknown-question abstention."""

    agent_id: ClassVar[str] = "faq"

    def __init__(
        self,
        *,
        entries: list[FAQEntry] | None = None,
        min_match_score: float = 0.25,
        chunk_delay_s: float = 0.0,
        session_ttl_s: float = DEFAULT_SESSION_TTL_S,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._entries = entries or list(DEFAULT_FAQ_ENTRIES)
        self._min_match_score = min_match_score
        self._chunk_delay_s = chunk_delay_s
        self._session_ttl_s = max(0.0, session_ttl_s)
        self._clock = clock or time.monotonic
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._pending: dict[str, tuple[str, str]] = {}
        self._last_activity: dict[str, float] = {}

    def evict_expired_sessions(self) -> int:
        """Remove stale session state if `SessionEnded` was never delivered."""
        if self._session_ttl_s <= 0:
            return 0
        now = self._clock()
        expired = [
            sid for sid, last in self._last_activity.items() if (now - last) >= self._session_ttl_s
        ]
        for sid in expired:
            self._history.pop(sid, None)
            self._pending.pop(sid, None)
            self._last_activity.pop(sid, None)
        return len(expired)

    def _touch(self, session_id: str) -> None:
        self._last_activity[session_id] = self._clock()

    def lookup(self, question: str) -> FAQEntry | None:
        q_tokens = _tokenize(question)
        if not q_tokens:
            return None
        best_entry: FAQEntry | None = None
        best_score = 0.0
        for entry in self._entries:
            overlap = q_tokens & entry.keywords
            if not overlap:
                continue
            # Weighted by query coverage + raw hits so targeted questions rank cleanly
            score = len(overlap) / max(1, min(len(q_tokens), 4))
            if score > best_score:
                best_score = score
                best_entry = entry
        if best_score < self._min_match_score:
            return None
        return best_entry

    async def on_session_started(self, event: SessionStarted) -> None:
        self.evict_expired_sessions()
        if event.resumed and event.checkpoint and "history" in event.checkpoint:
            self._history[event.session_id] = list(event.checkpoint["history"])[
                -_MAX_IN_MEMORY_HISTORY:
            ]
        else:
            self._history[event.session_id] = []
        self._touch(event.session_id)

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        self.evict_expired_sessions()
        hist = self._history.setdefault(ctx.session_id, [])
        hist.append({"role": "user", "text": event.text, "turn_id": event.turn_id})
        if len(hist) > _MAX_IN_MEMORY_HISTORY:
            del hist[:-_MAX_IN_MEMORY_HISTORY]
        self._touch(ctx.session_id)

        entry = self.lookup(event.text)
        answer = entry.answer if entry is not None else UNKNOWN_ANSWER
        # Stream sentence-by-sentence for low TTS first-audio latency
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
        spoken: list[str] = []
        for sentence in sentences:
            if ctx.cancelled.is_set():
                return
            if self._chunk_delay_s > 0:
                await asyncio.sleep(self._chunk_delay_s)
            if ctx.cancelled.is_set():
                return
            spoken.append(sentence)
            self._pending[ctx.session_id] = (event.turn_id, " ".join(spoken))
            yield sentence

        ctx.set_checkpoint({"history": hist[-20:]})

    async def on_user_interrupted(self, event: UserInterrupted) -> None:
        hist = self._history.setdefault(event.session_id, [])
        if event.heard_text.strip():
            hist.append(
                {
                    "role": "assistant",
                    "text": event.heard_text.strip(),
                    "turn_id": event.turn_id,
                    "interrupted": True,
                }
            )
            if len(hist) > _MAX_IN_MEMORY_HISTORY:
                del hist[:-_MAX_IN_MEMORY_HISTORY]
        pending = self._pending.get(event.session_id)
        if pending is not None and pending[0] == event.turn_id:
            self._pending.pop(event.session_id, None)
        self._touch(event.session_id)

    async def on_playback_finished(self, event: PlaybackFinished) -> None:
        pending = self._pending.get(event.session_id)
        if pending and pending[0] == event.turn_id:
            self._pending.pop(event.session_id, None)
            hist = self._history.setdefault(event.session_id, [])
            hist.append({"role": "assistant", "text": pending[1], "turn_id": event.turn_id})
            if len(hist) > _MAX_IN_MEMORY_HISTORY:
                del hist[:-_MAX_IN_MEMORY_HISTORY]
        self._touch(event.session_id)

    async def on_session_ended(self, event: SessionEnded) -> None:
        self._history.pop(event.session_id, None)
        self._pending.pop(event.session_id, None)
        self._last_activity.pop(event.session_id, None)
