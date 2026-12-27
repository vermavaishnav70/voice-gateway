"""Gate 2 Interview Panel agent & LangGraph adapter interface.

Designed to work identically in-process (Gate 2) and over the WebSocket SDK (Gate 4).
Key guarantees from PLAN.md:
- Interruption-safe history: retains only `heard_text` when interrupted.
- Idempotent scoring: never scores the same `turn_id` twice; uses word-boundary regexes.
- Checkpointing: persists interview stage, bounded history (`[-40:]`), and scores on final
  `speak` so a reconnected agent or restarted gateway resumes mid-interview without losing progress.
- Advances `question_index` only as question chunks are actually yielded so mid-stream
  cancellation never skips an unheard question.
- Session TTL eviction prevents unbounded `_sessions` leaks if `SessionEnded` never arrives.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.contract.events import (
    PlaybackFinished,
    SessionEnded,
    SessionStarted,
    TranscriptFinal,
    UserInterrupted,
)

DEFAULT_SESSION_TTL_S = 3600.0
_MAX_CHECKPOINT_HISTORY = 40
_MAX_IN_MEMORY_HISTORY = 100
_MAX_CHECKPOINT_SCORED_TURNS = 200

DEFAULT_QUESTIONS: list[dict[str, str]] = [
    {
        "topic": "architecture",
        "question": (
            "Welcome to your system design interview. "
            "To start, how would you design a low-latency voice gateway that isolates audio "
            "handling from downstream AI agents?"
        ),
        "keywords": "webrtc,stt,tts,websocket,queue,latency,isolation,pipeline,streaming",
    },
    {
        "topic": "reliability",
        "question": (
            "Good point. Now suppose the downstream agent disconnects mid-turn or slows down. "
            "How would you handle timeouts, reconnection, and session recovery?"
        ),
        "keywords": "reconnect,checkpoint,redis,timeout,filler,cancel,retry,heartbeat",
    },
    {
        "topic": "evaluation",
        "question": (
            "Finally, how would you evaluate turn-end detection and interruption accuracy "
            "without overfitting or breaking latency targets?"
        ),
        "keywords": "wer,p95,eval,backchannel,vad,interruption,latency,dataset,benchmark",
    },
]


@dataclass
class _InterviewState:
    question_index: int = 0
    history: list[dict[str, str]] = field(default_factory=list)
    scores: dict[str, int] = field(default_factory=dict)  # topic -> 1..5
    scored_turn_ids: set[str] = field(default_factory=set)
    completed: bool = False
    pending_turn_id: str | None = None
    pending_assistant_text: str = ""
    last_activity_at: float = 0.0

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "question_index": self.question_index,
            "history": list(self.history[-_MAX_CHECKPOINT_HISTORY:]),
            "scores": dict(self.scores),
            "scored_turn_ids": sorted(self.scored_turn_ids)[-_MAX_CHECKPOINT_SCORED_TURNS:],
            "completed": self.completed,
        }

    @classmethod
    def from_checkpoint(cls, data: dict[str, Any] | None) -> _InterviewState:
        if not data or not isinstance(data, dict):
            return cls()
        try:
            q_idx = max(0, int(data.get("question_index", 0)))
        except (TypeError, ValueError):
            q_idx = 0
        raw_scores = data.get("scores")
        scores: dict[str, int] = {}
        if isinstance(raw_scores, dict):
            for k, v in raw_scores.items():
                try:
                    scores[str(k)] = int(v)
                except (TypeError, ValueError):
                    continue
        raw_history = data.get("history")
        history = (
            list(raw_history)[-_MAX_IN_MEMORY_HISTORY:] if isinstance(raw_history, list) else []
        )
        raw_scored = data.get("scored_turn_ids")
        scored_ids = (
            {str(x) for x in raw_scored} if isinstance(raw_scored, list | set | tuple) else set()
        )
        return cls(
            question_index=q_idx,
            history=history,
            scores=scores,
            scored_turn_ids=scored_ids,
            completed=bool(data.get("completed", False)),
        )


_CLARIFY_RE = re.compile(
    r"\b("
    r"what\s+do\s+you\s+mean|can\s+you\s+(?:clarify|repeat|rephrase)|"
    r"could\s+you\s+(?:clarify|repeat|rephrase)|repeat\s+(?:the\s+question|that)|"
    r"say\s+that\s+again|didn'?t\s+(?:catch|understand)"
    r")\b",
    re.I,
)
_DONT_KNOW_RE = re.compile(
    r"\b(i\s+don'?t\s+know|i\s+can'?t\s+(?:recall|remember|answer)|skip\s+(?:this|it)|pass)\b",
    re.I,
)
_CUTOFF_TAILS = frozenset({"and", "or", "but", "so", "will", "would", "can", "could", "to", "the"})


def _score_answer(answer: str, keywords_csv: str) -> int:
    lowered = answer.lower()
    words = answer.split()
    keywords = [k.strip().lower() for k in keywords_csv.split(",") if k.strip()]
    hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", lowered))
    if len(words) < 4:
        return 1
    if hits >= 3 and len(words) >= 15:
        return 5
    if hits >= 2:
        return 4
    if hits >= 1 or len(words) >= 12:
        return 3
    return 2


# Type alias for plugging in an external LangGraph compiled graph or async callable:
#   async def run_graph(session_id: str, user_text: str, state: dict) -> tuple[list[str], dict]
LangGraphRunner = Callable[
    [str, str, dict[str, Any]],
    Awaitable[tuple[list[str], dict[str, Any]]],
]


class InterviewPanelAgent(AgentHandler):
    """Structured mock interview agent (and adapter host for a LangGraph panel)."""

    agent_id: ClassVar[str] = "interview"

    def __init__(
        self,
        *,
        questions: list[dict[str, str]] | None = None,
        langgraph_runner: LangGraphRunner | None = None,
        chunk_delay_s: float = 0.0,
        session_ttl_s: float = DEFAULT_SESSION_TTL_S,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._questions = questions or list(DEFAULT_QUESTIONS)
        self._langgraph_runner = langgraph_runner
        self._chunk_delay_s = chunk_delay_s
        self._session_ttl_s = max(0.0, session_ttl_s)
        self._clock = clock or time.monotonic
        self._sessions: dict[str, _InterviewState] = {}

    def get_state(self, session_id: str) -> _InterviewState | None:
        return self._sessions.get(session_id)

    def evict_expired_sessions(self) -> int:
        """Evict stale sessions whose `SessionEnded` event was never delivered."""
        if self._session_ttl_s <= 0:
            return 0
        now = self._clock()
        expired = [
            sid
            for sid, st in self._sessions.items()
            if st.last_activity_at > 0 and (now - st.last_activity_at) >= self._session_ttl_s
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
        return len(expired)

    async def on_session_started(self, event: SessionStarted) -> None:
        self.evict_expired_sessions()
        if event.resumed and event.checkpoint:
            state = _InterviewState.from_checkpoint(event.checkpoint)
        else:
            state = _InterviewState()
        state.last_activity_at = self._clock()
        self._sessions[event.session_id] = state

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        self.evict_expired_sessions()
        state = self._sessions.setdefault(ctx.session_id, _InterviewState())
        state.last_activity_at = self._clock()
        state.history.append({"role": "user", "text": event.text, "turn_id": event.turn_id})
        if len(state.history) > _MAX_IN_MEMORY_HISTORY:
            del state.history[:-_MAX_IN_MEMORY_HISTORY]
        state.pending_turn_id = event.turn_id
        state.pending_assistant_text = ""

        # If a real LangGraph runner is attached, delegate reasoning to it directly
        if self._langgraph_runner is not None:
            chunks, new_checkpoint = await self._langgraph_runner(
                ctx.session_id, event.text, state.to_checkpoint()
            )
            spoken: list[str] = []
            for chunk in chunks:
                if ctx.cancelled.is_set():
                    return
                if self._chunk_delay_s > 0:
                    await asyncio.sleep(self._chunk_delay_s)
                if ctx.cancelled.is_set():
                    return
                spoken.append(chunk)
                state.pending_assistant_text = " ".join(spoken)
                yield chunk
            ctx.set_checkpoint(new_checkpoint)
            return

        # Built-in scripted mock interview flow (idempotent scoring per turn_id).
        # Compute state transitions upfront and commit `question_index` / `completed`
        # ONLY when the corresponding question/wrap-up chunk is actually yielded so a
        # mid-turn cancellation before the question is spoken never skips an unheard question.
        reply_chunks: list[str] = []
        next_question_index: int | None = None
        mark_completed = False
        pending_score: tuple[str, int] | None = None

        if state.question_index == 0 and len(state.history) == 1:
            reply_chunks.append("Thanks for joining today.")
            reply_chunks.append(self._questions[0]["question"])
            next_question_index = 1
        elif not state.completed:
            prev_idx = max(0, min(state.question_index - 1, len(self._questions) - 1))
            prev_q = self._questions[prev_idx]
            cleaned_words = re.sub(r"[^\w\s']", " ", event.text.lower()).split()

            if _CLARIFY_RE.search(event.text):
                reply_chunks.append("Sure, let me re-state the question.")
                reply_chunks.append(prev_q["question"])
            elif (
                1 <= len(cleaned_words) <= 4
                and cleaned_words[-1] in _CUTOFF_TAILS
                and not event.text.strip().endswith("?")
            ):
                reply_chunks.append(
                    "It sounds like you got cut off. Go ahead and finish your thought."
                )
            else:
                skipped = bool(_DONT_KNOW_RE.search(event.text))
                projected_scores = dict(state.scores)
                if event.turn_id not in state.scored_turn_ids:
                    score = 1 if skipped else _score_answer(event.text, prev_q["keywords"])
                    pending_score = (prev_q["topic"], score)
                    projected_scores[prev_q["topic"]] = score

                if state.question_index < len(self._questions):
                    next_q = self._questions[state.question_index]
                    if skipped:
                        reply_chunks.append("No problem, let's move on to the next question.")
                    else:
                        reply_chunks.append(f"Got it, thank you for covering {prev_q['topic']}.")
                    reply_chunks.append(next_q["question"])
                    next_question_index = state.question_index + 1
                else:
                    mark_completed = True
                    avg = (
                        sum(projected_scores.values()) / len(projected_scores)
                        if projected_scores
                        else 0.0
                    )
                    breakdown = ", ".join(
                        f"{topic} {score} out of 5" for topic, score in projected_scores.items()
                    )
                    reply_chunks.append("That wraps up all of our interview questions.")
                    reply_chunks.append(
                        f"Your summary scorecard is: {breakdown}, "
                        f"for an average of {avg:.1f} out of 5."
                    )
        else:
            reply_chunks.append(
                "The interview is complete. Let me know if you want to review your scorecard."
            )

        spoken_parts: list[str] = []
        last_chunk_idx = len(reply_chunks) - 1
        for idx, chunk in enumerate(reply_chunks):
            if ctx.cancelled.is_set():
                return
            if self._chunk_delay_s > 0:
                await asyncio.sleep(self._chunk_delay_s)
            if ctx.cancelled.is_set():
                return
            if (
                idx == 0
                and pending_score is not None
                and event.turn_id not in state.scored_turn_ids
            ):
                topic, score = pending_score
                state.scores[topic] = score
                state.scored_turn_ids.add(event.turn_id)
            if idx == last_chunk_idx:
                if next_question_index is not None:
                    state.question_index = next_question_index
                if mark_completed:
                    state.completed = True
            spoken_parts.append(chunk)
            state.pending_assistant_text = " ".join(spoken_parts)
            yield chunk

        ctx.set_checkpoint(state.to_checkpoint())

    async def on_user_interrupted(self, event: UserInterrupted) -> None:
        state = self._sessions.get(event.session_id)
        if state is None:
            return
        state.last_activity_at = self._clock()
        # Keep ONLY what was actually heard in agent history (never unheard planned sentences)
        if event.heard_text.strip():
            state.history.append(
                {
                    "role": "assistant",
                    "text": event.heard_text.strip(),
                    "turn_id": event.turn_id,
                    "interrupted": "true",
                }
            )
            if len(state.history) > _MAX_IN_MEMORY_HISTORY:
                del state.history[:-_MAX_IN_MEMORY_HISTORY]
        if state.pending_turn_id == event.turn_id:
            state.pending_turn_id = None
            state.pending_assistant_text = ""

    async def on_playback_finished(self, event: PlaybackFinished) -> None:
        state = self._sessions.get(event.session_id)
        if state is None:
            return
        state.last_activity_at = self._clock()
        if state.pending_turn_id == event.turn_id:
            if state.pending_assistant_text:
                state.history.append(
                    {
                        "role": "assistant",
                        "text": state.pending_assistant_text,
                        "turn_id": event.turn_id,
                    }
                )
                if len(state.history) > _MAX_IN_MEMORY_HISTORY:
                    del state.history[:-_MAX_IN_MEMORY_HISTORY]
            state.pending_turn_id = None
            state.pending_assistant_text = ""

    async def on_session_ended(self, event: SessionEnded) -> None:
        self._sessions.pop(event.session_id, None)
