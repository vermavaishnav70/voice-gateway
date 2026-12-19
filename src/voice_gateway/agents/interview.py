"""Gate 2 Interview Panel agent & LangGraph adapter interface.

Designed to work identically in-process (Gate 2) and over the WebSocket SDK (Gate 4).
Key guarantees from PLAN.md:
- Interruption-safe history: retains only `heard_text` when interrupted.
- Idempotent scoring: never scores the same `turn_id` twice.
- Checkpointing: persists interview stage, history, and scores on final `speak` so
  a reconnected agent or restarted gateway resumes mid-interview without losing progress.
- `LangGraphInterviewAdapter`: drop-in adapter protocol so the user's existing
  LangGraph panel graph plugs right into this SDK handler with zero gateway changes.
"""

from __future__ import annotations

import asyncio
import re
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

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "question_index": self.question_index,
            "history": list(self.history),
            "scores": dict(self.scores),
            "scored_turn_ids": sorted(self.scored_turn_ids),
            "completed": self.completed,
        }

    @classmethod
    def from_checkpoint(cls, data: dict[str, Any] | None) -> _InterviewState:
        if not data:
            return cls()
        return cls(
            question_index=int(data.get("question_index", 0)),
            history=list(data.get("history", [])),
            scores={str(k): int(v) for k, v in data.get("scores", {}).items()},
            scored_turn_ids=set(data.get("scored_turn_ids", [])),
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
    hits = sum(1 for kw in keywords if kw in lowered)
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
    ) -> None:
        self._questions = questions or list(DEFAULT_QUESTIONS)
        self._langgraph_runner = langgraph_runner
        self._chunk_delay_s = chunk_delay_s
        self._sessions: dict[str, _InterviewState] = {}

    def get_state(self, session_id: str) -> _InterviewState | None:
        return self._sessions.get(session_id)

    async def on_session_started(self, event: SessionStarted) -> None:
        if event.resumed and event.checkpoint:
            self._sessions[event.session_id] = _InterviewState.from_checkpoint(event.checkpoint)
        else:
            self._sessions[event.session_id] = _InterviewState()

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        state = self._sessions.setdefault(ctx.session_id, _InterviewState())
        state.history.append({"role": "user", "text": event.text, "turn_id": event.turn_id})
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

        # Built-in scripted mock interview flow (idempotent scoring per turn_id)
        reply_chunks: list[str] = []
        if state.question_index == 0 and len(state.history) == 1:
            reply_chunks.append("Thanks for joining today.")
            reply_chunks.append(self._questions[0]["question"])
            state.question_index = 1
        elif not state.completed:
            prev_idx = min(state.question_index - 1, len(self._questions) - 1)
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
                # Never double-score a turn_id even on retry/interruption
                if event.turn_id not in state.scored_turn_ids:
                    score = 1 if skipped else _score_answer(event.text, prev_q["keywords"])
                    state.scores[prev_q["topic"]] = score
                    state.scored_turn_ids.add(event.turn_id)

                if state.question_index < len(self._questions):
                    next_q = self._questions[state.question_index]
                    if skipped:
                        reply_chunks.append("No problem, let's move on to the next question.")
                    else:
                        reply_chunks.append(f"Got it, thank you for covering {prev_q['topic']}.")
                    reply_chunks.append(next_q["question"])
                    state.question_index += 1
                else:
                    state.completed = True
                    avg = sum(state.scores.values()) / len(state.scores) if state.scores else 0.0
                    breakdown = ", ".join(
                        f"{topic} {score} out of 5" for topic, score in state.scores.items()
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
        for chunk in reply_chunks:
            if ctx.cancelled.is_set():
                return
            if self._chunk_delay_s > 0:
                await asyncio.sleep(self._chunk_delay_s)
            if ctx.cancelled.is_set():
                return
            spoken_parts.append(chunk)
            state.pending_assistant_text = " ".join(spoken_parts)
            yield chunk

        ctx.set_checkpoint(state.to_checkpoint())

    async def on_user_interrupted(self, event: UserInterrupted) -> None:
        state = self._sessions.get(event.session_id)
        if state is None:
            return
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
        state.pending_turn_id = None
        state.pending_assistant_text = ""

    async def on_playback_finished(self, event: PlaybackFinished) -> None:
        state = self._sessions.get(event.session_id)
        if state is None:
            return
        if state.pending_turn_id == event.turn_id and state.pending_assistant_text:
            state.history.append(
                {
                    "role": "assistant",
                    "text": state.pending_assistant_text,
                    "turn_id": event.turn_id,
                }
            )
        state.pending_turn_id = None
        state.pending_assistant_text = ""

    async def on_session_ended(self, event: SessionEnded) -> None:
        self._sessions.pop(event.session_id, None)
