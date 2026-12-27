"""Real adapter for `/Users/Shared/Multi-Agent-Interview-Panel` over the Voice Gateway SDK.

Talks to the Interview Panel backend's pure-text HTTP/SSE API:
- `POST /api/sessions` (with `voice_mode=false` so all audio stays in Voice Gateway)
- `POST /api/sessions/{panel_session_id}/turn` (SSE token stream, buffered into sentences)
- `GET /api/sessions/{panel_session_id}/scorecard` (spoken summary when complete)

Hardening additions:
- Shared `httpx.AsyncClient` connection pool with explicit connect/read timeouts `< turn_timeout_s`.
- Marks `processed_turn_ids` only after HTTP request succeeds / yields, so retries after
  transient 5xx errors are not silently dropped.
- Sentence boundary splitting requires trailing whitespace (`[.!?]\\s+`) with a buffer cap so
  decimals (`3.5`) aren't split mid-token and unpunctuated streams stay O(N).
- Safe `agent_config` validation (no raw `int(...)` crash), session TTL eviction, and
  `pending_turn_id == event.turn_id` guard on `on_user_interrupted`.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import httpx
from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.contract.events import (
    PlaybackFinished,
    SessionEnded,
    SessionStarted,
    TranscriptFinal,
    UserInterrupted,
)

# Require whitespace after terminal punctuation so decimals ("3." + "5") aren't split mid-token.
_SENTENCE_BOUNDARY_RE = re.compile(r"^(.*?[.!?])\s+", re.DOTALL)

DEFAULT_PANEL_TIMEOUT_S = 12.0  # Strictly below gateway default turn_timeout_s (15.0s)
DEFAULT_PANEL_CONNECT_TIMEOUT_S = 5.0
DEFAULT_SESSION_TTL_S = 3600.0
DEFAULT_MAX_STREAM_BUFFER_CHARS = 512
_MAX_CHECKPOINT_PROCESSED_TURNS = 256
_MAX_IN_MEMORY_HISTORY = 100


class _PanelAgentConfigModel(BaseModel):
    panel_session_id: str | None = None
    job_role: str = Field(default="Software Engineer", min_length=1, max_length=200)
    job_description: str = Field(
        default="Full-stack and distributed systems engineering role.",
        min_length=1,
        max_length=4000,
    )
    difficulty: str = Field(default="medium", min_length=1, max_length=64)
    max_turns: int = Field(default=6, ge=1, le=100)


def _safe_parse_max_turns(value: Any, default: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if parsed < 1 or parsed > 100:
        return default
    return parsed


@dataclass
class _PanelSessionState:
    panel_session_id: str | None = None
    job_role: str = "Software Engineer"
    job_description: str = "Full-stack and distributed systems engineering role."
    difficulty: str = "medium"
    max_turns: int = 9
    processed_turn_ids: set[str] = field(default_factory=set)
    heard_history: list[dict[str, str]] = field(default_factory=list)
    pending_turn_id: str | None = None
    pending_text: str = ""
    last_activity_at: float = 0.0

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "panel_session_id": self.panel_session_id,
            "job_role": self.job_role,
            "job_description": self.job_description,
            "difficulty": self.difficulty,
            "max_turns": self.max_turns,
            "processed_turn_ids": sorted(self.processed_turn_ids)[
                -_MAX_CHECKPOINT_PROCESSED_TURNS:
            ],
            "heard_history": list(self.heard_history[-40:]),
        }

    @classmethod
    def from_checkpoint(cls, data: dict[str, Any] | None) -> _PanelSessionState:
        if not data or not isinstance(data, dict):
            return cls()
        raw_sid = data.get("panel_session_id")
        raw_processed = data.get("processed_turn_ids")
        raw_history = data.get("heard_history")
        return cls(
            panel_session_id=str(raw_sid) if isinstance(raw_sid, str) and raw_sid else None,
            job_role=str(data.get("job_role") or "Software Engineer"),
            job_description=str(
                data.get("job_description")
                or "Full-stack and distributed systems engineering role."
            ),
            difficulty=str(data.get("difficulty") or "medium"),
            max_turns=_safe_parse_max_turns(data.get("max_turns"), 9),
            processed_turn_ids=(
                {str(x) for x in raw_processed}
                if isinstance(raw_processed, list | set | tuple)
                else set()
            ),
            heard_history=(
                list(raw_history)[-_MAX_IN_MEMORY_HISTORY:] if isinstance(raw_history, list) else []
            ),
        )


def _extract_buffered_sentences(
    buffer: str,
    *,
    max_buffer_chars: int,
) -> tuple[list[str], str]:
    """Drain complete whitespace-terminated sentences (and enforce max buffer length)."""
    sentences: list[str] = []
    while True:
        m = _SENTENCE_BOUNDARY_RE.match(buffer)
        if not m:
            break
        sentence = m.group(1).strip()
        buffer = buffer[m.end() :]
        if sentence:
            sentences.append(sentence)

    while len(buffer) >= max_buffer_chars:
        split_at = buffer.rfind(" ", 0, max_buffer_chars)
        if split_at <= 0:
            split_at = max_buffer_chars
        chunk = buffer[:split_at].strip()
        buffer = buffer[split_at:].lstrip()
        if chunk:
            sentences.append(chunk)

    return sentences, buffer


class MultiAgentInterviewPanelAdapter(AgentHandler):
    """Bridges the existing Multi-Agent-Interview-Panel backend onto Voice Gateway."""

    agent_id: ClassVar[str] = "interview"

    def __init__(
        self,
        *,
        panel_base_url: str = "http://127.0.0.1:8000",
        default_job_role: str = "Software Engineer",
        default_job_description: str = (
            "Design, build, and operate scalable backend services and APIs."
        ),
        default_difficulty: str = "medium",
        default_max_turns: int = 6,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float = DEFAULT_PANEL_TIMEOUT_S,
        connect_timeout_s: float = DEFAULT_PANEL_CONNECT_TIMEOUT_S,
        session_ttl_s: float = DEFAULT_SESSION_TTL_S,
        max_buffer_chars: int = DEFAULT_MAX_STREAM_BUFFER_CHARS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._base_url = panel_base_url.rstrip("/")
        self._default_job_role = default_job_role
        self._default_job_description = default_job_description
        self._default_difficulty = default_difficulty
        self._default_max_turns = default_max_turns
        self._external_client = http_client
        self._shared_client: httpx.AsyncClient | None = None
        self._timeout_s = max(0.5, timeout_s)
        self._connect_timeout_s = max(0.2, min(connect_timeout_s, self._timeout_s))
        self._session_ttl_s = max(0.0, session_ttl_s)
        self._max_buffer_chars = max(64, max_buffer_chars)
        self._clock = clock or time.monotonic
        self._sessions: dict[str, _PanelSessionState] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._shared_client is None or self._shared_client.is_closed:
            timeout = httpx.Timeout(
                connect=self._connect_timeout_s,
                read=self._timeout_s,
                write=self._connect_timeout_s,
                pool=self._connect_timeout_s,
            )
            self._shared_client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=timeout,
            )
        return self._shared_client

    async def aclose(self) -> None:
        """Close the shared internal HTTP client (leaves external injected clients untouched)."""
        if self._shared_client is not None and not self._shared_client.is_closed:
            await self._shared_client.aclose()
        self._shared_client = None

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

    def _validate_agent_config(self, raw_cfg: dict[str, Any]) -> _PanelAgentConfigModel:
        merged: dict[str, Any] = {
            "panel_session_id": raw_cfg.get("panel_session_id"),
            "job_role": raw_cfg.get("job_role", self._default_job_role),
            "job_description": raw_cfg.get("job_description", self._default_job_description),
            "difficulty": raw_cfg.get("difficulty", self._default_difficulty),
            "max_turns": raw_cfg.get("max_turns", self._default_max_turns),
        }
        try:
            return _PanelAgentConfigModel.model_validate(merged)
        except ValidationError as exc:
            logger.warning(
                f"Invalid interview panel agent_config; sanitizing to safe defaults: {exc}"
            )
            raw_sid = raw_cfg.get("panel_session_id")
            return _PanelAgentConfigModel(
                panel_session_id=raw_sid if isinstance(raw_sid, str) and raw_sid.strip() else None,
                job_role=(
                    raw_cfg["job_role"].strip()[:200]
                    if isinstance(raw_cfg.get("job_role"), str) and raw_cfg["job_role"].strip()
                    else self._default_job_role
                ),
                job_description=(
                    raw_cfg["job_description"].strip()[:4000]
                    if isinstance(raw_cfg.get("job_description"), str)
                    and raw_cfg["job_description"].strip()
                    else self._default_job_description
                ),
                difficulty=(
                    raw_cfg["difficulty"].strip()[:64]
                    if isinstance(raw_cfg.get("difficulty"), str) and raw_cfg["difficulty"].strip()
                    else self._default_difficulty
                ),
                max_turns=_safe_parse_max_turns(raw_cfg.get("max_turns"), self._default_max_turns),
            )

    async def _ensure_panel_session(self, state: _PanelSessionState) -> str:
        if state.panel_session_id:
            return state.panel_session_id
        client = self._get_client()
        resp = await client.post(
            "/api/sessions",
            data={
                "job_role": state.job_role,
                "job_description": state.job_description,
                "difficulty": state.difficulty,
                "voice_mode": "false",
                "max_turns": str(state.max_turns),
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        state.panel_session_id = str(payload["session_id"])
        return state.panel_session_id

    async def on_session_started(self, event: SessionStarted) -> None:
        self.evict_expired_sessions()
        if event.resumed and event.checkpoint:
            state = _PanelSessionState.from_checkpoint(event.checkpoint)
        else:
            validated = self._validate_agent_config(event.agent_config or {})
            state = _PanelSessionState(
                panel_session_id=validated.panel_session_id,
                job_role=validated.job_role,
                job_description=validated.job_description,
                difficulty=validated.difficulty,
                max_turns=validated.max_turns,
            )
        state.last_activity_at = self._clock()
        self._sessions[event.session_id] = state

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        self.evict_expired_sessions()
        state = self._sessions.setdefault(ctx.session_id, _PanelSessionState())
        state.last_activity_at = self._clock()
        if event.turn_id in state.processed_turn_ids:
            logger.warning(f"Skipping duplicate turn_id={event.turn_id} on interview adapter")
            return

        state.pending_turn_id = event.turn_id
        state.pending_text = ""

        panel_sid = await self._ensure_panel_session(state)
        client = self._get_client()
        buffer = ""
        spoken_parts: list[str] = []
        completed_scorecard = False
        turn_acknowledged = False

        async with client.stream(
            "POST",
            f"/api/sessions/{panel_sid}/turn",
            json={
                "content": event.text,
                "transcribed_text": event.text,
                "idempotency_key": event.turn_id,
            },
        ) as resp:
            resp.raise_for_status()
            state.heard_history.append(
                {"role": "user", "text": event.text, "turn_id": event.turn_id}
            )
            if len(state.heard_history) > _MAX_IN_MEMORY_HISTORY:
                del state.heard_history[:-_MAX_IN_MEMORY_HISTORY]

            async for line in resp.aiter_lines():
                if ctx.cancelled.is_set():
                    return
                if not line.startswith("data:"):
                    continue
                raw = line[len("data:") :].strip()
                if not raw:
                    continue
                try:
                    evt = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                evt_type = evt.get("type")
                if evt_type == "token":
                    buffer += str(evt.get("content", ""))
                    sentences, buffer = _extract_buffered_sentences(
                        buffer, max_buffer_chars=self._max_buffer_chars
                    )
                    for sentence in sentences:
                        if not turn_acknowledged:
                            state.processed_turn_ids.add(event.turn_id)
                            turn_acknowledged = True
                        spoken_parts.append(sentence)
                        state.pending_text = " ".join(spoken_parts)
                        yield sentence
                elif evt_type == "session_complete":
                    completed_scorecard = True
                    state.processed_turn_ids.add(event.turn_id)
                    turn_acknowledged = True
                elif evt_type == "error":
                    raise RuntimeError(str(evt.get("message", "Interview panel error")))

        if buffer.strip() and not ctx.cancelled.is_set():
            if not turn_acknowledged:
                state.processed_turn_ids.add(event.turn_id)
                turn_acknowledged = True
            tail = buffer.strip()
            spoken_parts.append(tail)
            state.pending_text = " ".join(spoken_parts)
            yield tail

        if not turn_acknowledged and not ctx.cancelled.is_set():
            state.processed_turn_ids.add(event.turn_id)

        if completed_scorecard and not ctx.cancelled.is_set():
            sc_resp = await client.get(f"/api/sessions/{panel_sid}/scorecard")
            if sc_resp.status_code == 200:
                sc = sc_resp.json()
                summary = (
                    f"The interview is complete. Your final score is "
                    f"{sc.get('final_score', 0)} out of 100, with a recommendation of "
                    f"{sc.get('hire_recommendation', 'borderline')}. "
                    f"{sc.get('summary', '')}"
                ).strip()
                spoken_parts.append(summary)
                state.pending_text = " ".join(spoken_parts)
                yield summary

        ctx.set_checkpoint(state.to_checkpoint())

    async def on_user_interrupted(self, event: UserInterrupted) -> None:
        state = self._sessions.get(event.session_id)
        if state is None:
            return
        state.last_activity_at = self._clock()
        if event.heard_text.strip():
            state.heard_history.append(
                {
                    "role": "assistant",
                    "text": event.heard_text.strip(),
                    "turn_id": event.turn_id,
                    "interrupted": "true",
                }
            )
            if len(state.heard_history) > _MAX_IN_MEMORY_HISTORY:
                del state.heard_history[:-_MAX_IN_MEMORY_HISTORY]
        if state.pending_turn_id == event.turn_id:
            state.pending_turn_id = None
            state.pending_text = ""

    async def on_playback_finished(self, event: PlaybackFinished) -> None:
        state = self._sessions.get(event.session_id)
        if state is None:
            return
        state.last_activity_at = self._clock()
        if state.pending_turn_id == event.turn_id:
            if state.pending_text:
                state.heard_history.append(
                    {
                        "role": "assistant",
                        "text": state.pending_text,
                        "turn_id": event.turn_id,
                    }
                )
                if len(state.heard_history) > _MAX_IN_MEMORY_HISTORY:
                    del state.heard_history[:-_MAX_IN_MEMORY_HISTORY]
            state.pending_turn_id = None
            state.pending_text = ""

    async def on_session_ended(self, event: SessionEnded) -> None:
        self._sessions.pop(event.session_id, None)
