"""Real adapter for `/Users/Shared/Multi-Agent-Interview-Panel` over the Voice Gateway SDK.

Talks to the Interview Panel backend's pure-text HTTP/SSE API:
- `POST /api/sessions` (with `voice_mode=false` so all audio stays in Voice Gateway)
- `POST /api/sessions/{panel_session_id}/turn` (SSE token stream, buffered into sentences)
- `GET /api/sessions/{panel_session_id}/scorecard` (spoken summary when complete)

Run standalone over the WebSocket SDK via:
  uv run python scripts/run_agent.py interview-panel --panel-url http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, ClassVar

import httpx
from loguru import logger

from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.contract.events import (
    PlaybackFinished,
    SessionEnded,
    SessionStarted,
    TranscriptFinal,
    UserInterrupted,
)

_SENTENCE_BOUNDARY_RE = re.compile(r"^(.*?[.!?])(?:\s+|$)", re.DOTALL)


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

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "panel_session_id": self.panel_session_id,
            "job_role": self.job_role,
            "job_description": self.job_description,
            "difficulty": self.difficulty,
            "max_turns": self.max_turns,
            "processed_turn_ids": sorted(self.processed_turn_ids),
            "heard_history": list(self.heard_history[-40:]),
        }

    @classmethod
    def from_checkpoint(cls, data: dict[str, Any] | None) -> _PanelSessionState:
        if not data:
            return cls()
        return cls(
            panel_session_id=data.get("panel_session_id"),
            job_role=str(data.get("job_role", "Software Engineer")),
            job_description=str(
                data.get("job_description", "Full-stack and distributed systems engineering role.")
            ),
            difficulty=str(data.get("difficulty", "medium")),
            max_turns=int(data.get("max_turns", 9)),
            processed_turn_ids=set(data.get("processed_turn_ids", [])),
            heard_history=list(data.get("heard_history", [])),
        )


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
        timeout_s: float = 30.0,
    ) -> None:
        self._base_url = panel_base_url.rstrip("/")
        self._default_job_role = default_job_role
        self._default_job_description = default_job_description
        self._default_difficulty = default_difficulty
        self._default_max_turns = default_max_turns
        self._external_client = http_client
        self._timeout_s = timeout_s
        self._sessions: dict[str, _PanelSessionState] = {}

    def _get_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._external_client is not None:
            return self._external_client, False
        return httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout_s), True

    async def _ensure_panel_session(self, state: _PanelSessionState) -> str:
        if state.panel_session_id:
            return state.panel_session_id
        client, should_close = self._get_client()
        try:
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
        finally:
            if should_close:
                await client.aclose()

    async def on_session_started(self, event: SessionStarted) -> None:
        if event.resumed and event.checkpoint:
            state = _PanelSessionState.from_checkpoint(event.checkpoint)
        else:
            cfg = event.agent_config or {}
            state = _PanelSessionState(
                panel_session_id=cfg.get("panel_session_id"),
                job_role=str(cfg.get("job_role", self._default_job_role)),
                job_description=str(cfg.get("job_description", self._default_job_description)),
                difficulty=str(cfg.get("difficulty", self._default_difficulty)),
                max_turns=int(cfg.get("max_turns", self._default_max_turns)),
            )
        self._sessions[event.session_id] = state

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        state = self._sessions.setdefault(ctx.session_id, _PanelSessionState())
        if event.turn_id in state.processed_turn_ids:
            logger.warning(f"Skipping duplicate turn_id={event.turn_id} on interview adapter")
            return
        state.processed_turn_ids.add(event.turn_id)
        state.heard_history.append({"role": "user", "text": event.text, "turn_id": event.turn_id})
        state.pending_turn_id = event.turn_id
        state.pending_text = ""

        panel_sid = await self._ensure_panel_session(state)
        client, should_close = self._get_client()
        buffer = ""
        spoken_parts: list[str] = []
        completed_scorecard = False

        try:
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
                        while True:
                            m = _SENTENCE_BOUNDARY_RE.match(buffer)
                            if not m:
                                break
                            sentence = m.group(1).strip()
                            buffer = buffer[m.end() :]
                            if sentence:
                                spoken_parts.append(sentence)
                                state.pending_text = " ".join(spoken_parts)
                                yield sentence
                    elif evt_type == "session_complete":
                        completed_scorecard = True
                    elif evt_type == "error":
                        raise RuntimeError(str(evt.get("message", "Interview panel error")))

            if buffer.strip() and not ctx.cancelled.is_set():
                tail = buffer.strip()
                spoken_parts.append(tail)
                state.pending_text = " ".join(spoken_parts)
                yield tail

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
        finally:
            if should_close:
                await client.aclose()

    async def on_user_interrupted(self, event: UserInterrupted) -> None:
        state = self._sessions.get(event.session_id)
        if state is None:
            return
        if event.heard_text.strip():
            state.heard_history.append(
                {
                    "role": "assistant",
                    "text": event.heard_text.strip(),
                    "turn_id": event.turn_id,
                    "interrupted": "true",
                }
            )
        state.pending_turn_id = None
        state.pending_text = ""

    async def on_playback_finished(self, event: PlaybackFinished) -> None:
        state = self._sessions.get(event.session_id)
        if state is None:
            return
        if state.pending_turn_id == event.turn_id and state.pending_text:
            state.heard_history.append(
                {
                    "role": "assistant",
                    "text": state.pending_text,
                    "turn_id": event.turn_id,
                }
            )
        state.pending_turn_id = None
        state.pending_text = ""

    async def on_session_ended(self, event: SessionEnded) -> None:
        self._sessions.pop(event.session_id, None)
