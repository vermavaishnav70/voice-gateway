"""Versioned v1 session event contract.

Every event carries:
- `v`: protocol version (1)
- `type`: event name
- `event_id`: unique id
- `agent_id`: owning agent identifier
- `session_id`: session identifier
- `seq`: strictly monotonic sequence number per (session, direction)
- `timestamp`: UTC timestamp
- `turn_id`: present on all reply/turn-scoped events

Unknown fields are silently ignored (`extra="ignore"`) for forward compatibility.
No domain-specific (e.g. interview) terms appear in event names or core fields.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

PROTOCOL_VERSION = 1


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_event_id() -> str:
    return uuid.uuid4().hex


class Event(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    v: Literal[1] = 1
    type: str
    event_id: str = Field(default_factory=_new_event_id)
    agent_id: str
    session_id: str
    seq: int = Field(ge=1)
    timestamp: datetime = Field(default_factory=_utc_now)


class SessionStarted(Event):
    type: Literal["session.started"] = "session.started"
    resumed: bool = False
    agent_config: dict[str, Any] = Field(default_factory=dict)
    checkpoint: dict[str, Any] | None = None


class TranscriptPartial(Event):
    type: Literal["transcript.partial"] = "transcript.partial"
    text: str


class TranscriptFinal(Event):
    type: Literal["transcript.final"] = "transcript.final"
    turn_id: str
    text: str


class UserInterrupted(Event):
    type: Literal["user.interrupted"] = "user.interrupted"
    turn_id: str
    heard_text: str


class PlaybackFinished(Event):
    type: Literal["playback.finished"] = "playback.finished"
    turn_id: str


class Speak(Event):
    type: Literal["speak"] = "speak"
    turn_id: str
    text: str
    final: bool = False
    checkpoint: dict[str, Any] | None = None


class StopSpeaking(Event):
    type: Literal["stop_speaking"] = "stop_speaking"
    turn_id: str


class ErrorEvent(Event):
    type: Literal["error"] = "error"
    code: str
    message: str
    retryable: bool = False
    turn_id: str | None = None


class SessionEnded(Event):
    type: Literal["session.ended"] = "session.ended"
    reason: str = "normal"


GatewayToAgent = Annotated[
    SessionStarted
    | TranscriptPartial
    | TranscriptFinal
    | UserInterrupted
    | PlaybackFinished
    | ErrorEvent
    | SessionEnded,
    Field(discriminator="type"),
]

AgentToGateway = Annotated[
    Speak | StopSpeaking | ErrorEvent | SessionEnded,
    Field(discriminator="type"),
]

_gateway_event_adapter: TypeAdapter[GatewayToAgent] = TypeAdapter(GatewayToAgent)
_agent_event_adapter: TypeAdapter[AgentToGateway] = TypeAdapter(AgentToGateway)


def parse_gateway_event(data: dict[str, Any] | str | bytes) -> GatewayToAgent:
    if isinstance(data, str | bytes):
        return _gateway_event_adapter.validate_json(data)
    return _gateway_event_adapter.validate_python(data)


def parse_agent_event(data: dict[str, Any] | str | bytes) -> AgentToGateway:
    if isinstance(data, str | bytes):
        return _agent_event_adapter.validate_json(data)
    return _agent_event_adapter.validate_python(data)


class SequenceGenerator:
    """Monotonic per-session, per-direction sequence counter starting at 1."""

    def __init__(self, start: int = 0) -> None:
        self._value = start

    def next(self) -> int:
        self._value += 1
        return self._value

    @property
    def current(self) -> int:
        return self._value
