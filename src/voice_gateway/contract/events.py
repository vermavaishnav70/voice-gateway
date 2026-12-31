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

# Pydantic discriminated unions narrow `type: str` on `Event` to `Literal[...]`.
# pyright: reportIncompatibleVariableOverride=false

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

PROTOCOL_VERSION = 1

MAX_ID_LENGTH = 128
MAX_TEXT_LENGTH = 32_768
MAX_MESSAGE_LENGTH = 4_096
MAX_REASON_LENGTH = 128
MAX_DICT_JSON_BYTES = 65_536

# Error codes that only the gateway itself may synthesize internally.
RESERVED_GATEWAY_ERROR_CODES: frozenset[str] = frozenset({"agent_disconnected"})


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_event_id() -> str:
    return uuid.uuid4().hex


def _check_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Identifier must not be blank")
    return value


def _check_dict_json_size(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    try:
        encoded = json.dumps(value, separators=(",", ":"), default=str).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Payload is not JSON-serializable: {exc}") from exc
    if len(encoded) > MAX_DICT_JSON_BYTES:
        raise ValueError(
            f"Serialized dict payload size ({len(encoded)} bytes) exceeds "
            f"limit ({MAX_DICT_JSON_BYTES} bytes)"
        )
    return value


class Event(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    v: Literal[1] = 1
    type: str = Field(min_length=1, max_length=64)
    event_id: str = Field(default_factory=_new_event_id, min_length=1, max_length=MAX_ID_LENGTH)
    agent_id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    session_id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    seq: int = Field(ge=1)
    timestamp: datetime = Field(default_factory=_utc_now)

    @field_validator("event_id", "agent_id", "session_id")
    @classmethod
    def _validate_ids(cls, value: str) -> str:
        return _check_non_blank(value)


class SessionStarted(Event):
    type: Literal["session.started"] = "session.started"
    resumed: bool = False
    agent_config: dict[str, Any] = Field(default_factory=dict)
    checkpoint: dict[str, Any] | None = None

    @field_validator("agent_config")
    @classmethod
    def _validate_agent_config_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        checked = _check_dict_json_size(value)
        assert checked is not None
        return checked

    @field_validator("checkpoint")
    @classmethod
    def _validate_checkpoint_size(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return _check_dict_json_size(value)


class TranscriptPartial(Event):
    type: Literal["transcript.partial"] = "transcript.partial"
    text: str = Field(max_length=MAX_TEXT_LENGTH)


class TranscriptFinal(Event):
    type: Literal["transcript.final"] = "transcript.final"
    turn_id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    text: str = Field(max_length=MAX_TEXT_LENGTH)

    @field_validator("turn_id")
    @classmethod
    def _validate_turn_id(cls, value: str) -> str:
        return _check_non_blank(value)


class UserInterrupted(Event):
    type: Literal["user.interrupted"] = "user.interrupted"
    turn_id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    heard_text: str = Field(max_length=MAX_TEXT_LENGTH)

    @field_validator("turn_id")
    @classmethod
    def _validate_turn_id(cls, value: str) -> str:
        return _check_non_blank(value)


class PlaybackFinished(Event):
    type: Literal["playback.finished"] = "playback.finished"
    turn_id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)

    @field_validator("turn_id")
    @classmethod
    def _validate_turn_id(cls, value: str) -> str:
        return _check_non_blank(value)


class Speak(Event):
    type: Literal["speak"] = "speak"
    turn_id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    text: str = Field(max_length=MAX_TEXT_LENGTH)
    final: bool = False
    checkpoint: dict[str, Any] | None = None

    @field_validator("turn_id")
    @classmethod
    def _validate_turn_id(cls, value: str) -> str:
        return _check_non_blank(value)

    @field_validator("checkpoint")
    @classmethod
    def _validate_checkpoint_size(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return _check_dict_json_size(value)


class StopSpeaking(Event):
    type: Literal["stop_speaking"] = "stop_speaking"
    turn_id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)

    @field_validator("turn_id")
    @classmethod
    def _validate_turn_id(cls, value: str) -> str:
        return _check_non_blank(value)


class ErrorEvent(Event):
    type: Literal["error"] = "error"
    code: str = Field(min_length=1, max_length=64)
    message: str = Field(max_length=MAX_MESSAGE_LENGTH)
    retryable: bool = False
    turn_id: str | None = Field(default=None, min_length=1, max_length=MAX_ID_LENGTH)

    @field_validator("code")
    @classmethod
    def _validate_code(cls, value: str) -> str:
        return _check_non_blank(value)

    @field_validator("turn_id")
    @classmethod
    def _validate_optional_turn_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _check_non_blank(value)


class SessionEnded(Event):
    type: Literal["session.ended"] = "session.ended"
    reason: str = Field(default="normal", min_length=1, max_length=MAX_REASON_LENGTH)

    @field_validator("reason")
    @classmethod
    def _validate_reason(cls, value: str) -> str:
        return _check_non_blank(value)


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

    def advance_to(self, value: int) -> None:
        if value > self._value:
            self._value = value

    @property
    def current(self) -> int:
        return self._value
