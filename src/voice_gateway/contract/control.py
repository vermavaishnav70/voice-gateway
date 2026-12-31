"""WebSocket connection-level control messages (handshake and heartbeats)."""

# Pydantic discriminated unions narrow `type: str` on `_ControlBase` to `Literal[...]`.
# pyright: reportIncompatibleVariableOverride=false

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

SUPPORTED_PROTOCOL_VERSIONS: frozenset[int] = frozenset({1})

MAX_CONTROL_ID_LENGTH = 128
MAX_NONCE_LENGTH = 128
MAX_CONTROL_MESSAGE_LENGTH = 4_096


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _check_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Field must not be blank")
    return value


class _ControlBase(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    type: str = Field(min_length=1, max_length=64)
    timestamp: datetime = Field(default_factory=_utc_now)


class AgentHello(_ControlBase):
    type: Literal["agent.hello"] = "agent.hello"
    agent_id: str = Field(min_length=1, max_length=MAX_CONTROL_ID_LENGTH)
    instance_id: str = Field(min_length=1, max_length=MAX_CONTROL_ID_LENGTH)
    v: int = Field(default=1, ge=1)

    @field_validator("agent_id", "instance_id")
    @classmethod
    def _validate_ids(cls, value: str) -> str:
        return _check_non_blank(value)


class AgentReady(_ControlBase):
    type: Literal["agent.ready"] = "agent.ready"
    agent_id: str = Field(min_length=1, max_length=MAX_CONTROL_ID_LENGTH)
    instance_id: str = Field(min_length=1, max_length=MAX_CONTROL_ID_LENGTH)
    v: int = Field(default=1, ge=1)
    heartbeat_interval_s: float = Field(default=10.0, gt=0, allow_inf_nan=False)

    @field_validator("agent_id", "instance_id")
    @classmethod
    def _validate_ids(cls, value: str) -> str:
        return _check_non_blank(value)


class AgentRejected(_ControlBase):
    type: Literal["agent.rejected"] = "agent.rejected"
    code: str = Field(min_length=1, max_length=64)
    message: str = Field(max_length=MAX_CONTROL_MESSAGE_LENGTH)
    supported_versions: list[int] = Field(
        default_factory=lambda: sorted(SUPPORTED_PROTOCOL_VERSIONS)
    )

    @field_validator("code")
    @classmethod
    def _validate_code(cls, value: str) -> str:
        return _check_non_blank(value)


class HeartbeatPing(_ControlBase):
    type: Literal["heartbeat.ping"] = "heartbeat.ping"
    nonce: str = Field(min_length=1, max_length=MAX_NONCE_LENGTH)

    @field_validator("nonce")
    @classmethod
    def _validate_nonce(cls, value: str) -> str:
        return _check_non_blank(value)


class HeartbeatPong(_ControlBase):
    type: Literal["heartbeat.pong"] = "heartbeat.pong"
    nonce: str = Field(min_length=1, max_length=MAX_NONCE_LENGTH)

    @field_validator("nonce")
    @classmethod
    def _validate_nonce(cls, value: str) -> str:
        return _check_non_blank(value)


AgentControlMessage = Annotated[
    AgentHello | AgentReady | AgentRejected | HeartbeatPing | HeartbeatPong,
    Field(discriminator="type"),
]

_control_adapter: TypeAdapter[AgentControlMessage] = TypeAdapter(AgentControlMessage)


def parse_control_message(data: dict[str, Any] | str | bytes) -> AgentControlMessage:
    if isinstance(data, str | bytes):
        return _control_adapter.validate_json(data)
    return _control_adapter.validate_python(data)
