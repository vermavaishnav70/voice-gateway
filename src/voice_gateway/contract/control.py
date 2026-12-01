"""WebSocket connection-level control messages (handshake and heartbeats)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

SUPPORTED_PROTOCOL_VERSIONS: frozenset[int] = frozenset({1})


def _utc_now() -> datetime:
    return datetime.now(UTC)


class _ControlBase(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    type: str
    timestamp: datetime = Field(default_factory=_utc_now)


class AgentHello(_ControlBase):
    type: Literal["agent.hello"] = "agent.hello"
    agent_id: str
    instance_id: str
    v: int = 1


class AgentReady(_ControlBase):
    type: Literal["agent.ready"] = "agent.ready"
    agent_id: str
    instance_id: str
    v: int = 1
    heartbeat_interval_s: float = 10.0


class AgentRejected(_ControlBase):
    type: Literal["agent.rejected"] = "agent.rejected"
    code: str
    message: str
    supported_versions: list[int] = Field(
        default_factory=lambda: sorted(SUPPORTED_PROTOCOL_VERSIONS)
    )


class HeartbeatPing(_ControlBase):
    type: Literal["heartbeat.ping"] = "heartbeat.ping"
    nonce: str


class HeartbeatPong(_ControlBase):
    type: Literal["heartbeat.pong"] = "heartbeat.pong"
    nonce: str


AgentControlMessage = Annotated[
    AgentHello | AgentReady | AgentRejected | HeartbeatPing | HeartbeatPong,
    Field(discriminator="type"),
]

_control_adapter: TypeAdapter[AgentControlMessage] = TypeAdapter(AgentControlMessage)


def parse_control_message(data: dict[str, Any] | str | bytes) -> AgentControlMessage:
    if isinstance(data, str | bytes):
        return _control_adapter.validate_json(data)
    return _control_adapter.validate_python(data)
