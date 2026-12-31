"""Core gateway-side agent bridge protocols."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from voice_gateway.contract.events import AgentToGateway, GatewayToAgent


class AgentUnavailable(Exception):
    """Raised when no active agent instance is registered or connected for agent_id."""

    def __init__(self, agent_id: str, reason: str = "Agent is not connected") -> None:
        super().__init__(f"{agent_id}: {reason}")
        self.agent_id = agent_id
        self.reason = reason


@runtime_checkable
class AgentSession(Protocol):
    """A single voice session's bidirectional event channel to an agent."""

    session_id: str
    agent_id: str

    @property
    def is_connected(self) -> bool:
        """True if the underlying agent transport is currently reachable."""
        ...

    async def send(self, event: GatewayToAgent) -> None:
        """Deliver a gateway event to the agent."""
        ...

    def events(self) -> AsyncIterator[AgentToGateway]:
        """Stream events emitted by the agent for this session."""
        ...

    async def wait_reconnected(self, timeout_s: float) -> bool:
        """Wait up to `timeout_s` for a disconnected agent to reconnect and resume."""
        ...

    async def close(self, reason: str = "normal") -> None:
        """Terminate this session channel and release resources."""
        ...


@runtime_checkable
class AgentBridge(Protocol):
    """Bridge abstraction decoupling the gateway from in-process vs WebSocket agents."""

    async def open_session(
        self,
        *,
        agent_id: str,
        session_id: str,
        resumed: bool = False,
        agent_config: dict[str, Any] | None = None,
        checkpoint: dict[str, Any] | None = None,
        owner_id: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> AgentSession:
        """Open a session with the target agent or raise AgentUnavailable."""
        ...

    def has_agent(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> bool:
        """Return True if an agent with `agent_id` is currently available."""
        ...

    def list_agents(
        self,
        *,
        owner_id: str | None = None,
        include_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> list[dict[str, Any]]:
        """Return metadata for currently available agents."""
        ...
