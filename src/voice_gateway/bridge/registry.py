"""Registry mapping `agent_id` to in-process `AgentHandler` instances."""

from __future__ import annotations

from loguru import logger

from voice_gateway.bridge.handler import AgentHandler


class AgentRegistry:
    """In-memory registry for in-process agents."""

    def __init__(self) -> None:
        self._handlers: dict[str, AgentHandler] = {}

    def register(self, handler: AgentHandler) -> None:
        agent_id = getattr(handler, "agent_id", "")
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError(
                "AgentHandler must define a non-empty, non-blank class attribute `agent_id`"
            )
        if agent_id in self._handlers:
            logger.warning(
                f"AgentRegistry: overwriting existing handler for agent_id='{agent_id}' "
                f"({type(self._handlers[agent_id]).__name__} -> {type(handler).__name__})"
            )
        self._handlers[agent_id] = handler

    def unregister(self, agent_id: str) -> None:
        self._handlers.pop(agent_id, None)

    def get(self, agent_id: str) -> AgentHandler | None:
        return self._handlers.get(agent_id)

    def has(self, agent_id: str) -> bool:
        return agent_id in self._handlers

    def list_ids(self) -> list[str]:
        return sorted(self._handlers.keys())
