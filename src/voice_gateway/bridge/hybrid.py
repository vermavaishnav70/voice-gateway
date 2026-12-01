"""HybridBridge combining WebSocketBridge (priority) and InProcessBridge (fallback)."""

from __future__ import annotations

from typing import Any

from voice_gateway.bridge.base import AgentSession, AgentUnavailable
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.websocket import WebSocketBridge


class HybridBridge:
    """Routes to connected WebSocket agents first, falling back to in-process agents."""

    def __init__(
        self,
        *,
        ws_bridge: WebSocketBridge,
        inprocess_bridge: InProcessBridge,
        mode: str = "hybrid",
    ) -> None:
        self._ws = ws_bridge
        self._inproc = inprocess_bridge
        self._mode = mode

    def has_agent(self, agent_id: str) -> bool:
        if self._mode == "websocket":
            return self._ws.has_agent(agent_id)
        if self._mode == "inprocess":
            return self._inproc.has_agent(agent_id)
        return self._ws.has_agent(agent_id) or self._inproc.has_agent(agent_id)

    def list_agents(self) -> list[dict[str, Any]]:
        if self._mode == "websocket":
            return self._ws.list_agents()
        if self._mode == "inprocess":
            return self._inproc.list_agents()
        ws_agents = self._ws.list_agents()
        ws_ids = {a["agent_id"] for a in ws_agents}
        inproc_agents = [a for a in self._inproc.list_agents() if a["agent_id"] not in ws_ids]
        return ws_agents + inproc_agents

    async def open_session(
        self,
        *,
        agent_id: str,
        session_id: str,
        resumed: bool = False,
        agent_config: dict[str, Any] | None = None,
        checkpoint: dict[str, Any] | None = None,
    ) -> AgentSession:
        if self._mode in ("websocket", "hybrid") and self._ws.has_agent(agent_id):
            return await self._ws.open_session(
                agent_id=agent_id,
                session_id=session_id,
                resumed=resumed,
                agent_config=agent_config,
                checkpoint=checkpoint,
            )
        if self._mode in ("inprocess", "hybrid") and self._inproc.has_agent(agent_id):
            return await self._inproc.open_session(
                agent_id=agent_id,
                session_id=session_id,
                resumed=resumed,
                agent_config=agent_config,
                checkpoint=checkpoint,
            )
        raise AgentUnavailable(agent_id, f"No agent available in mode='{self._mode}'")
