"""HybridBridge combining WebSocketBridge (priority) and InProcessBridge (fallback)."""

from __future__ import annotations

from typing import Any, Literal

from loguru import logger

from voice_gateway.bridge.base import AgentSession, AgentUnavailable
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.websocket import WebSocketBridge

VALID_BRIDGE_MODES: frozenset[str] = frozenset({"hybrid", "websocket", "inprocess"})
BridgeMode = Literal["hybrid", "websocket", "inprocess"]


class HybridBridge:
    """Routes to connected WebSocket agents first, falling back to in-process agents."""

    def __init__(
        self,
        *,
        ws_bridge: WebSocketBridge,
        inprocess_bridge: InProcessBridge,
        mode: BridgeMode | str = "hybrid",
    ) -> None:
        if mode not in VALID_BRIDGE_MODES:
            raise ValueError(
                f"Invalid bridge mode: {mode!r}. Expected one of {sorted(VALID_BRIDGE_MODES)}"
            )
        self._ws = ws_bridge
        self._inproc = inprocess_bridge
        self._mode: str = mode

    @property
    def mode(self) -> str:
        return self._mode

    def has_agent(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> bool:
        if self._mode == "websocket":
            return self._ws.has_agent(
                agent_id,
                owner_id=owner_id,
                include_global=include_global_ws,
            )
        if self._mode == "inprocess":
            return allow_inprocess and self._inproc.has_agent(agent_id)
        if self._ws.has_agent(agent_id, owner_id=owner_id, include_global=include_global_ws):
            return True
        return allow_inprocess and self._inproc.has_agent(agent_id)

    def list_agents(
        self,
        *,
        owner_id: str | None = None,
        include_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> list[dict[str, Any]]:
        ws_agents_raw = self._ws.list_agents(
            owner_id=owner_id,
            include_global=include_global_ws,
        )
        if self._mode == "websocket":
            return ws_agents_raw
        if self._mode == "inprocess":
            if not include_inprocess:
                return []
            return [{**a, "demo": True} for a in self._inproc.list_agents()]
        inproc_all = (
            [{**a, "demo": True} for a in self._inproc.list_agents()] if include_inprocess else []
        )
        inproc_ids = {a["agent_id"] for a in inproc_all}
        ws_agents = [
            {**a, "has_inprocess_fallback": a["agent_id"] in inproc_ids} for a in ws_agents_raw
        ]
        ws_ids = {a["agent_id"] for a in ws_agents}
        inproc_agents = [a for a in inproc_all if a["agent_id"] not in ws_ids]
        return ws_agents + inproc_agents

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
        if self._mode in ("websocket", "hybrid") and self._ws.has_agent(
            agent_id,
            owner_id=owner_id,
            include_global=include_global_ws,
        ):
            try:
                return await self._ws.open_session(
                    agent_id=agent_id,
                    session_id=session_id,
                    resumed=resumed,
                    agent_config=agent_config,
                    checkpoint=checkpoint,
                    owner_id=owner_id,
                    include_global=include_global_ws,
                )
            except AgentUnavailable as exc:
                if (
                    self._mode == "websocket"
                    or not allow_inprocess
                    or not self._inproc.has_agent(agent_id)
                ):
                    raise
                logger.warning(
                    f"WebSocket agent '{agent_id}' became unavailable during open_session ({exc}); "
                    "falling back to in-process handler"
                )
        if (
            self._mode in ("inprocess", "hybrid")
            and allow_inprocess
            and self._inproc.has_agent(agent_id)
        ):
            return await self._inproc.open_session(
                agent_id=agent_id,
                session_id=session_id,
                resumed=resumed,
                agent_config=agent_config,
                checkpoint=checkpoint,
            )
        raise AgentUnavailable(agent_id, f"No agent available in mode='{self._mode}'")
