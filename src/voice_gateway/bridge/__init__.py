"""Agent bridge protocols, auth, in-process, WebSocket, and hybrid implementations."""

from voice_gateway.bridge.auth import AgentKeyManager, AgentKeyRecord
from voice_gateway.bridge.base import AgentBridge, AgentSession, AgentUnavailable
from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.bridge.hybrid import HybridBridge
from voice_gateway.bridge.inprocess import InProcessAgentSession, InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.bridge.websocket import WebSocketAgentSession, WebSocketBridge

__all__ = [
    "AgentBridge",
    "AgentHandler",
    "AgentKeyManager",
    "AgentKeyRecord",
    "AgentRegistry",
    "AgentSession",
    "AgentUnavailable",
    "HybridBridge",
    "InProcessAgentSession",
    "InProcessBridge",
    "TurnContext",
    "WebSocketAgentSession",
    "WebSocketBridge",
]
