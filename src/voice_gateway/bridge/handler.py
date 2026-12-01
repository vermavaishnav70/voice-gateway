"""Agent-side handler interface shared by InProcessBridge and the WebSocket SDK.

Agent authors implement `AgentHandler` once; the exact same class works:
1. In-process behind `InProcessBridge` (Gates 1-3)
2. Over `wss://` via `AgentClient` SDK (Gate 4+)
3. In local text-only CLI/test mode via `LocalTextHarness` (Gate 4+)
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, ClassVar

from voice_gateway.contract.events import (
    PlaybackFinished,
    SessionEnded,
    SessionStarted,
    TranscriptFinal,
    TranscriptPartial,
    UserInterrupted,
)


@dataclass
class TurnContext:
    """Per-turn execution context passed to `AgentHandler.on_turn`."""

    session_id: str
    turn_id: str
    agent_id: str
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    _checkpoint: dict[str, Any] | None = field(default=None, repr=False)
    _stop_requested: bool = field(default=False, repr=False)

    def set_checkpoint(self, data: dict[str, Any]) -> None:
        """Attach resumable agent state to be persisted on the final `speak` event."""
        self._checkpoint = data

    @property
    def checkpoint(self) -> dict[str, Any] | None:
        return self._checkpoint

    def request_stop_speaking(self) -> None:
        """Withdraw the current reply (causes bridge/SDK to emit `stop_speaking`)."""
        self._stop_requested = True

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested


class AgentHandler(ABC):
    """Abstract base class for pluggable text-based voice agents."""

    agent_id: ClassVar[str]

    async def on_session_started(self, event: SessionStarted) -> None:
        """Called when a new or resumed session starts."""

    async def on_transcript_partial(self, event: TranscriptPartial) -> None:
        """Optional hook for live interim transcripts."""

    @abstractmethod
    def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        """Yield reply text chunks (ideally sentence-by-sentence) for a user turn.

        Check `ctx.cancelled.is_set()` or let `asyncio.CancelledError` unwind when
        the user interrupts mid-turn.
        """
        ...

    async def on_user_interrupted(self, event: UserInterrupted) -> None:
        """Called when the user interrupts playback.

        Update reasoning history to retain only `event.heard_text`.
        """

    async def on_playback_finished(self, event: PlaybackFinished) -> None:
        """Called when the assistant reply for `event.turn_id` finishes playing."""

    async def on_session_ended(self, event: SessionEnded) -> None:
        """Called when the session ends; release any per-session agent state."""
