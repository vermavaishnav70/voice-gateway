"""Gate 1 Echo agent — repeats the user's turn sentence-by-sentence."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import ClassVar

from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.contract.events import TranscriptFinal


class EchoAgent(AgentHandler):
    agent_id: ClassVar[str] = "echo"

    def __init__(self, *, chunk_delay_s: float = 0.0) -> None:
        self._chunk_delay_s = chunk_delay_s

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        if ctx.cancelled.is_set():
            return
        if self._chunk_delay_s > 0:
            await asyncio.sleep(self._chunk_delay_s)
        if ctx.cancelled.is_set():
            return
        yield f"You said: {event.text}"
