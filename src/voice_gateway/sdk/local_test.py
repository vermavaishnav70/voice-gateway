"""Local text-only test harness & CLI for checking any `AgentHandler` without audio."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import Any

from voice_gateway.bridge.handler import AgentHandler
from voice_gateway.bridge.inprocess import InProcessAgentSession
from voice_gateway.contract.events import (
    ErrorEvent,
    PlaybackFinished,
    SequenceGenerator,
    SessionEnded,
    SessionStarted,
    Speak,
    StopSpeaking,
    TranscriptFinal,
    UserInterrupted,
)


@dataclass
class TurnResult:
    turn_id: str
    chunks: list[str]
    checkpoint: dict[str, Any] | None
    stopped: bool = False

    @property
    def full_text(self) -> str:
        return " ".join(c.strip() for c in self.chunks if c.strip())


class LocalTextHarness:
    """Drives an `AgentHandler` through the v1 event contract locally with no audio."""

    def __init__(
        self,
        handler: AgentHandler,
        *,
        session_id: str | None = None,
        agent_config: dict[str, Any] | None = None,
    ) -> None:
        self._handler = handler
        self.session_id = session_id or f"local-{uuid.uuid4().hex[:8]}"
        self._agent_config = agent_config or {}
        self._seq = SequenceGenerator()
        self._session = InProcessAgentSession(handler=handler, session_id=self.session_id)
        self._started = False

    async def start(
        self,
        *,
        resumed: bool = False,
        checkpoint: dict[str, Any] | None = None,
    ) -> None:
        if self._started:
            return
        self._started = True
        await self._session.send(
            SessionStarted(
                agent_id=self._handler.agent_id,
                session_id=self.session_id,
                seq=self._seq.next(),
                resumed=resumed,
                agent_config=self._agent_config,
                checkpoint=checkpoint,
            )
        )

    async def say(
        self,
        text: str,
        *,
        auto_playback_finished: bool = True,
        timeout_s: float = 30.0,
    ) -> TurnResult:
        if not self._started:
            await self.start()
        turn_id = f"turn-{uuid.uuid4().hex[:10]}"
        await self._session.send(
            TranscriptFinal(
                agent_id=self._handler.agent_id,
                session_id=self.session_id,
                seq=self._seq.next(),
                turn_id=turn_id,
                text=text,
            )
        )
        chunks: list[str] = []
        checkpoint: dict[str, Any] | None = None
        stopped = False

        async def _collect() -> None:
            nonlocal checkpoint, stopped
            async for ev in self._session.events():
                if isinstance(ev, ErrorEvent):
                    if ev.turn_id is None or ev.turn_id == turn_id:
                        raise RuntimeError(f"Agent error ({ev.code}): {ev.message}")
                    continue
                if isinstance(ev, StopSpeaking) and ev.turn_id == turn_id:
                    stopped = True
                    break
                if isinstance(ev, Speak) and ev.turn_id == turn_id:
                    if ev.text:
                        chunks.append(ev.text)
                    if ev.checkpoint is not None:
                        checkpoint = ev.checkpoint
                    if ev.final:
                        break
                if isinstance(ev, SessionEnded):
                    break

        await asyncio.wait_for(_collect(), timeout=timeout_s)

        if auto_playback_finished and not stopped:
            await self._session.send(
                PlaybackFinished(
                    agent_id=self._handler.agent_id,
                    session_id=self.session_id,
                    seq=self._seq.next(),
                    turn_id=turn_id,
                )
            )
        return TurnResult(turn_id=turn_id, chunks=chunks, checkpoint=checkpoint, stopped=stopped)

    async def interrupt(self, turn_id: str, heard_text: str) -> None:
        await self._session.send(
            UserInterrupted(
                agent_id=self._handler.agent_id,
                session_id=self.session_id,
                seq=self._seq.next(),
                turn_id=turn_id,
                heard_text=heard_text,
            )
        )

    async def close(self, reason: str = "local_exit") -> None:
        await self._session.send(
            SessionEnded(
                agent_id=self._handler.agent_id,
                session_id=self.session_id,
                seq=self._seq.next(),
                reason=reason,
            )
        )
        await self._session.close(reason)


async def run_local_cli(handler: AgentHandler) -> None:
    """Interactive terminal loop for testing any `AgentHandler` by typing (no audio)."""
    harness = LocalTextHarness(handler)
    await harness.start()
    print(f"[local test mode] agent_id={handler.agent_id} session_id={harness.session_id}")
    print("Type a message and press Enter. Type '/quit' to exit.\n")
    loop = asyncio.get_running_loop()
    try:
        while True:
            try:
                user_input = await loop.run_in_executor(None, input, "you> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input in ("/quit", "/exit"):
                break
            res = await harness.say(user_input)
            print(f"{handler.agent_id}> {res.full_text}\n")
    finally:
        await harness.close()
