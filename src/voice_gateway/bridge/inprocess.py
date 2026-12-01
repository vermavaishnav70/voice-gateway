"""In-process AgentBridge implementation (Gates 1-3, also fallback in HybridBridge)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

from loguru import logger

from voice_gateway.bridge.base import AgentUnavailable
from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.contract.events import (
    AgentToGateway,
    ErrorEvent,
    GatewayToAgent,
    PlaybackFinished,
    SequenceGenerator,
    SessionEnded,
    SessionStarted,
    Speak,
    StopSpeaking,
    TranscriptFinal,
    TranscriptPartial,
    UserInterrupted,
)


class InProcessAgentSession:
    """Runs an `AgentHandler` in-process over the exact v1 typed event contract."""

    def __init__(
        self,
        *,
        handler: AgentHandler,
        session_id: str,
        queue_maxsize: int = 64,
    ) -> None:
        self._handler = handler
        self.agent_id = handler.agent_id
        self.session_id = session_id
        self._out_queue: asyncio.Queue[AgentToGateway | None] = asyncio.Queue(maxsize=queue_maxsize)
        self._seq = SequenceGenerator()
        self._active_turn_id: str | None = None
        self._active_turn_ctx: TurnContext | None = None
        self._active_turn_task: asyncio.Task[None] | None = None
        self._cancelled_turns: set[str] = set()
        self._closed = False

    @property
    def is_connected(self) -> bool:
        return not self._closed

    async def wait_reconnected(self, timeout_s: float) -> bool:
        return self.is_connected

    async def _emit(self, event: AgentToGateway) -> None:
        if self._closed:
            return
        if isinstance(event, Speak) and event.turn_id in self._cancelled_turns:
            return
        try:
            self._out_queue.put_nowait(event)
        except asyncio.QueueFull:
            # Bounded queue: drop oldest non-terminal item to preserve backpressure safety
            logger.warning(
                f"InProcessAgentSession({self.session_id}): queue full, applying backpressure"
            )
            await self._out_queue.put(event)

    async def _cancel_active_turn(self, turn_id: str) -> None:
        self._cancelled_turns.add(turn_id)
        if self._active_turn_id == turn_id:
            if self._active_turn_ctx is not None:
                self._active_turn_ctx.cancelled.set()
            task = self._active_turn_task
            self._active_turn_task = None
            self._active_turn_ctx = None
            self._active_turn_id = None
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def _run_turn(self, ctx: TurnContext, event: TranscriptFinal) -> None:
        turn_id = event.turn_id
        emitted_any = False
        try:
            async for chunk in self._handler.on_turn(ctx, event):
                if ctx.cancelled.is_set() or turn_id in self._cancelled_turns:
                    return
                if ctx.stop_requested:
                    await self._emit(
                        StopSpeaking(
                            agent_id=self.agent_id,
                            session_id=self.session_id,
                            seq=self._seq.next(),
                            turn_id=turn_id,
                        )
                    )
                    return
                if not chunk:
                    continue
                # Stream every chunk immediately (zero lookahead delay for TTS!)
                await self._emit(
                    Speak(
                        agent_id=self.agent_id,
                        session_id=self.session_id,
                        seq=self._seq.next(),
                        turn_id=turn_id,
                        text=chunk,
                        final=False,
                    )
                )
                emitted_any = True

            if ctx.cancelled.is_set() or turn_id in self._cancelled_turns:
                return
            if ctx.stop_requested:
                await self._emit(
                    StopSpeaking(
                        agent_id=self.agent_id,
                        session_id=self.session_id,
                        seq=self._seq.next(),
                        turn_id=turn_id,
                    )
                )
                return

            if emitted_any or ctx.checkpoint is not None:
                await self._emit(
                    Speak(
                        agent_id=self.agent_id,
                        session_id=self.session_id,
                        seq=self._seq.next(),
                        turn_id=turn_id,
                        text="",
                        final=True,
                        checkpoint=ctx.checkpoint,
                    )
                )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception(f"Agent {self.agent_id} failed on turn {turn_id}: {exc}")
            await self._emit(
                ErrorEvent(
                    agent_id=self.agent_id,
                    session_id=self.session_id,
                    seq=self._seq.next(),
                    code="agent_turn_error",
                    message=str(exc),
                    retryable=True,
                    turn_id=turn_id,
                )
            )
        finally:
            if self._active_turn_id == turn_id:
                self._active_turn_id = None
                self._active_turn_ctx = None
                self._active_turn_task = None

    async def send(self, event: GatewayToAgent) -> None:
        if self._closed:
            return
        if isinstance(event, SessionStarted):
            await self._handler.on_session_started(event)
        elif isinstance(event, TranscriptPartial):
            await self._handler.on_transcript_partial(event)
        elif isinstance(event, TranscriptFinal):
            if self._active_turn_id is not None:
                await self._cancel_active_turn(self._active_turn_id)
            ctx = TurnContext(
                session_id=self.session_id,
                turn_id=event.turn_id,
                agent_id=self.agent_id,
            )
            self._active_turn_id = event.turn_id
            self._active_turn_ctx = ctx
            self._active_turn_task = asyncio.create_task(
                self._run_turn(ctx, event),
                name=f"agent-{self.agent_id}-turn-{event.turn_id}",
            )
        elif isinstance(event, UserInterrupted):
            await self._cancel_active_turn(event.turn_id)
            await self._handler.on_user_interrupted(event)
        elif isinstance(event, PlaybackFinished):
            await self._handler.on_playback_finished(event)
        elif isinstance(event, SessionEnded):
            if self._active_turn_id is not None:
                await self._cancel_active_turn(self._active_turn_id)
            await self._handler.on_session_ended(event)
            await self.close(event.reason)

    async def events(self) -> AsyncIterator[AgentToGateway]:
        while True:
            item = await self._out_queue.get()
            if item is None:
                break
            yield item

    async def close(self, reason: str = "normal") -> None:
        if self._closed:
            return
        self._closed = True
        if self._active_turn_id is not None:
            await self._cancel_active_turn(self._active_turn_id)
        try:
            self._out_queue.put_nowait(None)
        except asyncio.QueueFull:
            await self._out_queue.put(None)


class InProcessBridge:
    """`AgentBridge` dispatching sessions to locally registered `AgentHandler`s."""

    def __init__(self, registry: AgentRegistry, *, queue_maxsize: int = 64) -> None:
        self._registry = registry
        self._queue_maxsize = queue_maxsize

    @property
    def registry(self) -> AgentRegistry:
        return self._registry

    def has_agent(self, agent_id: str) -> bool:
        return self._registry.has(agent_id)

    def list_agents(self) -> list[dict[str, Any]]:
        return [
            {"agent_id": aid, "transport": "inprocess", "connected": True}
            for aid in self._registry.list_ids()
        ]

    async def open_session(
        self,
        *,
        agent_id: str,
        session_id: str,
        resumed: bool = False,
        agent_config: dict[str, Any] | None = None,
        checkpoint: dict[str, Any] | None = None,
    ) -> InProcessAgentSession:
        handler = self._registry.get(agent_id)
        if handler is None:
            raise AgentUnavailable(agent_id, "No in-process agent registered with this agent_id")
        session = InProcessAgentSession(
            handler=handler,
            session_id=session_id,
            queue_maxsize=self._queue_maxsize,
        )
        await session.send(
            SessionStarted(
                agent_id=agent_id,
                session_id=session_id,
                seq=1,
                resumed=resumed,
                agent_config=agent_config or {},
                checkpoint=checkpoint,
            )
        )
        return session
