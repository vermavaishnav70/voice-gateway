"""In-process AgentBridge implementation (Gates 1-3, also fallback in HybridBridge)."""

from __future__ import annotations

import asyncio
import contextlib
from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import Any

from loguru import logger

from voice_gateway.bridge.base import AgentUnavailable
from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.contract.events import (
    MAX_MESSAGE_LENGTH,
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

_MAX_CANCELLED_TURNS = 256


class _BoundedTurnSet:
    """Bounded FIFO/LRU set of cancelled turn_ids to prevent unbounded memory growth."""

    def __init__(self, maxsize: int = _MAX_CANCELLED_TURNS) -> None:
        self._maxsize = maxsize
        self._items: OrderedDict[str, None] = OrderedDict()

    def add(self, turn_id: str) -> None:
        self._items[turn_id] = None
        self._items.move_to_end(turn_id)
        while len(self._items) > self._maxsize:
            self._items.popitem(last=False)

    def __contains__(self, turn_id: object) -> bool:
        return turn_id in self._items

    def __len__(self) -> int:
        return len(self._items)


def _is_non_terminal_event(item: AgentToGateway | None) -> bool:
    return isinstance(item, Speak) and not item.final


def _put_nonblocking(
    queue: asyncio.Queue[AgentToGateway | None],
    item: AgentToGateway | None,
) -> bool:
    """Enqueue without blocking; evicts oldest non-terminal item (or oldest item) when full."""
    try:
        queue.put_nowait(item)
        return False
    except asyncio.QueueFull:
        pass

    buffered: list[AgentToGateway | None] = []
    while True:
        try:
            buffered.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            break

    if item is None and any(existing is None for existing in buffered):
        for existing in buffered:
            queue.put_nowait(existing)
        return False

    evict_idx: int | None = None
    for idx, existing in enumerate(buffered):
        if _is_non_terminal_event(existing):
            evict_idx = idx
            break
    if evict_idx is not None:
        del buffered[evict_idx]
    elif buffered:
        buffered.pop(0)

    for existing in buffered:
        queue.put_nowait(existing)
    queue.put_nowait(item)
    return True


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
        self._cancelled_turns = _BoundedTurnSet()
        self._closed = False
        self.dropped_events = 0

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
        if _put_nonblocking(self._out_queue, event):
            self.dropped_events += 1
            logger.warning(
                f"InProcessAgentSession({self.session_id}): queue full, evicted oldest "
                f"event (total dropped={self.dropped_events})"
            )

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
        try:
            agen = self._handler.on_turn(ctx, event)
            try:
                async for chunk in agen:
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
            finally:
                aclose = getattr(agen, "aclose", None)
                if aclose is not None:
                    await aclose()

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

            # Always emit terminal Speak(final=True) on clean completion so empty-yield
            # turns terminate immediately instead of triggering 15s timeouts.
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
                    message=(str(exc) or exc.__class__.__name__)[:MAX_MESSAGE_LENGTH],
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
            try:
                await self._handler.on_session_started(event)
            except Exception as exc:
                logger.exception(f"Agent {self.agent_id} on_session_started failed: {exc}")
                await self._emit(
                    ErrorEvent(
                        agent_id=self.agent_id,
                        session_id=self.session_id,
                        seq=self._seq.next(),
                        code="agent_callback_error",
                        message=(str(exc) or exc.__class__.__name__)[:MAX_MESSAGE_LENGTH],
                        retryable=True,
                    )
                )
        elif isinstance(event, TranscriptPartial):
            try:
                await self._handler.on_transcript_partial(event)
            except Exception as exc:
                logger.exception(f"Agent {self.agent_id} on_transcript_partial failed: {exc}")
        elif isinstance(event, TranscriptFinal):
            if event.turn_id in self._cancelled_turns:
                logger.debug(
                    f"InProcessAgentSession({self.session_id}): skipping already-cancelled "
                    f"turn {event.turn_id}"
                )
                return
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
            try:
                await self._handler.on_user_interrupted(event)
            except Exception as exc:
                logger.exception(f"Agent {self.agent_id} on_user_interrupted failed: {exc}")
        elif isinstance(event, PlaybackFinished):
            try:
                await self._handler.on_playback_finished(event)
            except Exception as exc:
                logger.exception(f"Agent {self.agent_id} on_playback_finished failed: {exc}")
        elif isinstance(event, SessionEnded):
            try:
                if self._active_turn_id is not None:
                    await self._cancel_active_turn(self._active_turn_id)
                try:
                    await self._handler.on_session_ended(event)
                except Exception as exc:
                    logger.exception(f"Agent {self.agent_id} on_session_ended failed: {exc}")
            finally:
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
        _put_nonblocking(self._out_queue, None)


class InProcessBridge:
    """`AgentBridge` dispatching sessions to locally registered `AgentHandler`s."""

    def __init__(self, registry: AgentRegistry, *, queue_maxsize: int = 64) -> None:
        self._registry = registry
        self._queue_maxsize = queue_maxsize

    @property
    def registry(self) -> AgentRegistry:
        return self._registry

    def has_agent(
        self,
        agent_id: str,
        *,
        owner_id: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> bool:
        del owner_id, include_global_ws
        return allow_inprocess and self._registry.has(agent_id)

    def list_agents(
        self,
        *,
        owner_id: str | None = None,
        include_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> list[dict[str, Any]]:
        del owner_id, include_global_ws
        if not include_inprocess:
            return []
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
        owner_id: str | None = None,
        allow_inprocess: bool = True,
        include_global_ws: bool = True,
    ) -> InProcessAgentSession:
        del owner_id, include_global_ws
        if not allow_inprocess:
            raise AgentUnavailable(
                agent_id,
                "Built-in demo agents are only available in the Console",
            )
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
