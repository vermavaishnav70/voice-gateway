"""Python Agent SDK (`AgentClient`) for dialing into Voice Gateway over ws:///wss://."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

import websockets
from loguru import logger
from websockets.asyncio.client import ClientConnection

from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.contract.control import (
    AgentHello,
    AgentReady,
    AgentRejected,
    HeartbeatPing,
    HeartbeatPong,
    parse_control_message,
)
from voice_gateway.contract.events import (
    PROTOCOL_VERSION,
    ErrorEvent,
    PlaybackFinished,
    SequenceGenerator,
    SessionEnded,
    SessionStarted,
    Speak,
    StopSpeaking,
    TranscriptFinal,
    TranscriptPartial,
    UserInterrupted,
    parse_gateway_event,
)


@dataclass
class _SDKSessionRuntime:
    session_id: str
    seq: SequenceGenerator = field(default_factory=SequenceGenerator)
    in_queue: asyncio.Queue[Any] = field(default_factory=lambda: asyncio.Queue(maxsize=64))
    worker_task: asyncio.Task[None] | None = None
    active_turn_id: str | None = None
    active_turn_ctx: TurnContext | None = None
    active_turn_task: asyncio.Task[None] | None = None
    cancelled_turns: set[str] = field(default_factory=set)


class AgentClient:
    """Connects an `AgentHandler` to the Voice Gateway over WebSockets (`ws://` or `wss://`).

    Handles:
    - Bearer token authentication in HTTP headers (never inside a JSON message)
    - `agent.hello` / `agent.ready` handshake and version negotiation
    - Heartbeats (`heartbeat.ping` -> `heartbeat.pong`) and exponential-backoff reconnects
    - Multi-session multiplexing with isolated per-session bounded queues
    - Turn cancellation on `user.interrupted`
    - Streaming `speak` chunks and marking the final chunk (`final=True`) with checkpoints
    """

    def __init__(
        self,
        *,
        gateway_url: str,
        api_key: str,
        handler: AgentHandler,
        instance_id: str | None = None,
        protocol_version: int = PROTOCOL_VERSION,
        reconnect_initial_s: float = 0.5,
        reconnect_max_s: float = 8.0,
        session_queue_maxsize: int = 64,
    ) -> None:
        self._url = gateway_url
        self._api_key = api_key
        self._handler = handler
        self._instance_id = instance_id or f"{handler.agent_id}-{uuid.uuid4().hex[:8]}"
        self._protocol_version = protocol_version
        self._reconnect_initial_s = reconnect_initial_s
        self._reconnect_max_s = reconnect_max_s
        self._queue_maxsize = session_queue_maxsize

        self._ws: ClientConnection | None = None
        self._send_lock = asyncio.Lock()
        self._sessions: dict[str, _SDKSessionRuntime] = {}
        self._stop_event = asyncio.Event()
        self._connected_event = asyncio.Event()
        self.last_rejection: AgentRejected | None = None

    @property
    def connected(self) -> bool:
        return self._connected_event.is_set()

    async def wait_connected(self, timeout_s: float = 5.0) -> bool:
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=timeout_s)
            return True
        except TimeoutError:
            return False

    async def _send_json(self, payload: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            return
        async with self._send_lock:
            await ws.send(json.dumps(payload))

    def _get_or_create_session(self, session_id: str) -> _SDKSessionRuntime:
        rt = self._sessions.get(session_id)
        if rt is None:
            rt = _SDKSessionRuntime(
                session_id=session_id,
                in_queue=asyncio.Queue(maxsize=self._queue_maxsize),
            )
            rt.worker_task = asyncio.create_task(
                self._session_loop(rt),
                name=f"sdk-session-{session_id}",
            )
            self._sessions[session_id] = rt
        return rt

    async def _cancel_turn(self, rt: _SDKSessionRuntime, turn_id: str) -> None:
        rt.cancelled_turns.add(turn_id)
        if rt.active_turn_id == turn_id:
            if rt.active_turn_ctx is not None:
                rt.active_turn_ctx.cancelled.set()
            task = rt.active_turn_task
            rt.active_turn_task = None
            rt.active_turn_ctx = None
            rt.active_turn_id = None
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def _run_turn(
        self,
        rt: _SDKSessionRuntime,
        ctx: TurnContext,
        event: TranscriptFinal,
    ) -> None:
        turn_id = event.turn_id
        emitted_any = False
        try:
            async for chunk in self._handler.on_turn(ctx, event):
                if ctx.cancelled.is_set() or turn_id in rt.cancelled_turns:
                    return
                if ctx.stop_requested:
                    await self._send_json(
                        StopSpeaking(
                            agent_id=self._handler.agent_id,
                            session_id=rt.session_id,
                            seq=rt.seq.next(),
                            turn_id=turn_id,
                        ).model_dump(mode="json")
                    )
                    return
                if not chunk:
                    continue
                # Stream every chunk immediately with zero lookahead buffering
                await self._send_json(
                    Speak(
                        agent_id=self._handler.agent_id,
                        session_id=rt.session_id,
                        seq=rt.seq.next(),
                        turn_id=turn_id,
                        text=chunk,
                        final=False,
                    ).model_dump(mode="json")
                )
                emitted_any = True

            if ctx.cancelled.is_set() or turn_id in rt.cancelled_turns:
                return
            if ctx.stop_requested:
                await self._send_json(
                    StopSpeaking(
                        agent_id=self._handler.agent_id,
                        session_id=rt.session_id,
                        seq=rt.seq.next(),
                        turn_id=turn_id,
                    ).model_dump(mode="json")
                )
                return

            if emitted_any or ctx.checkpoint is not None:
                await self._send_json(
                    Speak(
                        agent_id=self._handler.agent_id,
                        session_id=rt.session_id,
                        seq=rt.seq.next(),
                        turn_id=turn_id,
                        text="",
                        final=True,
                        checkpoint=ctx.checkpoint,
                    ).model_dump(mode="json")
                )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception(f"SDK agent turn failed ({turn_id}): {exc}")
            await self._send_json(
                ErrorEvent(
                    agent_id=self._handler.agent_id,
                    session_id=rt.session_id,
                    seq=rt.seq.next(),
                    code="agent_turn_error",
                    message=str(exc),
                    retryable=True,
                    turn_id=turn_id,
                ).model_dump(mode="json")
            )
        finally:
            if rt.active_turn_id == turn_id:
                rt.active_turn_id = None
                rt.active_turn_ctx = None
                rt.active_turn_task = None

    async def _session_loop(self, rt: _SDKSessionRuntime) -> None:
        try:
            while True:
                event = await rt.in_queue.get()
                if event is None:
                    break
                if isinstance(event, SessionStarted):
                    await self._handler.on_session_started(event)
                elif isinstance(event, TranscriptPartial):
                    await self._handler.on_transcript_partial(event)
                elif isinstance(event, TranscriptFinal):
                    if rt.active_turn_id is not None:
                        await self._cancel_turn(rt, rt.active_turn_id)
                    ctx = TurnContext(
                        session_id=rt.session_id,
                        turn_id=event.turn_id,
                        agent_id=self._handler.agent_id,
                    )
                    rt.active_turn_id = event.turn_id
                    rt.active_turn_ctx = ctx
                    rt.active_turn_task = asyncio.create_task(
                        self._run_turn(rt, ctx, event),
                        name=f"sdk-turn-{event.turn_id}",
                    )
                elif isinstance(event, UserInterrupted):
                    await self._cancel_turn(rt, event.turn_id)
                    await self._handler.on_user_interrupted(event)
                elif isinstance(event, PlaybackFinished):
                    await self._handler.on_playback_finished(event)
                elif isinstance(event, SessionEnded):
                    if rt.active_turn_id is not None:
                        await self._cancel_turn(rt, rt.active_turn_id)
                    await self._handler.on_session_ended(event)
                    break
        except asyncio.CancelledError:
            if rt.active_turn_id is not None:
                await self._cancel_turn(rt, rt.active_turn_id)
        finally:
            self._sessions.pop(rt.session_id, None)

    async def _connect_once(self) -> bool:
        """Connect, complete handshake, and pump messages. Returns False on fatal rejection."""
        headers = {"Authorization": f"Bearer {self._api_key}"}
        async with websockets.connect(
            self._url,
            additional_headers=headers,
            ping_interval=None,
        ) as ws:
            self._ws = ws
            hello = AgentHello(
                agent_id=self._handler.agent_id,
                instance_id=self._instance_id,
                v=self._protocol_version,
            )
            await self._send_json(hello.model_dump(mode="json"))

            raw_reply = await asyncio.wait_for(ws.recv(), timeout=10.0)
            reply = parse_control_message(raw_reply)
            if isinstance(reply, AgentRejected):
                self.last_rejection = reply
                logger.error(f"Gateway rejected agent '{self._handler.agent_id}': {reply.message}")
                return reply.code not in ("unsupported_version", "agent_id_mismatch")
            if not isinstance(reply, AgentReady):
                raise RuntimeError(f"Unexpected handshake response: {reply.type}")

            self._connected_event.set()
            logger.info(
                f"SDK connected: agent_id={reply.agent_id} instance_id={reply.instance_id} "
                f"v={reply.v}"
            )

            async for raw in ws:
                if self._stop_event.is_set():
                    break
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                msg_type = data.get("type")
                if msg_type == "heartbeat.ping":
                    ping = parse_control_message(data)
                    if isinstance(ping, HeartbeatPing):
                        await self._send_json(
                            HeartbeatPong(nonce=ping.nonce).model_dump(mode="json")
                        )
                    continue
                if msg_type == "heartbeat.pong":
                    continue

                try:
                    event = parse_gateway_event(data)
                except Exception as exc:
                    logger.warning(f"SDK ignoring unrecognized gateway message: {exc}")
                    continue

                rt = self._get_or_create_session(event.session_id)
                if isinstance(event, UserInterrupted):
                    # Interrupt immediately before queuing so cancellation is prompt
                    await self._cancel_turn(rt, event.turn_id)
                await rt.in_queue.put(event)

        return True

    async def run_forever(self) -> None:
        """Maintain the gateway WebSocket connection with automatic reconnects."""
        backoff = self._reconnect_initial_s
        while not self._stop_event.is_set():
            try:
                should_retry = await self._connect_once()
                backoff = self._reconnect_initial_s
                if not should_retry:
                    break
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(
                    f"SDK connection lost for '{self._handler.agent_id}': {exc}; "
                    f"retrying in {backoff:.1f}s"
                )
            finally:
                self._connected_event.clear()
                self._ws = None

            if self._stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                break
            except TimeoutError:
                backoff = min(self._reconnect_max_s, backoff * 2)

        await self.close()

    async def close(self) -> None:
        self._stop_event.set()
        self._connected_event.clear()
        ws = self._ws
        self._ws = None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        for rt in list(self._sessions.values()):
            if rt.active_turn_id is not None:
                await self._cancel_turn(rt, rt.active_turn_id)
            if rt.worker_task is not None and not rt.worker_task.done():
                rt.worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await rt.worker_task
        self._sessions.clear()
