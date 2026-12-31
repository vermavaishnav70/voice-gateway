"""Python Agent SDK (`AgentClient`) for dialing into Voice Gateway over ws:///wss://."""

from __future__ import annotations

import asyncio
import contextlib
import json
import random
import time
import uuid
from collections import OrderedDict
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
    MAX_MESSAGE_LENGTH,
    PROTOCOL_VERSION,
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
    parse_gateway_event,
)

FATAL_REJECTION_CODES: frozenset[str] = frozenset(
    {"unsupported_version", "agent_id_mismatch", "invalid_hello", "unauthorized", "forbidden"}
)
_FATAL_HTTP_STATUSES: frozenset[int] = frozenset({401, 403})
_FATAL_WS_CLOSE_CODES: frozenset[int] = frozenset({4401, 4403})
_MAX_CANCELLED_TURNS = 256
_MAX_SEEN_EVENT_IDS = 1024


class _BoundedTurnSet:
    """Bounded LRU set of cancelled turn_ids to prevent unbounded memory growth."""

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


def _is_non_terminal_gateway_event(item: Any) -> bool:
    return isinstance(item, TranscriptPartial)


def _put_in_queue_nonblocking(queue: asyncio.Queue[Any], item: Any) -> bool:
    """Enqueue gateway event without blocking the multiplexed WS receive loop."""
    try:
        queue.put_nowait(item)
        return False
    except asyncio.QueueFull:
        pass

    buffered: list[Any] = []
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
        if _is_non_terminal_gateway_event(existing):
            evict_idx = idx
            break
    if evict_idx is None:
        for idx, existing in enumerate(buffered):
            if not isinstance(existing, SessionEnded) and existing is not None:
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


def _extract_http_status(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "status_code"):
        return int(resp.status_code)
    code = getattr(exc, "status_code", None)
    if code is not None:
        return int(code)
    return None


def _extract_ws_close_code(exc: websockets.exceptions.ConnectionClosed) -> int | None:
    rcvd = getattr(exc, "rcvd", None)
    if rcvd is not None and hasattr(rcvd, "code"):
        return int(rcvd.code)
    code = getattr(exc, "code", None)
    if code is not None:
        return int(code)
    return None


@dataclass
class _SDKSessionRuntime:
    session_id: str
    seq: SequenceGenerator = field(default_factory=SequenceGenerator)
    in_queue: asyncio.Queue[Any] = field(default_factory=lambda: asyncio.Queue(maxsize=64))
    worker_task: asyncio.Task[None] | None = None
    active_turn_id: str | None = None
    active_turn_ctx: TurnContext | None = None
    active_turn_task: asyncio.Task[None] | None = None
    cancelled_turns: _BoundedTurnSet = field(default_factory=_BoundedTurnSet)
    seen_event_ids: OrderedDict[str, None] = field(default_factory=OrderedDict)
    awaiting_resume: bool = False
    ended_notified: bool = False


class AgentClient:
    """Connects an `AgentHandler` to the Voice Gateway over WebSockets (`ws://` or `wss://`).

    Handles:
    - Bearer token authentication in HTTP headers (never inside a JSON message)
    - `agent.hello` / `agent.ready` handshake and version negotiation
    - Heartbeats (`heartbeat.ping` -> `heartbeat.pong`), dead-peer recv timeouts, and
      exponential-backoff reconnects with jitter
    - Fatal vs transient error classification (stops retrying on 401/403/4401/4403 or
      protocol/identity rejections)
    - Multi-session multiplexing with isolated non-blocking per-session bounded queues
    - Non-blocking turn cancellation on `user.interrupted`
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
        healthy_connection_s: float = 5.0,
        resume_grace_s: float = 2.0,
    ) -> None:
        self._url = gateway_url
        self._api_key = api_key
        self._handler = handler
        self._instance_id = instance_id or f"{handler.agent_id}-{uuid.uuid4().hex[:8]}"
        self._protocol_version = protocol_version
        self._reconnect_initial_s = reconnect_initial_s
        self._reconnect_max_s = reconnect_max_s
        self._queue_maxsize = session_queue_maxsize
        self._healthy_connection_s = healthy_connection_s
        self._resume_grace_s = resume_grace_s

        self._ws: ClientConnection | None = None
        self._connect_task: asyncio.Task[Any] | None = None
        self._resume_expiry_task: asyncio.Task[None] | None = None
        self._last_connected_at: float | None = None
        self._send_lock = asyncio.Lock()
        self._sessions: dict[str, _SDKSessionRuntime] = {}
        self._stop_event = asyncio.Event()
        self._connected_event = asyncio.Event()
        self._closed = False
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

    async def _send_json(self, payload: dict[str, Any]) -> bool:
        async with self._send_lock:
            ws = self._ws
            if ws is None:
                return False
            await ws.send(json.dumps(payload))
            return True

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

    def _trigger_cancel_turn_nowait(self, rt: _SDKSessionRuntime, turn_id: str) -> None:
        """Signal turn cancellation immediately without awaiting teardown in WS recv loop."""
        rt.cancelled_turns.add(turn_id)
        if rt.active_turn_id == turn_id:
            if rt.active_turn_ctx is not None:
                rt.active_turn_ctx.cancelled.set()
            if rt.active_turn_task is not None and not rt.active_turn_task.done():
                rt.active_turn_task.cancel()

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

    async def _cancel_all_in_flight_turns(self) -> None:
        """Cancel all running turn tasks on disconnect so stale chunks cannot bleed on reconnect."""
        for rt in list(self._sessions.values()):
            if rt.active_turn_id is not None:
                await self._cancel_turn(rt, rt.active_turn_id)

    def _cancel_resume_expiry(self) -> None:
        if self._resume_expiry_task is not None and not self._resume_expiry_task.done():
            self._resume_expiry_task.cancel()
        self._resume_expiry_task = None

    async def _expire_unresumed_sessions(self) -> None:
        try:
            await asyncio.sleep(self._resume_grace_s)
            for rt in list(self._sessions.values()):
                if rt.awaiting_resume and not rt.ended_notified:
                    logger.info(
                        f"SDK expiring session '{rt.session_id}' not resumed after reconnect"
                    )
                    rt.awaiting_resume = False
                    end_event = SessionEnded(
                        agent_id=self._handler.agent_id,
                        session_id=rt.session_id,
                        seq=1,
                        reason="expired_during_disconnect",
                    )
                    _put_in_queue_nonblocking(rt.in_queue, end_event)
        except asyncio.CancelledError:
            return

    async def _run_turn(
        self,
        rt: _SDKSessionRuntime,
        ctx: TurnContext,
        event: TranscriptFinal,
    ) -> None:
        turn_id = event.turn_id
        try:
            agen = self._handler.on_turn(ctx, event)
            try:
                async for chunk in agen:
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
                    sent = await self._send_json(
                        Speak(
                            agent_id=self._handler.agent_id,
                            session_id=rt.session_id,
                            seq=rt.seq.next(),
                            turn_id=turn_id,
                            text=chunk,
                            final=False,
                        ).model_dump(mode="json")
                    )
                    if not sent:
                        return
            finally:
                aclose = getattr(agen, "aclose", None)
                if aclose is not None:
                    await aclose()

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

            # Always emit terminal Speak(final=True) on clean completion so empty-yield
            # turns terminate immediately instead of hanging until timeout.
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
        except websockets.exceptions.ConnectionClosed:
            logger.debug(f"SDK turn {turn_id} aborted due to closed WebSocket")
            return
        except Exception as exc:
            logger.exception(f"SDK agent turn failed ({turn_id}): {exc}")
            with contextlib.suppress(Exception):
                await self._send_json(
                    ErrorEvent(
                        agent_id=self._handler.agent_id,
                        session_id=rt.session_id,
                        seq=rt.seq.next(),
                        code="agent_turn_error",
                        message=(str(exc) or exc.__class__.__name__)[:MAX_MESSAGE_LENGTH],
                        retryable=True,
                        turn_id=turn_id,
                    ).model_dump(mode="json")
                )
        finally:
            if rt.active_turn_id == turn_id:
                rt.active_turn_id = None
                rt.active_turn_ctx = None
                rt.active_turn_task = None

    async def _invoke_session_ended(self, rt: _SDKSessionRuntime, event: SessionEnded) -> None:
        if rt.ended_notified:
            return
        rt.ended_notified = True
        try:
            await self._handler.on_session_ended(event)
        except Exception as exc:
            logger.exception(
                f"SDK agent on_session_ended failed for session '{rt.session_id}': {exc}"
            )

    async def _session_loop(self, rt: _SDKSessionRuntime) -> None:
        try:
            while True:
                event = await rt.in_queue.get()
                if event is None:
                    break
                if isinstance(event, SessionStarted):
                    rt.awaiting_resume = False
                    try:
                        await self._handler.on_session_started(event)
                    except Exception as exc:
                        logger.exception(
                            f"SDK agent on_session_started failed ({rt.session_id}): {exc}"
                        )
                        with contextlib.suppress(Exception):
                            await self._send_json(
                                ErrorEvent(
                                    agent_id=self._handler.agent_id,
                                    session_id=rt.session_id,
                                    seq=rt.seq.next(),
                                    code="agent_callback_error",
                                    message=(str(exc) or exc.__class__.__name__)[
                                        :MAX_MESSAGE_LENGTH
                                    ],
                                    retryable=True,
                                ).model_dump(mode="json")
                            )
                elif isinstance(event, TranscriptPartial):
                    try:
                        await self._handler.on_transcript_partial(event)
                    except Exception as exc:
                        logger.exception(
                            f"SDK agent on_transcript_partial failed ({rt.session_id}): {exc}"
                        )
                elif isinstance(event, TranscriptFinal):
                    if event.turn_id in rt.cancelled_turns:
                        logger.debug(
                            f"SDK skipping already-cancelled turn {event.turn_id} "
                            f"for session '{rt.session_id}'"
                        )
                        continue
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
                    try:
                        await self._handler.on_user_interrupted(event)
                    except Exception as exc:
                        logger.exception(
                            f"SDK agent on_user_interrupted failed ({rt.session_id}): {exc}"
                        )
                elif isinstance(event, PlaybackFinished):
                    try:
                        await self._handler.on_playback_finished(event)
                    except Exception as exc:
                        logger.exception(
                            f"SDK agent on_playback_finished failed ({rt.session_id}): {exc}"
                        )
                elif isinstance(event, SessionEnded):
                    if rt.active_turn_id is not None:
                        await self._cancel_turn(rt, rt.active_turn_id)
                    await self._invoke_session_ended(rt, event)
                    break
        except asyncio.CancelledError:
            pass
        finally:
            if rt.active_turn_id is not None:
                await self._cancel_turn(rt, rt.active_turn_id)
            if self._sessions.get(rt.session_id) is rt:
                self._sessions.pop(rt.session_id, None)

    def _is_duplicate_event(self, rt: _SDKSessionRuntime, event: GatewayToAgent) -> bool:
        if event.event_id in rt.seen_event_ids:
            return True
        rt.seen_event_ids[event.event_id] = None
        while len(rt.seen_event_ids) > _MAX_SEEN_EVENT_IDS:
            rt.seen_event_ids.popitem(last=False)
        return False

    async def _connect_once(self) -> bool:
        """Connect, complete handshake, and pump messages. Returns False on fatal rejection."""
        headers = {"Authorization": f"Bearer {self._api_key}"}
        self._last_connected_at = None
        cm = websockets.connect(
            self._url,
            additional_headers=headers,
            ping_interval=None,
        )
        connect_task: asyncio.Task[ClientConnection] = asyncio.create_task(cm.__aenter__())
        self._connect_task = connect_task
        try:
            ws = await connect_task
        except asyncio.CancelledError:
            if self._stop_event.is_set():
                return False
            raise
        except Exception as exc:
            status = _extract_http_status(exc)
            if status in _FATAL_HTTP_STATUSES:
                code = "unauthorized" if status == 401 else "forbidden"
                self.last_rejection = AgentRejected(
                    code=code,
                    message=f"Gateway rejected WebSocket upgrade with HTTP {status}",
                )
                logger.error(
                    f"Fatal auth rejection ({status}) for agent '{self._handler.agent_id}'; "
                    "stopping reconnect loop"
                )
                return False
            raise
        finally:
            if self._connect_task is connect_task:
                self._connect_task = None

        try:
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
                return reply.code not in FATAL_REJECTION_CODES
            if not isinstance(reply, AgentReady):
                raise RuntimeError(f"Unexpected handshake response: {reply.type}")

            self._last_connected_at = time.monotonic()
            self._connected_event.set()
            logger.info(
                f"SDK connected: agent_id={reply.agent_id} instance_id={reply.instance_id} "
                f"v={reply.v}"
            )

            # Expire any pre-existing sessions that the gateway does not resume shortly
            if any(rt.awaiting_resume for rt in self._sessions.values()):
                self._cancel_resume_expiry()
                self._resume_expiry_task = asyncio.create_task(
                    self._expire_unresumed_sessions(),
                    name=f"sdk-resume-expiry-{self._handler.agent_id}",
                )

            recv_timeout_s = 2.5 * reply.heartbeat_interval_s
            while not self._stop_event.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout_s)
                except TimeoutError:
                    logger.warning(
                        f"SDK dead-peer timeout for '{self._handler.agent_id}' "
                        f"(no frame/heartbeat in {recv_timeout_s:.2f}s); reconnecting"
                    )
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(ws.close(code=4008, reason="Dead peer"), timeout=2.0)
                    return True
                except websockets.exceptions.ConnectionClosed as exc:
                    close_code = _extract_ws_close_code(exc)
                    if close_code in _FATAL_WS_CLOSE_CODES:
                        code_name = "unauthorized" if close_code == 4401 else "forbidden"
                        reason = exc.rcvd.reason if exc.rcvd is not None else ""
                        if self.last_rejection is None:
                            self.last_rejection = AgentRejected(
                                code=code_name,
                                message=(
                                    reason or f"Gateway closed WebSocket with code {close_code}"
                                )[:MAX_MESSAGE_LENGTH],
                            )
                        logger.error(
                            f"Fatal WS close {close_code} for '{self._handler.agent_id}'; "
                            "stopping reconnect loop"
                        )
                        return False
                    raise

                if self._stop_event.is_set():
                    break

                if isinstance(raw, bytes):
                    logger.warning("SDK ignoring unexpected binary WebSocket frame from gateway")
                    continue

                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning("SDK ignoring malformed JSON from gateway")
                    continue

                if not isinstance(data, dict):
                    logger.warning(
                        f"SDK ignoring non-object JSON payload ({type(data).__name__}) from gateway"
                    )
                    continue

                msg_type = data.get("type")
                if msg_type == "heartbeat.ping":
                    try:
                        ping = parse_control_message(data)
                    except Exception as exc:
                        logger.warning(f"SDK ignoring malformed heartbeat.ping: {exc}")
                        continue
                    if isinstance(ping, HeartbeatPing):
                        await self._send_json(
                            HeartbeatPong(nonce=ping.nonce).model_dump(mode="json")
                        )
                    continue
                if msg_type == "heartbeat.pong":
                    with contextlib.suppress(Exception):
                        parse_control_message(data)
                    continue

                try:
                    event = parse_gateway_event(data)
                except Exception as exc:
                    logger.warning(f"SDK ignoring unrecognized gateway message: {exc}")
                    continue

                # Never auto-create orphan sessions for gateway ErrorEvents
                if isinstance(event, ErrorEvent):
                    logger.warning(
                        f"SDK received gateway error (session={event.session_id}, "
                        f"code={event.code}): {event.message}"
                    )
                    continue

                if isinstance(event, SessionEnded) and event.session_id not in self._sessions:
                    continue

                rt = self._get_or_create_session(event.session_id)
                if self._is_duplicate_event(rt, event):
                    logger.debug(f"SDK ignoring duplicate event_id={event.event_id}")
                    continue

                if isinstance(event, SessionStarted):
                    rt.awaiting_resume = False
                elif isinstance(event, UserInterrupted):
                    # Signal cancellation immediately without awaiting teardown in WS recv loop
                    self._trigger_cancel_turn_nowait(rt, event.turn_id)

                if _put_in_queue_nonblocking(rt.in_queue, event):
                    logger.warning(
                        f"SDK session '{event.session_id}' input queue full; evicted oldest event"
                    )

            return True
        except websockets.exceptions.ConnectionClosed as exc:
            close_code = _extract_ws_close_code(exc)
            if close_code in _FATAL_WS_CLOSE_CODES:
                code_name = "unauthorized" if close_code == 4401 else "forbidden"
                reason = exc.rcvd.reason if exc.rcvd is not None else ""
                if self.last_rejection is None:
                    self.last_rejection = AgentRejected(
                        code=code_name,
                        message=(reason or f"Gateway closed WebSocket with code {close_code}")[
                            :MAX_MESSAGE_LENGTH
                        ],
                    )
                logger.error(
                    f"Fatal WS close {close_code} for '{self._handler.agent_id}'; "
                    "stopping reconnect loop"
                )
                return False
            raise
        finally:
            self._connected_event.clear()
            self._ws = None
            self._cancel_resume_expiry()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(cm.__aexit__(None, None, None), timeout=2.0)
            # Cancel all in-flight turns and mark remaining sessions as awaiting resume
            await self._cancel_all_in_flight_turns()
            for rt in list(self._sessions.values()):
                rt.awaiting_resume = True

    async def run_forever(self) -> None:
        """Maintain the gateway WebSocket connection with automatic reconnects."""
        backoff = self._reconnect_initial_s
        while not self._stop_event.is_set():
            try:
                should_retry = await self._connect_once()
                if (
                    self._last_connected_at is not None
                    and (time.monotonic() - self._last_connected_at) >= self._healthy_connection_s
                ):
                    backoff = self._reconnect_initial_s
                if not should_retry:
                    break
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if (
                    self._last_connected_at is not None
                    and (time.monotonic() - self._last_connected_at) >= self._healthy_connection_s
                ):
                    backoff = self._reconnect_initial_s
                logger.warning(
                    f"SDK connection lost for '{self._handler.agent_id}': {exc}; "
                    f"retrying in ~{backoff:.1f}s"
                )
            finally:
                self._connected_event.clear()
                self._ws = None

            if self._stop_event.is_set():
                break

            sleep_s = random.uniform(0.5, 1.0) * backoff
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_s)
                break
            except TimeoutError:
                backoff = min(self._reconnect_max_s, backoff * 2)

        await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        self._connected_event.clear()
        self._cancel_resume_expiry()

        connect_task = self._connect_task
        self._connect_task = None
        if connect_task is not None and not connect_task.done():
            connect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await connect_task

        ws = self._ws
        self._ws = None
        if ws is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(ws.close(), timeout=2.0)

        for rt in list(self._sessions.values()):
            if rt.active_turn_id is not None:
                await self._cancel_turn(rt, rt.active_turn_id)
            if rt.worker_task is not None and not rt.worker_task.done():
                rt.worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await rt.worker_task
            if not rt.ended_notified:
                await self._invoke_session_ended(
                    rt,
                    SessionEnded(
                        agent_id=self._handler.agent_id,
                        session_id=rt.session_id,
                        seq=1,
                        reason="client_closed",
                    ),
                )
        self._sessions.clear()
