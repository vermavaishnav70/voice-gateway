"""Pipecat FrameProcessor bridging pipeline frames to `AgentSession` v1 events."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    EndWorkerFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.text.base_text_aggregator import TextType

from voice_gateway.bridge.base import AgentSession, AgentUnavailable
from voice_gateway.config import AgentPolicyConfig, BridgeConfig
from voice_gateway.contract.events import (
    ErrorEvent,
    PlaybackFinished,
    SequenceGenerator,
    SessionEnded,
    Speak,
    StopSpeaking,
    TranscriptFinal,
    TranscriptPartial,
    UserInterrupted,
)
from voice_gateway.pipeline.guardrails import SessionPolicyGuard
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.session.models import TranscriptEntry
from voice_gateway.session.store import SessionStore
from voice_gateway.tracing.turn_tracer import TurnTracer

MAX_CANCELLED_TURNS = 256
MAX_CAPTION_PAYLOAD_BYTES = 8192


def sanitize_caption_payload(
    payload: dict[str, Any],
    *,
    max_bytes: int = MAX_CAPTION_PAYLOAD_BYTES,
) -> dict[str, Any]:
    """Ensure a DataChannel caption payload fits safely under SCTP message limits."""
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(encoded) <= max_bytes:
        return payload

    trimmed = dict(payload)
    for field in ("text", "heard_text"):
        val = trimmed.get(field)
        if isinstance(val, str) and len(val) > 64:
            budget = max(64, max_bytes - 256)
            clipped = val.encode("utf-8")[:budget].decode("utf-8", errors="ignore").rstrip()
            trimmed[field] = f"{clipped}..."
            if len(json.dumps(trimmed, ensure_ascii=False).encode("utf-8")) <= max_bytes:
                return trimmed
    return trimmed


class AgentBridgeProcessor(FrameProcessor):
    """Replaces an LLM service inside the Pipecat pipeline.

    - Converts user turns (`LLMContextFrame`) into `transcript.final` events.
    - Forwards `InterimTranscriptionFrame` as `transcript.partial` + live browser captions.
    - Streams `speak` chunks from the agent into `LLMFullResponseStartFrame` ->
      `LLMTextFrame`... -> `LLMFullResponseEndFrame` so TTS synthesizes sentence-by-sentence.
    - Serializes slow-filler system speech with agent speech via an `asyncio.Lock` and
      prevents fillers from polluting `HeardTextTap`, `TurnTracer`, or firing premature
      `PlaybackFinished`.
    - Drops any `speak` whose `turn_id` was cancelled, non-active, or already finalized.
    - Handles `InterruptionFrame` -> cancels active turn, emits `user.interrupted` with
      `heard_text` collected by `HeardTextTap`.
    - Handles `stop_speaking`, slow-agent filler, turn timeout, proactive max session
      duration timer, and mid-turn agent disconnect + reconnect wait + fallback apology/goodbye.
    """

    def __init__(
        self,
        *,
        session: AgentSession,
        store: SessionStore,
        heard_tap: HeardTextTap,
        bridge_config: BridgeConfig,
        policy: AgentPolicyConfig | None = None,
        tracer: TurnTracer | None = None,
        emit_captions: bool = True,
        on_session_end: Callable[[str], Awaitable[None]] | None = None,
        is_caption_backpressured: Callable[[], bool] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._session = session
        self._store = store
        self._heard_tap = heard_tap
        self._cfg = bridge_config
        self._guard = SessionPolicyGuard(policy or AgentPolicyConfig())
        self._tracer = tracer
        self._emit_captions = emit_captions
        self._on_session_end = on_session_end
        self._is_caption_backpressured = is_caption_backpressured

        # seq 1 was used by SessionStarted in open_session
        self._seq = SequenceGenerator(start=1)
        self._active_turn_id: str | None = None
        self._turn_started_speaking: bool = False
        self._turn_stream_finished: bool = False
        self._turn_got_first_chunk: bool = False
        self._pending_filler_completions: int = 0
        self._cancelled_turns: OrderedDict[str, None] = OrderedDict()
        self._last_user_msg_count: int = 0
        self._assistant_turn_chunks: list[str] = []

        self._speak_lock = asyncio.Lock()
        self._reader_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._duration_task: asyncio.Task[None] | None = None
        self._disconnect_handling: bool = False
        self._stopping = False
        self._session_ending = False
        self._pending_end_reason: str | None = None

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn_id

    @property
    def cancelled_turns(self) -> frozenset[str]:
        return frozenset(self._cancelled_turns)

    def _mark_turn_cancelled(self, turn_id: str) -> None:
        self._cancelled_turns[turn_id] = None
        self._cancelled_turns.move_to_end(turn_id)
        while len(self._cancelled_turns) > MAX_CANCELLED_TURNS:
            self._cancelled_turns.popitem(last=False)

    async def _safe_send(self, event: Any) -> bool:
        try:
            await self._session.send(event)
            return True
        except AgentUnavailable as exc:
            logger.warning(
                f"Agent {self._session.agent_id} unavailable sending {event.type} "
                f"for session {self._session.session_id}: {exc}"
            )
            return False
        except Exception as exc:
            logger.warning(
                f"Failed sending {getattr(event, 'type', type(event).__name__)} "
                f"for session {self._session.session_id}: {exc}"
            )
            return False

    async def _trigger_session_end(self, reason: str) -> None:
        if self._on_session_end is not None:
            await self._on_session_end(reason)
        else:
            await self.push_frame(EndWorkerFrame(reason=reason), FrameDirection.UPSTREAM)

    async def _push_caption(self, payload: dict[str, Any]) -> None:
        if not self._emit_captions:
            return
        if (
            payload.get("type") == "caption.user"
            and payload.get("final") is False
            and self._is_caption_backpressured is not None
            and self._is_caption_backpressured()
        ):
            return
        safe_payload = sanitize_caption_payload(payload)
        with contextlib.suppress(Exception):
            await self.push_frame(OutputTransportMessageUrgentFrame(message=safe_payload))

    async def _speak_system_message(
        self,
        text: str,
        *,
        is_filler: bool = False,
        filler_turn_id: str | None = None,
    ) -> bool:
        if not text:
            return False
        async with self._speak_lock:
            if is_filler:
                # Re-check under the lock so filler never interleaves with real turn speech.
                if (
                    filler_turn_id is None
                    or self._active_turn_id != filler_turn_id
                    or self._turn_got_first_chunk
                    or self._turn_started_speaking
                    or filler_turn_id in self._cancelled_turns
                ):
                    return False
                self._heard_tap.ignore_text_once(filler_turn_id, text)
                self._pending_filler_completions += 1
                frame = LLMTextFrame(text=text)
                frame.append_to_context = False
                frame.metadata["vg_filler"] = True
                frame.metadata["vg_system_message"] = True
            else:
                frame = LLMTextFrame(text=text)
                frame.append_to_context = False
                frame.metadata["vg_system_message"] = True

            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(frame)
            await self.push_frame(LLMFullResponseEndFrame())
        await self._push_caption({"type": "caption.system", "text": text})
        return True

    def _cancel_watchdog(self) -> None:
        if self._watchdog_task is not None and not self._watchdog_task.done():
            self._watchdog_task.cancel()
        self._watchdog_task = None

    def _cancel_duration_timer(self) -> None:
        if (
            self._duration_task is not None
            and not self._duration_task.done()
            and self._duration_task is not asyncio.current_task()
        ):
            self._duration_task.cancel()
        self._duration_task = None

    def _start_duration_timer(self) -> None:
        remaining = self._guard.remaining_duration_s()
        if remaining is None or self._duration_task is not None:
            return
        self._duration_task = asyncio.create_task(
            self._session_duration_watchdog(remaining),
            name=f"session-duration-{self._session.session_id}",
        )

    async def _session_duration_watchdog(self, delay_s: float) -> None:
        try:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            if self._stopping or self._session_ending:
                return
            logger.info(
                f"Proactive max_session_duration_s reached for session={self._session.session_id}"
            )
            self._session_ending = True
            self._pending_end_reason = "max_session_duration_reached"
            self._cancel_watchdog()
            await self._cancel_active_turn_locally(notify_agent=True)
            goodbye = self._guard.policy.session_limit_goodbye_text
            if goodbye:
                await self._speak_system_message(goodbye)
            await self._push_caption(
                {"type": "session.ended", "reason": "max_session_duration_reached"}
            )
            await self._store.end(self._session.session_id, "max_session_duration_reached")
            await self._trigger_session_end("max_session_duration_reached")
        except asyncio.CancelledError:
            return

    def _start_watchdog(self, turn_id: str) -> None:
        self._cancel_watchdog()
        self._watchdog_task = asyncio.create_task(
            self._turn_watchdog(turn_id),
            name=f"turn-watchdog-{turn_id}",
        )

    async def _turn_watchdog(self, turn_id: str) -> None:
        try:
            filler_s = self._cfg.slow_filler_s
            timeout_s = self._cfg.turn_timeout_s
            if filler_s > 0:
                await asyncio.sleep(filler_s)
                if (
                    self._active_turn_id == turn_id
                    and not self._turn_got_first_chunk
                    and turn_id not in self._cancelled_turns
                ):
                    logger.warning(
                        f"Agent {self._session.agent_id} slow (> {filler_s}s); playing filler"
                    )
                    await self._speak_system_message(
                        self._cfg.slow_filler_text,
                        is_filler=True,
                        filler_turn_id=turn_id,
                    )

            remaining = max(0.0, timeout_s - max(0.0, filler_s))
            if timeout_s > 0 and remaining > 0:
                await asyncio.sleep(remaining)
                if (
                    self._active_turn_id == turn_id
                    and not self._turn_stream_finished
                    and turn_id not in self._cancelled_turns
                ):
                    logger.error(
                        f"Agent {self._session.agent_id} timed out on {turn_id} (> {timeout_s}s)"
                    )
                    async with self._speak_lock:
                        self._mark_turn_cancelled(turn_id)
                        if self._turn_started_speaking:
                            await self.push_frame(LLMFullResponseEndFrame())
                            self._turn_started_speaking = False
                        self._active_turn_id = None
                        self._pending_filler_completions = 0
                    heard = self._heard_tap.get_heard_text(turn_id)
                    self._heard_tap.clear_turn(turn_id)
                    self._guard.clear_turn(turn_id)
                    await self._safe_send(
                        UserInterrupted(
                            agent_id=self._session.agent_id,
                            session_id=self._session.session_id,
                            seq=self._seq.next(),
                            turn_id=turn_id,
                            heard_text=heard,
                        )
                    )
                    await self._speak_system_message(
                        "Sorry, that took too long to answer. Please try again."
                    )
        except asyncio.CancelledError:
            return

    async def _cancel_active_turn_locally(self, *, notify_agent: bool) -> None:
        """Cleanly close and notify any in-flight turn before overwriting or tearing down."""
        turn_id = self._active_turn_id
        if turn_id is None:
            return
        async with self._speak_lock:
            if self._active_turn_id != turn_id:
                return
            self._mark_turn_cancelled(turn_id)
            self._cancel_watchdog()
            if self._turn_started_speaking:
                await self.push_frame(LLMFullResponseEndFrame())
                self._turn_started_speaking = False
            self._active_turn_id = None
            self._pending_filler_completions = 0

        heard = self._heard_tap.get_heard_text(turn_id)
        if heard:
            await self._store.append_transcript(
                self._session.session_id,
                TranscriptEntry(
                    role="assistant",
                    text=heard,
                    turn_id=turn_id,
                    interrupted=True,
                ),
            )
        self._heard_tap.clear_turn(turn_id)
        self._guard.clear_turn(turn_id)
        if notify_agent:
            await self._safe_send(
                UserInterrupted(
                    agent_id=self._session.agent_id,
                    session_id=self._session.session_id,
                    seq=self._seq.next(),
                    turn_id=turn_id,
                    heard_text=heard,
                )
            )

    async def _handle_agent_disconnect(self, *, had_active_turn: bool = False) -> None:
        """Apply PLAN.md failure rules when the remote agent drops mid-session."""
        if self._stopping or self._session_ending:
            return
        if self._disconnect_handling:
            if had_active_turn:
                await self._speak_system_message(self._cfg.disconnect_apology_text)
            return

        self._disconnect_handling = True
        try:
            active_turn = self._active_turn_id is not None
            if active_turn:
                turn_id = self._active_turn_id
                assert turn_id is not None
                async with self._speak_lock:
                    self._mark_turn_cancelled(turn_id)
                    self._cancel_watchdog()
                    if self._turn_started_speaking:
                        await self.push_frame(LLMFullResponseEndFrame())
                        self._turn_started_speaking = False
                    self._active_turn_id = None
                    self._pending_filler_completions = 0
                self._heard_tap.clear_turn(turn_id)
                self._guard.clear_turn(turn_id)
                await self.push_frame(InterruptionFrame())

            if active_turn or had_active_turn:
                await self._speak_system_message(self._cfg.disconnect_apology_text)

            reconnected = await self._session.wait_reconnected(self._cfg.reconnect_wait_s)
            if reconnected:
                logger.info(
                    f"Agent {self._session.agent_id} reconnected for "
                    f"session {self._session.session_id}"
                )
                await self._push_caption({"type": "status", "status": "agent_reconnected"})
                return

            logger.error(
                f"Agent {self._session.agent_id} failed to reconnect within "
                f"{self._cfg.reconnect_wait_s}s; ending session {self._session.session_id}"
            )
            self._session_ending = True
            self._pending_end_reason = "agent_disconnected"
            await self._speak_system_message(self._cfg.disconnect_goodbye_text)
            await self._push_caption({"type": "session.ended", "reason": "agent_disconnected"})
            await self._store.end(self._session.session_id, "agent_disconnected")
            await self._trigger_session_end("agent_disconnected")
        finally:
            self._disconnect_handling = False

    async def _read_agent_events(self) -> None:
        try:
            async for event in self._session.events():
                if self._stopping:
                    break
                if isinstance(event, Speak):
                    await self._handle_speak(event)
                elif isinstance(event, StopSpeaking):
                    await self._handle_stop_speaking(event)
                elif isinstance(event, ErrorEvent):
                    await self._handle_agent_error(event)
                elif isinstance(event, SessionEnded):
                    ended = await self._handle_agent_session_ended(event)
                    if ended:
                        break
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception(f"Agent event reader crashed for {self._session.session_id}: {exc}")
            if not self._stopping and not self._session_ending:
                self._session_ending = True
                self._pending_end_reason = "agent_reader_error"
                self._cancel_watchdog()
                await self._cancel_active_turn_locally(notify_agent=False)
                await self._speak_system_message(self._cfg.disconnect_goodbye_text)
                await self._push_caption({"type": "session.ended", "reason": "agent_reader_error"})
                with contextlib.suppress(Exception):
                    await self._store.end(self._session.session_id, "agent_reader_error")
                with contextlib.suppress(Exception):
                    await self._trigger_session_end("agent_reader_error")

    async def _handle_speak(self, event: Speak) -> None:
        loop_tripped = False
        async with self._speak_lock:
            # Strict contract rule: drop stale, cancelled, non-active, or post-final speaks
            if (
                event.turn_id in self._cancelled_turns
                or event.turn_id != self._active_turn_id
                or self._turn_stream_finished
            ):
                logger.debug(
                    f"Dropping stale/post-final speak for turn_id={event.turn_id} "
                    f"(active={self._active_turn_id}, finished={self._turn_stream_finished})"
                )
                return

            if not self._turn_got_first_chunk:
                self._turn_got_first_chunk = True
            if not self._turn_started_speaking:
                self._turn_started_speaking = True
                await self.push_frame(LLMFullResponseStartFrame())

            if event.text:
                filtered = self._guard.filter_agent_chunk(event.turn_id, event.text)
                if filtered.truncated:
                    logger.warning(
                        f"Truncated oversized reply for agent={self._session.agent_id} "
                        f"turn={event.turn_id} "
                        f"(cap={self._guard.policy.max_reply_chars_per_turn})"
                    )
                spoken_text = filtered.text
                if spoken_text:
                    self._assistant_turn_chunks.append(spoken_text)
                    # Emit complete sentences as AggregatedTextFrame so Pipecat's TTS
                    # synthesizes immediately without waiting for next-chunk lookahead.
                    if spoken_text.rstrip().endswith((".", "!", "?", "\n")):
                        await self.push_frame(
                            AggregatedTextFrame(text=spoken_text, text_type=TextType.SENTENCE)
                        )
                    else:
                        await self.push_frame(LLMTextFrame(text=spoken_text))
                    await self._push_caption(
                        {
                            "type": "caption.assistant",
                            "turn_id": event.turn_id,
                            "text": spoken_text,
                            "final": event.final,
                        }
                    )

            if event.checkpoint is not None:
                await self._store.set_checkpoint(self._session.session_id, event.checkpoint)

            if event.final:
                self._turn_stream_finished = True
                self._cancel_watchdog()
                if self._turn_started_speaking:
                    await self.push_frame(LLMFullResponseEndFrame())
                    self._turn_started_speaking = False
                loop_tripped = self._guard.finalize_agent_turn(event.turn_id)

        if loop_tripped:
            logger.warning(
                f"Loop breaker tripped for agent={self._session.agent_id} "
                f"session={self._session.session_id}; ending session"
            )
            self._session_ending = True
            self._pending_end_reason = "agent_loop_detected"
            await self._speak_system_message(self._guard.policy.duplicate_reply_fallback_text)
            await self._push_caption({"type": "session.ended", "reason": "agent_loop_detected"})
            await self._store.end(self._session.session_id, "agent_loop_detected")
            await self._trigger_session_end("agent_loop_detected")

    async def _handle_stop_speaking(self, event: StopSpeaking) -> None:
        if event.turn_id != self._active_turn_id:
            return
        async with self._speak_lock:
            if event.turn_id != self._active_turn_id:
                return
            self._mark_turn_cancelled(event.turn_id)
            self._cancel_watchdog()
            if self._turn_started_speaking:
                await self.push_frame(LLMFullResponseEndFrame())
                self._turn_started_speaking = False
            self._active_turn_id = None
            self._pending_filler_completions = 0
        self._heard_tap.clear_turn(event.turn_id)
        self._guard.clear_turn(event.turn_id)
        await self.push_frame(InterruptionFrame())

    async def _handle_agent_error(self, event: ErrorEvent) -> None:
        if event.code == "agent_disconnected":
            await self._handle_agent_disconnect()
            return
        logger.warning(
            f"Agent error ({self._session.agent_id}, retryable={event.retryable}): "
            f"{event.code} - {event.message}"
        )
        if event.turn_id and event.turn_id == self._active_turn_id:
            async with self._speak_lock:
                if event.turn_id == self._active_turn_id:
                    self._mark_turn_cancelled(event.turn_id)
                    self._cancel_watchdog()
                    if self._turn_started_speaking:
                        await self.push_frame(LLMFullResponseEndFrame())
                        self._turn_started_speaking = False
                    self._active_turn_id = None
                    self._pending_filler_completions = 0
            self._heard_tap.clear_turn(event.turn_id)
            self._guard.clear_turn(event.turn_id)
            await self._speak_system_message(
                "Sorry, I ran into a problem answering that. Could you repeat?"
            )

    async def _handle_agent_session_ended(self, event: SessionEnded) -> bool:
        if not self._guard.can_agent_end_session():
            logger.warning(
                f"Blocked session.ended from agent={self._session.agent_id} "
                "(allow_agent_end_session=False)"
            )
            return False
        self._session_ending = True
        self._pending_end_reason = event.reason
        self._cancel_watchdog()
        await self._push_caption({"type": "session.ended", "reason": event.reason})
        await self._store.end(self._session.session_id, event.reason)
        await self._trigger_session_end(event.reason)
        return True

    def _extract_latest_user_text(self, frame: LLMContextFrame) -> str | None:
        msgs = frame.context.get_messages()
        user_msgs = [m for m in msgs if m.get("role") == "user"]
        if not user_msgs or len(user_msgs) <= self._last_user_msg_count:
            return None
        self._last_user_msg_count = len(user_msgs)
        content = user_msgs[-1].get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            return " ".join(parts).strip()
        return str(content).strip()

    async def _start_turn(self, text: str) -> None:
        if not text or self._session_ending or self._stopping:
            return
        verdict = self._guard.check_user_input(text)
        if verdict.action == "drop":
            logger.debug(f"Policy dropped user turn (reason={verdict.reason}, chars={len(text)})")
            if self._tracer is not None:
                self._tracer.discard_current()
            return
        if verdict.action == "warn_and_skip":
            logger.info(
                f"Policy skipped turn ({verdict.reason}) for session={self._session.session_id}"
            )
            if verdict.speak_text:
                await self._speak_system_message(verdict.speak_text)
            return
        if verdict.action == "end_session":
            logger.info(f"Policy ending session={self._session.session_id} reason={verdict.reason}")
            self._session_ending = True
            self._pending_end_reason = verdict.reason
            await self._cancel_active_turn_locally(notify_agent=True)
            turn_id = f"turn-{uuid.uuid4().hex[:10]}"
            if self._tracer is not None:
                self._tracer.set_active_turn_id(turn_id)
            if verdict.speak_text:
                await self._speak_system_message(verdict.speak_text)
            await self._push_caption({"type": "session.ended", "reason": verdict.reason})
            await self._store.end(self._session.session_id, verdict.reason)
            await self._trigger_session_end(verdict.reason)
            return

        # Cleanly cancel & notify any prior active turn before overwriting `_active_turn_id`.
        if self._active_turn_id is not None:
            await self._cancel_active_turn_locally(notify_agent=True)

        turn_id = f"turn-{uuid.uuid4().hex[:10]}"
        self._active_turn_id = turn_id
        self._turn_started_speaking = False
        self._turn_stream_finished = False
        self._turn_got_first_chunk = False
        self._pending_filler_completions = 0
        self._assistant_turn_chunks = []
        self._heard_tap.start_turn(turn_id)
        if self._tracer is not None:
            self._tracer.set_active_turn_id(turn_id)

        await self._store.append_transcript(
            self._session.session_id,
            TranscriptEntry(role="user", text=text, turn_id=turn_id),
        )
        await self._push_caption(
            {"type": "caption.user", "turn_id": turn_id, "text": text, "final": True}
        )
        self._start_watchdog(turn_id)
        sent = await self._safe_send(
            TranscriptFinal(
                agent_id=self._session.agent_id,
                session_id=self._session.session_id,
                seq=self._seq.next(),
                turn_id=turn_id,
                text=text,
            )
        )
        if not sent:
            self._cancel_watchdog()
            self._mark_turn_cancelled(turn_id)
            self._active_turn_id = None
            self._heard_tap.clear_turn(turn_id)
            self._guard.clear_turn(turn_id)
            await self._handle_agent_disconnect(had_active_turn=True)

    async def _handle_interruption(self) -> None:
        turn_id = self._active_turn_id
        if turn_id is None:
            self._pending_filler_completions = 0
            return
        async with self._speak_lock:
            if self._active_turn_id != turn_id:
                return
            self._mark_turn_cancelled(turn_id)
            self._cancel_watchdog()
            self._turn_started_speaking = False
            self._active_turn_id = None
            self._pending_filler_completions = 0

        # Strictly use HeardTextTap on interruption so only heard sentences are recorded.
        heard = self._heard_tap.get_heard_text(turn_id)
        if heard:
            await self._store.append_transcript(
                self._session.session_id,
                TranscriptEntry(
                    role="assistant",
                    text=heard,
                    turn_id=turn_id,
                    interrupted=True,
                ),
            )
        self._heard_tap.clear_turn(turn_id)
        self._guard.clear_turn(turn_id)
        await self._safe_send(
            UserInterrupted(
                agent_id=self._session.agent_id,
                session_id=self._session.session_id,
                seq=self._seq.next(),
                turn_id=turn_id,
                heard_text=heard,
            )
        )
        await self._push_caption(
            {"type": "turn.interrupted", "turn_id": turn_id, "heard_text": heard}
        )

    async def _handle_bot_stopped_speaking(self) -> None:
        if self._pending_filler_completions > 0:
            self._pending_filler_completions -= 1
            return
        turn_id = self._active_turn_id
        if turn_id is None or turn_id in self._cancelled_turns:
            return
        if not self._turn_stream_finished:
            return
        self._active_turn_id = None
        # On non-interrupted completion, save the complete finalized assistant turn text
        # directly rather than racing HeardTextTap across downstream frame propagation.
        full_text = " ".join(c.strip() for c in self._assistant_turn_chunks if c.strip())
        if not full_text:
            full_text = self._heard_tap.get_heard_text(turn_id)
        if full_text:
            await self._store.append_transcript(
                self._session.session_id,
                TranscriptEntry(
                    role="assistant",
                    text=full_text,
                    turn_id=turn_id,
                    interrupted=False,
                ),
            )
        self._heard_tap.clear_turn(turn_id)
        await self._safe_send(
            PlaybackFinished(
                agent_id=self._session.agent_id,
                session_id=self._session.session_id,
                seq=self._seq.next(),
                turn_id=turn_id,
            )
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            if self._reader_task is None:
                self._reader_task = asyncio.create_task(
                    self._read_agent_events(),
                    name=f"agent-reader-{self._session.session_id}",
                )
            self._start_duration_timer()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, EndFrame | CancelFrame):
            await self._shutdown("pipeline_ended")
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            await self._handle_interruption()
            await self.push_frame(frame, direction)
            if self._session_ending and self._on_session_end is not None:
                await self._on_session_end(self._pending_end_reason or "session_ended")
            return

        if isinstance(frame, InterimTranscriptionFrame):
            if frame.text.strip():
                await self._safe_send(
                    TranscriptPartial(
                        agent_id=self._session.agent_id,
                        session_id=self._session.session_id,
                        seq=self._seq.next(),
                        text=frame.text,
                    )
                )
                await self._push_caption(
                    {"type": "caption.user", "text": frame.text, "final": False}
                )
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMContextFrame):
            user_text = self._extract_latest_user_text(frame)
            if user_text:
                await self._start_turn(user_text)
            return

        if isinstance(frame, BotStoppedSpeakingFrame):
            await self._handle_bot_stopped_speaking()
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

    async def _shutdown(self, reason: str) -> None:
        if self._stopping:
            return
        self._stopping = True
        self._cancel_watchdog()
        self._cancel_duration_timer()
        try:
            with contextlib.suppress(Exception):
                await self._session.send(
                    SessionEnded(
                        agent_id=self._session.agent_id,
                        session_id=self._session.session_id,
                        seq=self._seq.next(),
                        reason=reason,
                    )
                )
            with contextlib.suppress(Exception):
                await self._session.close(reason)
        finally:
            if (
                self._reader_task is not None
                and not self._reader_task.done()
                and self._reader_task is not asyncio.current_task()
            ):
                self._reader_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._reader_task
