"""Pipecat FrameProcessor bridging pipeline frames to `AgentSession` v1 events."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Awaitable, Callable

from loguru import logger
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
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

from voice_gateway.bridge.base import AgentSession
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


class AgentBridgeProcessor(FrameProcessor):
    """Replaces an LLM service inside the Pipecat pipeline.

    - Converts user turns (`LLMContextFrame`) into `transcript.final` events.
    - Forwards `InterimTranscriptionFrame` as `transcript.partial` + live browser captions.
    - Streams `speak` chunks from the agent into `LLMFullResponseStartFrame` ->
      `LLMTextFrame`... -> `LLMFullResponseEndFrame` so TTS synthesizes sentence-by-sentence.
    - Drops any `speak` whose `turn_id` was cancelled or is no longer active.
    - Handles `InterruptionFrame` -> cancels active turn, emits `user.interrupted` with
      `heard_text` collected by `HeardTextTap`.
    - Handles `stop_speaking`, slow-agent filler (2s), turn timeout (15s), and mid-turn
      agent disconnect + 10s reconnect wait + fallback apology/goodbye.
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

        # seq 1 was used by SessionStarted in open_session
        self._seq = SequenceGenerator(start=1)
        self._active_turn_id: str | None = None
        self._turn_started_speaking: bool = False
        self._turn_stream_finished: bool = False
        self._turn_got_first_chunk: bool = False
        self._cancelled_turns: set[str] = set()
        self._last_user_msg_count: int = 0
        self._assistant_turn_chunks: list[str] = []

        self._reader_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._stopping = False
        self._session_ending = False
        self._pending_end_reason: str | None = None

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn_id

    @property
    def cancelled_turns(self) -> frozenset[str]:
        return frozenset(self._cancelled_turns)

    async def _push_caption(self, payload: dict) -> None:
        if not self._emit_captions:
            return
        await self.push_frame(OutputTransportMessageUrgentFrame(message=payload))

    async def _speak_system_message(self, text: str) -> None:
        if not text:
            return
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame(text=text))
        await self.push_frame(LLMFullResponseEndFrame())
        await self._push_caption({"type": "caption.system", "text": text})

    def _cancel_watchdog(self) -> None:
        if self._watchdog_task is not None and not self._watchdog_task.done():
            self._watchdog_task.cancel()
        self._watchdog_task = None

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
                    await self._speak_system_message(self._cfg.slow_filler_text)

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
                    self._cancelled_turns.add(turn_id)
                    if self._turn_started_speaking:
                        await self.push_frame(LLMFullResponseEndFrame())
                        self._turn_started_speaking = False
                    self._active_turn_id = None
                    await self._session.send(
                        UserInterrupted(
                            agent_id=self._session.agent_id,
                            session_id=self._session.session_id,
                            seq=self._seq.next(),
                            turn_id=turn_id,
                            heard_text=self._heard_tap.get_heard_text(turn_id),
                        )
                    )
                    await self._speak_system_message(
                        "Sorry, that took too long to answer. Please try again."
                    )
        except asyncio.CancelledError:
            return

    async def _handle_agent_disconnect(self) -> None:
        """Apply PLAN.md failure rules when the remote agent drops mid-session."""
        if self._stopping:
            return
        if self._active_turn_id is not None:
            turn_id = self._active_turn_id
            self._cancelled_turns.add(turn_id)
            self._cancel_watchdog()
            if self._turn_started_speaking:
                await self.push_frame(LLMFullResponseEndFrame())
                self._turn_started_speaking = False
            self._active_turn_id = None
            await self.push_frame(InterruptionFrame())
            await self._speak_system_message(self._cfg.disconnect_apology_text)

        reconnected = await self._session.wait_reconnected(self._cfg.reconnect_wait_s)
        if reconnected:
            logger.info(
                f"Agent {self._session.agent_id} reconnected for session {self._session.session_id}"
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
        if self._on_session_end is not None:
            await self._on_session_end("agent_disconnected")
        else:
            await self.push_frame(EndFrame())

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
                    await self._handle_agent_session_ended(event)
                    break
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception(f"Agent event reader crashed for {self._session.session_id}: {exc}")

    async def _handle_speak(self, event: Speak) -> None:
        # Strict contract rule: drop any `speak` for a cancelled or non-active turn_id
        if event.turn_id in self._cancelled_turns or event.turn_id != self._active_turn_id:
            logger.debug(
                f"Dropping stale speak for turn_id={event.turn_id} (active={self._active_turn_id})"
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
                    f"turn={event.turn_id} (cap={self._guard.policy.max_reply_chars_per_turn})"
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
            if self._guard.finalize_agent_turn(event.turn_id):
                logger.warning(
                    f"Loop breaker tripped for agent={self._session.agent_id} "
                    f"session={self._session.session_id}; ending session"
                )
                self._session_ending = True
                self._pending_end_reason = "agent_loop_detected"
                await self._speak_system_message(self._guard.policy.duplicate_reply_fallback_text)
                await self._push_caption({"type": "session.ended", "reason": "agent_loop_detected"})
                await self._store.end(self._session.session_id, "agent_loop_detected")
                if self._on_session_end is not None:
                    await self._on_session_end("agent_loop_detected")
                else:
                    await self.push_frame(EndFrame())

    async def _handle_stop_speaking(self, event: StopSpeaking) -> None:
        if event.turn_id != self._active_turn_id:
            return
        self._cancelled_turns.add(event.turn_id)
        self._cancel_watchdog()
        if self._turn_started_speaking:
            await self.push_frame(LLMFullResponseEndFrame())
            self._turn_started_speaking = False
        self._active_turn_id = None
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
            self._cancelled_turns.add(event.turn_id)
            self._cancel_watchdog()
            if self._turn_started_speaking:
                await self.push_frame(LLMFullResponseEndFrame())
                self._turn_started_speaking = False
            self._active_turn_id = None
            await self._speak_system_message(
                "Sorry, I ran into a problem answering that. Could you repeat?"
            )

    async def _handle_agent_session_ended(self, event: SessionEnded) -> None:
        if not self._guard.can_agent_end_session():
            logger.warning(
                f"Blocked session.ended from agent={self._session.agent_id} "
                "(allow_agent_end_session=False)"
            )
            return
        self._session_ending = True
        self._pending_end_reason = event.reason
        self._cancel_watchdog()
        await self._push_caption({"type": "session.ended", "reason": event.reason})
        await self._store.end(self._session.session_id, event.reason)
        if self._on_session_end is not None:
            await self._on_session_end(event.reason)
        else:
            await self.push_frame(EndFrame())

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
            logger.debug(f"Policy dropped user turn ({verdict.reason}): {text!r}")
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
            turn_id = f"turn-{uuid.uuid4().hex[:10]}"
            if self._tracer is not None:
                self._tracer.set_active_turn_id(turn_id)
            if verdict.speak_text:
                await self._speak_system_message(verdict.speak_text)
            await self._push_caption({"type": "session.ended", "reason": verdict.reason})
            await self._store.end(self._session.session_id, verdict.reason)
            if self._on_session_end is not None:
                await self._on_session_end(verdict.reason)
            else:
                await self.push_frame(EndFrame())
            return

        turn_id = f"turn-{uuid.uuid4().hex[:10]}"
        self._active_turn_id = turn_id
        self._turn_started_speaking = False
        self._turn_stream_finished = False
        self._turn_got_first_chunk = False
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
        await self._session.send(
            TranscriptFinal(
                agent_id=self._session.agent_id,
                session_id=self._session.session_id,
                seq=self._seq.next(),
                turn_id=turn_id,
                text=text,
            )
        )

    async def _handle_interruption(self) -> None:
        turn_id = self._active_turn_id
        if turn_id is None:
            return
        self._cancelled_turns.add(turn_id)
        self._cancel_watchdog()
        self._turn_started_speaking = False
        self._active_turn_id = None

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
        await self._session.send(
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
        turn_id = self._active_turn_id
        if turn_id is None or turn_id in self._cancelled_turns:
            return
        if not self._turn_stream_finished:
            return
        self._active_turn_id = None
        heard = self._heard_tap.get_heard_text(turn_id) or " ".join(
            c.strip() for c in self._assistant_turn_chunks if c.strip()
        )
        if heard:
            await self._store.append_transcript(
                self._session.session_id,
                TranscriptEntry(role="assistant", text=heard, turn_id=turn_id, interrupted=False),
            )
        self._heard_tap.clear_turn(turn_id)
        await self._session.send(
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
                await self._session.send(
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
        with contextlib.suppress(Exception):
            await self._session.send(
                SessionEnded(
                    agent_id=self._session.agent_id,
                    session_id=self._session.session_id,
                    seq=self._seq.next(),
                    reason=reason,
                )
            )
        await self._session.close(reason)
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
