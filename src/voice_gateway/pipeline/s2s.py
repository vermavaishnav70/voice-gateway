"""Gate 7: speech-to-speech (S2S) voice mode behind the same agent contract.

The cascade path is `STT -> AgentBridgeProcessor -> TTS`. The S2S path replaces STT, TTS and
turn handling with one realtime audio model (Gemini Live). Agents stay plain text agents:
the realtime model calls an `ask_agent` tool for each user turn, the gateway forwards that
turn to the agent as `transcript.final`, collects the agent's `speak` chunks, applies the same
Layer 1 guardrails and returns the text, which the realtime model then speaks.

Hardening additions:
- `ContextWindowCompressionParams(enabled=True)` in `build_live_service()` so long calls
  don't hit Gemini Live's ~15-min context limit.
- Full disconnect/reconnect wait + apology/goodbye handling in `AgentTurnRelay` mirroring
  cascade mode, plus guarded `session.send()` / `session.close()`.
- Immediate grace-timer arming whenever `pending_end_reason` is set (even if Gemini emits
  no audio or `SessionEnded` arrives between turns) and proactive `max_session_duration_s`.
- Bounded LRU frame-id cache, bounded `completed_turns`, async rotating JSONL writer,
  `ProviderHealthRegistry` error recording on `S2STurnTracer`, and `ProcessorUnusablePolicy.END`
  with `on_pipeline_error` handling.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    EndWorkerFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import BaseTransport

from voice_gateway.bridge.base import AgentSession, AgentUnavailable
from voice_gateway.config import AgentPolicyConfig, BridgeConfig, GatewayConfig, S2SConfig, Secrets
from voice_gateway.contract.events import (
    ErrorEvent,
    PlaybackFinished,
    SequenceGenerator,
    SessionEnded,
    Speak,
    StopSpeaking,
    TranscriptFinal,
    UserInterrupted,
)
from voice_gateway.pipeline.agent_processor import sanitize_caption_payload
from voice_gateway.pipeline.builder import (
    DEFAULT_IDLE_TIMEOUT_SECS,
    _push_terminal_error_captions,
    create_vad_analyzer,
    install_safe_datachannel_guard,
    make_datachannel_backpressure_checker,
)
from voice_gateway.pipeline.guardrails import SessionPolicyGuard
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.providers.failover import ProviderHealthRegistry
from voice_gateway.session.models import TranscriptEntry
from voice_gateway.session.store import SessionStore
from voice_gateway.tracing.turn_tracer import (
    DEFAULT_BACKUP_COUNT,
    DEFAULT_MAX_COMPLETED_TURNS,
    DEFAULT_MAX_LOG_BYTES,
    DEFAULT_SEEN_CACHE_SIZE,
    BoundedFrameIdCache,
    TurnTiming,
    _ms_between,
    get_jsonl_writer,
)

_TURN_TIMEOUT_TEXT = "Sorry, that took too long to answer. Please try again."
_AGENT_ERROR_TEXT = "Sorry, I ran into a problem answering that. Could you repeat?"


@dataclass
class RelayResult:
    """Outcome of one relayed user turn, returned to the realtime model as tool output."""

    reply: str
    action: str = "reply"  # "reply" | "silent" | "end"
    end_reason: str | None = None
    turn_id: str | None = None

    def to_tool_payload(self) -> dict[str, Any]:
        return {"reply": self.reply, "action": self.action}


class S2STurnTracer(BaseObserver):
    """Per-turn latency for S2S, written to the same `turns.jsonl` as the cascade.

    Stage meaning in S2S (so a combined report stays readable):
    - `agent_first_ms`: tool call received -> agent reply complete (agent time, reported apart).
    - `tts_first_audio_ms`: reply handed to the realtime model -> first audio frame out.
    - `total_e2e_ms`: end of user speech (VAD stop) -> first reply audio.
    - `endpointing_ms`, `stt_final_ms`, `first_partial_ms`: not separable in S2S (left empty).
    """

    def __init__(
        self,
        *,
        session_id: str,
        agent_id: str,
        output_path: Path | None = None,
        log_transcripts: bool = True,
        health: ProviderHealthRegistry | None = None,
        clock: Callable[[], float] | None = None,
        max_completed_turns: int = DEFAULT_MAX_COMPLETED_TURNS,
        max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
        log_backup_count: int = DEFAULT_BACKUP_COUNT,
    ) -> None:
        super().__init__()
        self._session_id = session_id
        self._agent_id = agent_id
        self._output_path = output_path
        self._writer = (
            get_jsonl_writer(
                output_path,
                max_bytes=max_log_bytes,
                backup_count=log_backup_count,
            )
            if output_path is not None
            else None
        )
        self._log_transcripts = log_transcripts
        self._health = health
        self._clock = clock or time.perf_counter
        self.completed_turns: deque[TurnTiming] = deque(maxlen=max(1, max_completed_turns))
        self._seen = BoundedFrameIdCache(maxsize=DEFAULT_SEEN_CACHE_SIZE)
        self._seq = 0
        self._reset()

    def _reset(self) -> None:
        self._t_vad_stop: float | None = None
        self._t_tool_start: float | None = None
        self._t_tool_end: float | None = None
        self._t_first_audio: float | None = None
        self._t_interrupted: float | None = None
        self._t_silence: float | None = None
        self._turn_id: str | None = None
        self._user_text = ""
        self._reply = ""
        self._interrupted = False

    # --- hooks called by the relay -------------------------------------------------
    def on_tool_start(self, turn_id: str, user_text: str) -> None:
        # A new tool call before the previous turn finished playing closes the old one first.
        if self._t_tool_end is not None:
            self._record_and_flush()
        self._turn_id = turn_id
        self._user_text = user_text
        self._t_tool_start = self._clock()

    def on_tool_end(self, reply: str) -> None:
        self._reply = reply
        self._t_tool_end = self._clock()

    def discard_current(self) -> None:
        self._reset()

    # --- observer ----------------------------------------------------------------------
    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if self._seen.add_and_check_seen(frame.id):
            return
        now = self._clock()

        if isinstance(frame, EndFrame | CancelFrame):
            if type(data.destination).__name__ == "PipelineSink":
                self._record_and_flush()
                if self._writer is not None:
                    await self._writer.aflush()
            return

        if isinstance(frame, ErrorFrame) and self._health is not None:
            prov_name = frame.processor.name if frame.processor else "unknown"
            is_timeout = (
                isinstance(frame.exception, TimeoutError)
                or "timeout" in (frame.error or "").lower()
            )
            is_permanent = bool(
                frame.fatal or (frame.processor is not None and not frame.processor.is_usable)
            )
            self._health.record_error(
                prov_name,
                is_timeout=is_timeout,
                trip_circuit=is_permanent,
            )
            return

        if isinstance(frame, VADUserStartedSpeakingFrame):
            if self._interrupted and self._t_tool_start is not None:
                self._record_and_flush()
            if self._t_tool_end is None:
                self._t_vad_stop = None
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._t_tool_end is None:
                self._t_vad_stop = now
        elif isinstance(frame, TTSAudioRawFrame):
            if self._health is not None:
                src_name = getattr(data.source, "name", None)
                if isinstance(src_name, str) and src_name:
                    self._health.record_success(src_name)
            if self._t_tool_end is not None and self._t_first_audio is None:
                self._t_first_audio = now
        elif isinstance(frame, InterruptionFrame):
            if self._t_first_audio is not None and self._t_interrupted is None:
                self._interrupted = True
                self._t_interrupted = now
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if self._interrupted and self._t_interrupted is not None:
                self._t_silence = now
            self._record_and_flush()

    def _record_and_flush(self) -> None:
        if self._t_tool_start is None:
            return
        self._seq += 1
        anchor = self._t_vad_stop or self._t_tool_start
        record = TurnTiming(
            session_id=self._session_id,
            agent_id=self._agent_id,
            turn_id=self._turn_id or f"turn-{self._seq}",
            timestamp=_utc_iso(),
            n_words=len(self._user_text.split()) if self._user_text else 0,
            interrupted=self._interrupted,
            user_text=self._user_text if self._log_transcripts else None,
            assistant_text=self._reply if self._log_transcripts else None,
            agent_first_ms=_ms_between(self._t_tool_start, self._t_tool_end),
            tts_first_audio_ms=_ms_between(self._t_tool_end, self._t_first_audio),
            total_e2e_ms=_ms_between(anchor, self._t_first_audio),
            interruption_to_silence_ms=_ms_between(self._t_interrupted, self._t_silence),
            voice_mode="s2s",
        )
        self.completed_turns.append(record)
        if self._writer is not None:
            self._writer.enqueue(json.dumps(record.to_dict(), ensure_ascii=False))
        self._reset()

    def flush_pending(self) -> None:
        """Flush any in-flight turn and drain the async writer on teardown."""
        self._record_and_flush()
        if self._writer is not None:
            self._writer.flush()


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


class AgentTurnRelay:
    """Runs agent turns for the realtime model over an `AgentSession`.

    One instance per voice session. Owns the single reader of `session.events()`.
    """

    def __init__(
        self,
        *,
        session: AgentSession,
        store: SessionStore,
        heard_tap: HeardTextTap,
        bridge_config: BridgeConfig,
        policy: AgentPolicyConfig | None = None,
        tracer: S2STurnTracer | None = None,
        tool_timeout_s: float | None = None,
        on_caption: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_pending_end: Callable[[str], None] | None = None,
    ) -> None:
        self._session = session
        self._store = store
        self._heard_tap = heard_tap
        self._cfg = bridge_config
        self._guard = SessionPolicyGuard(policy or AgentPolicyConfig())
        self._tracer = tracer
        self._on_caption = on_caption
        self._on_pending_end = on_pending_end
        self._timeout_s = (
            tool_timeout_s if tool_timeout_s is not None else bridge_config.turn_timeout_s
        )
        self._seq = SequenceGenerator(start=1)
        self._queues: dict[str, asyncio.Queue[Speak | ErrorEvent | None]] = {}
        self._reader: asyncio.Task[None] | None = None
        self._idle_disconnect_task: asyncio.Task[None] | None = None
        self._stopping = False
        self._active_turn_id: str | None = None
        self._active_reply: str = ""
        self._reply_finished = False
        self.pending_end_reason: str | None = None

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn_id

    @property
    def guard(self) -> SessionPolicyGuard:
        return self._guard

    def set_on_pending_end(self, callback: Callable[[str], None] | None) -> None:
        self._on_pending_end = callback
        if callback is not None and self.pending_end_reason is not None:
            callback(self.pending_end_reason)

    def _set_pending_end(self, reason: str) -> None:
        if self.pending_end_reason is None:
            self.pending_end_reason = reason
        if self._on_pending_end is not None:
            self._on_pending_end(self.pending_end_reason)

    def start(self) -> None:
        if self._reader is None:
            self._reader = asyncio.create_task(
                self._read_events(), name=f"s2s-agent-reader-{self._session.session_id}"
            )

    async def _handle_idle_disconnect(self) -> None:
        """Handle agent disconnect occurring between turns (mirroring cascade mode)."""
        try:
            reconnected = await self._session.wait_reconnected(self._cfg.reconnect_wait_s)
            if self._stopping or self.pending_end_reason is not None:
                return
            if reconnected:
                logger.info(
                    f"S2S agent {self._session.agent_id} reconnected for {self._session.session_id}"
                )
                await self._emit_caption({"type": "status", "status": "agent_reconnected"})
                return
            logger.error(
                f"S2S agent {self._session.agent_id} failed to reconnect within "
                f"{self._cfg.reconnect_wait_s}s; ending {self._session.session_id}"
            )
            await self._emit_caption(
                {"type": "caption.system", "text": self._cfg.disconnect_goodbye_text}
            )
            self._set_pending_end("agent_disconnected")
        except asyncio.CancelledError:
            return
        finally:
            if self._idle_disconnect_task is asyncio.current_task():
                self._idle_disconnect_task = None

    async def _read_events(self) -> None:
        try:
            async for event in self._session.events():
                if self._stopping:
                    break
                if isinstance(event, Speak):
                    q = self._queues.get(event.turn_id)
                    if q is not None:
                        q.put_nowait(event)
                    else:
                        logger.debug(f"S2S dropping stale speak for turn {event.turn_id}")
                elif isinstance(event, StopSpeaking):
                    q = self._queues.get(event.turn_id)
                    if q is not None:
                        q.put_nowait(None)
                elif isinstance(event, ErrorEvent):
                    if event.code == "agent_disconnected":
                        logger.warning(f"S2S agent disconnected for {self._session.session_id}")
                        # Wake ALL pending turn queues immediately (turn_id is often None).
                        if self._queues:
                            for q in list(self._queues.values()):
                                q.put_nowait(event)
                        elif (
                            self._idle_disconnect_task is None or self._idle_disconnect_task.done()
                        ):
                            self._idle_disconnect_task = asyncio.create_task(
                                self._handle_idle_disconnect(),
                                name=f"s2s-reconnect-{self._session.session_id}",
                            )
                    elif event.turn_id and event.turn_id in self._queues:
                        self._queues[event.turn_id].put_nowait(event)
                    else:
                        logger.warning(f"S2S agent error ({event.code}): {event.message}")
                elif isinstance(event, SessionEnded):
                    if self._guard.can_agent_end_session():
                        self._set_pending_end(event.reason or "agent_ended")
                        break
                    logger.warning(
                        f"S2S blocked session.ended from agent={self._session.agent_id} "
                        "(allow_agent_end_session=False)"
                    )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception(f"S2S agent reader crashed for {self._session.session_id}: {exc}")
            if not self._stopping:
                fatal_err = ErrorEvent(
                    agent_id=self._session.agent_id,
                    session_id=self._session.session_id,
                    seq=0,
                    code="agent_reader_error",
                    message=str(exc),
                    retryable=False,
                )
                for q in list(self._queues.values()):
                    q.put_nowait(fatal_err)
                self._set_pending_end("agent_reader_error")

    async def _emit_caption(self, payload: dict[str, Any]) -> None:
        if self._on_caption is not None:
            with contextlib.suppress(Exception):
                await self._on_caption(sanitize_caption_payload(payload))

    async def _handle_mid_turn_disconnect(self, turn_id: str) -> RelayResult:
        """Mirror cascade disconnect/reconnect/apology/goodbye rules during an active turn."""
        self._queues.pop(turn_id, None)
        self._guard.clear_turn(turn_id)
        self._heard_tap.clear_turn(turn_id)
        self._active_turn_id = None
        self._reply_finished = False

        await self._emit_caption(
            {"type": "caption.system", "text": self._cfg.disconnect_apology_text}
        )
        reconnected = await self._session.wait_reconnected(self._cfg.reconnect_wait_s)
        if reconnected:
            logger.info(
                f"S2S agent {self._session.agent_id} reconnected mid-turn for "
                f"{self._session.session_id}"
            )
            await self._emit_caption({"type": "status", "status": "agent_reconnected"})
            if self._tracer is not None:
                self._tracer.on_tool_end(self._cfg.disconnect_apology_text)
            return RelayResult(
                reply=self._cfg.disconnect_apology_text,
                action="reply",
                turn_id=turn_id,
            )

        logger.error(
            f"S2S agent {self._session.agent_id} failed to reconnect within "
            f"{self._cfg.reconnect_wait_s}s; ending {self._session.session_id}"
        )
        goodbye = self._cfg.disconnect_goodbye_text
        await self._emit_caption({"type": "caption.system", "text": goodbye})
        self._set_pending_end("agent_disconnected")
        if self._tracer is not None:
            self._tracer.on_tool_end(goodbye)
        return RelayResult(
            reply=goodbye,
            action="end",
            end_reason="agent_disconnected",
            turn_id=turn_id,
        )

    async def ask(self, user_text: str) -> RelayResult:
        """Forward one user turn to the agent and return the guarded reply text."""
        if self.pending_end_reason is not None or self._stopping:
            return RelayResult(reply="", action="silent")
        self.start()
        text = (user_text or "").strip()
        verdict = self._guard.check_user_input(text)
        if verdict.action == "drop":
            if self._tracer is not None:
                self._tracer.discard_current()
            return RelayResult(reply="", action="silent")
        if verdict.action == "warn_and_skip":
            warn_text = verdict.speak_text or ""
            if warn_text:
                await self._emit_caption({"type": "caption.system", "text": warn_text})
            return RelayResult(reply=warn_text, action="reply")
        if verdict.action == "end_session":
            goodbye = verdict.speak_text or ""
            if goodbye:
                await self._emit_caption({"type": "caption.system", "text": goodbye})
            self._set_pending_end(verdict.reason)
            return RelayResult(reply=goodbye, action="end", end_reason=verdict.reason)

        # Clean up any prior unfinished active turn before overwriting
        if self._active_turn_id is not None and not self._reply_finished:
            prev_tid = self._active_turn_id
            self._queues.pop(prev_tid, None)
            self._guard.clear_turn(prev_tid)
            self._heard_tap.clear_turn(prev_tid)
            await self._send_interrupted(prev_tid, heard="")

        turn_id = f"turn-{uuid.uuid4().hex[:10]}"
        self._active_turn_id = turn_id
        self._active_reply = ""
        self._reply_finished = False
        self._heard_tap.start_turn(turn_id)
        queue: asyncio.Queue[Speak | ErrorEvent | None] = asyncio.Queue()
        self._queues[turn_id] = queue
        if self._tracer is not None:
            self._tracer.on_tool_start(turn_id, text)
        await self._store.append_transcript(
            self._session.session_id, TranscriptEntry(role="user", text=text, turn_id=turn_id)
        )
        await self._emit_caption(
            {"type": "caption.user", "turn_id": turn_id, "text": text, "final": True}
        )
        try:
            await self._session.send(
                TranscriptFinal(
                    agent_id=self._session.agent_id,
                    session_id=self._session.session_id,
                    seq=self._seq.next(),
                    turn_id=turn_id,
                    text=text,
                )
            )
        except (AgentUnavailable, Exception) as exc:
            logger.warning(
                f"S2S failed sending transcript.final for {self._session.session_id}: {exc}"
            )
            return await self._handle_mid_turn_disconnect(turn_id)

        parts: list[str] = []
        try:
            deadline = time.monotonic() + max(0.1, self._timeout_s)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                item = await asyncio.wait_for(queue.get(), timeout=remaining)
                if item is None:  # agent withdrew its reply (stop_speaking)
                    break
                if isinstance(item, ErrorEvent):
                    if item.code == "agent_disconnected":
                        return await self._handle_mid_turn_disconnect(turn_id)
                    logger.warning(f"S2S agent error {item.code}: {item.message}")
                    self._guard.clear_turn(turn_id)
                    if item.code == "agent_reader_error":
                        return RelayResult(
                            reply=self._cfg.disconnect_goodbye_text,
                            action="end",
                            end_reason="agent_reader_error",
                            turn_id=turn_id,
                        )
                    return await self._finish(turn_id, [], fallback=_AGENT_ERROR_TEXT, record=False)
                if item.text:
                    filtered = self._guard.filter_agent_chunk(turn_id, item.text)
                    if filtered.text:
                        parts.append(filtered.text)
                if item.checkpoint is not None:
                    await self._store.set_checkpoint(self._session.session_id, item.checkpoint)
                if item.final:
                    break
        except TimeoutError:
            logger.error(f"S2S agent timed out on {turn_id} (> {self._timeout_s}s)")
            self._guard.clear_turn(turn_id)
            await self._send_interrupted(turn_id, heard="")
            return await self._finish(turn_id, [], fallback=_TURN_TIMEOUT_TEXT, record=False)
        except asyncio.CancelledError:
            # Realtime model was interrupted while we were waiting for the agent.
            await self._send_interrupted(turn_id, heard="")
            self._queues.pop(turn_id, None)
            self._guard.clear_turn(turn_id)
            self._heard_tap.clear_turn(turn_id)
            self._active_turn_id = None
            if self._tracer is not None:
                self._tracer.discard_current()
            raise

        return await self._finish(turn_id, parts)

    async def _finish(
        self,
        turn_id: str,
        parts: list[str],
        *,
        fallback: str | None = None,
        record: bool = True,
    ) -> RelayResult:
        self._queues.pop(turn_id, None)
        reply = " ".join(p.strip() for p in parts if p.strip()) or (fallback or "")
        self._active_reply = reply
        self._reply_finished = True
        if record:
            loop_tripped = self._guard.finalize_agent_turn(turn_id)
        else:
            self._guard.clear_turn(turn_id)
            loop_tripped = False
        if loop_tripped:
            logger.warning(f"S2S loop breaker tripped for session={self._session.session_id}")
            reply = self._guard.policy.duplicate_reply_fallback_text
            self._active_reply = reply
            self._set_pending_end("agent_loop_detected")
        if self._tracer is not None:
            self._tracer.on_tool_end(reply)
        if reply:
            await self._emit_caption(
                {"type": "caption.assistant", "turn_id": turn_id, "text": reply, "final": True}
            )
        action = "end" if self.pending_end_reason and loop_tripped else "reply"
        return RelayResult(
            reply=reply,
            action=action,
            end_reason=self.pending_end_reason if action == "end" else None,
            turn_id=turn_id,
        )

    async def _send_interrupted(self, turn_id: str, heard: str) -> None:
        with contextlib.suppress(Exception):
            await self._session.send(
                UserInterrupted(
                    agent_id=self._session.agent_id,
                    session_id=self._session.session_id,
                    seq=self._seq.next(),
                    turn_id=turn_id,
                    heard_text=heard,
                )
            )

    async def on_user_interrupted(self) -> None:
        """Realtime model was cut off mid-reply: tell the agent what was actually heard."""
        turn_id = self._active_turn_id
        if turn_id is None or not self._reply_finished:
            return
        # Strictly use HeardTextTap on interruption so only heard text is saved.
        heard = self._heard_tap.get_heard_text(turn_id)
        if heard:
            await self._store.append_transcript(
                self._session.session_id,
                TranscriptEntry(role="assistant", text=heard, turn_id=turn_id, interrupted=True),
            )
        self._heard_tap.clear_turn(turn_id)
        self._guard.clear_turn(turn_id)
        self._active_turn_id = None
        self._reply_finished = False
        await self._send_interrupted(turn_id, heard)
        await self._emit_caption(
            {"type": "turn.interrupted", "turn_id": turn_id, "heard_text": heard}
        )

    async def on_playback_finished(self) -> None:
        turn_id = self._active_turn_id
        if turn_id is None or not self._reply_finished:
            return
        # On non-interrupted completion, save the complete finalized `_active_reply` rather
        # than racing HeardTextTap across downstream frame propagation.
        full_text = self._active_reply.strip() or self._heard_tap.get_heard_text(turn_id)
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
        self._active_turn_id = None
        self._reply_finished = False
        with contextlib.suppress(Exception):
            await self._session.send(
                PlaybackFinished(
                    agent_id=self._session.agent_id,
                    session_id=self._session.session_id,
                    seq=self._seq.next(),
                    turn_id=turn_id,
                )
            )

    async def shutdown(self, reason: str) -> None:
        if self._stopping:
            return
        self._stopping = True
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
                self._idle_disconnect_task is not None
                and not self._idle_disconnect_task.done()
                and self._idle_disconnect_task is not asyncio.current_task()
            ):
                self._idle_disconnect_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._idle_disconnect_task
            if (
                self._reader is not None
                and not self._reader.done()
                and self._reader is not asyncio.current_task()
            ):
                self._reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._reader


class S2SSessionProcessor(FrameProcessor):
    """Pipeline glue: lifecycle, interruption, duration timer, and playback events for the relay."""

    def __init__(
        self,
        *,
        relay: AgentTurnRelay,
        store: SessionStore,
        on_session_end: Callable[[str], Awaitable[None]] | None = None,
        end_grace_s: float = 20.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._relay = relay
        self._store = store
        self._on_session_end = on_session_end
        self._end_grace_s = end_grace_s
        self._end_task: asyncio.Task[None] | None = None
        self._duration_task: asyncio.Task[None] | None = None
        self._ended = False
        self._started = False
        self._relay.set_on_pending_end(self.arm_end_grace)

    def arm_end_grace(self, reason: str) -> None:
        """Immediately arm the grace-period teardown timer when `pending_end_reason` is set."""
        if self._ended:
            return
        if self._end_task is not None and not self._end_task.done():
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        self._end_task = asyncio.create_task(
            self._end_after_grace(reason),
            name=f"s2s-end-grace-{self._relay._session.session_id}",  # noqa: SLF001
        )

    def _start_duration_timer(self) -> None:
        remaining = self._relay.guard.remaining_duration_s()
        if remaining is None or self._duration_task is not None:
            return
        self._duration_task = asyncio.create_task(
            self._session_duration_watchdog(remaining),
            name=f"s2s-duration-{self._relay._session.session_id}",  # noqa: SLF001
        )

    async def _session_duration_watchdog(self, delay_s: float) -> None:
        try:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            if self._ended:
                return
            logger.info(
                f"S2S proactive max_session_duration_s reached for "
                f"session={self._relay._session.session_id}"  # noqa: SLF001
            )
            goodbye = self._relay.guard.policy.session_limit_goodbye_text
            if goodbye:
                await self._relay._emit_caption({"type": "caption.system", "text": goodbye})  # noqa: SLF001
            self._relay.pending_end_reason = "max_session_duration_reached"
            await self._end_session("max_session_duration_reached")
        except asyncio.CancelledError:
            return

    async def _end_session(self, reason: str) -> None:
        if self._ended:
            return
        self._ended = True
        if (
            self._end_task is not None
            and not self._end_task.done()
            and self._end_task is not asyncio.current_task()
        ):
            self._end_task.cancel()
        with contextlib.suppress(Exception):
            await self.push_frame(
                OutputTransportMessageUrgentFrame(
                    message=sanitize_caption_payload({"type": "session.ended", "reason": reason})
                )
            )
        await self._store.end(self._relay._session.session_id, reason)  # noqa: SLF001
        if self._on_session_end is not None:
            await self._on_session_end(reason)
        else:
            await self.push_frame(EndWorkerFrame(reason=reason), FrameDirection.UPSTREAM)

    async def _end_after_grace(self, reason: str) -> None:
        try:
            await asyncio.sleep(self._end_grace_s)
            await self._end_session(reason)
        except asyncio.CancelledError:
            return

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            self._started = True
            self._relay.start()
            self._start_duration_timer()
            if self._relay.pending_end_reason:
                self.arm_end_grace(self._relay.pending_end_reason)
        elif isinstance(frame, EndFrame | CancelFrame):
            if self._end_task is not None and not self._end_task.done():
                self._end_task.cancel()
            if self._duration_task is not None and not self._duration_task.done():
                self._duration_task.cancel()
            await self._relay.shutdown("pipeline_ended")
        elif isinstance(frame, InterruptionFrame):
            await self._relay.on_user_interrupted()
            if self._relay.pending_end_reason:
                await self._end_session(self._relay.pending_end_reason)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._relay.on_playback_finished()
            if self._relay.pending_end_reason:
                await self._end_session(self._relay.pending_end_reason)
        elif (
            self._relay.pending_end_reason
            and self._end_task is None
            and isinstance(frame, TTSAudioRawFrame)
        ):
            self.arm_end_grace(self._relay.pending_end_reason)

        await self.push_frame(frame, direction)


def build_live_service(s2s: S2SConfig, secrets: Secrets) -> Any:
    """Create the Gemini Live service with context compression and the `ask_agent` relay tool."""
    if secrets.google_api_key is None or not secrets.google_api_key.get_secret_value():
        raise ValueError("GOOGLE_API_KEY must be set in environment / .env for S2S mode")

    from pipecat.services.google.gemini_live.llm import (
        ContextWindowCompressionParams,
        GeminiLiveLLMService,
    )

    tool = FunctionSchema(
        name=s2s.tool_name,
        description=(
            "Send what the user just said to the text assistant and get the exact reply to "
            "speak. Call this for every user turn."
        ),
        properties={
            "user_text": {
                "type": "string",
                "description": "The user's words for this turn, as heard.",
            }
        },
        required=["user_text"],
    )
    return GeminiLiveLLMService(
        api_key=secrets.google_api_key.get_secret_value(),
        tools=ToolsSchema(standard_tools=[tool]),
        inference_on_context_initialization=False,
        settings=GeminiLiveLLMService.Settings(
            model=s2s.model,
            voice=s2s.voice,
            language=s2s.language,
            system_instruction=s2s.system_instruction,
            context_window_compression=ContextWindowCompressionParams(enabled=True),
        ),
    )


@dataclass
class S2SPipelineBundle:
    pipeline: Pipeline
    task: PipelineWorker
    tracer: S2STurnTracer
    relay: AgentTurnRelay
    heard_tap: HeardTextTap
    llm: Any


def build_s2s_pipeline(
    *,
    transport: BaseTransport,
    agent_session: AgentSession,
    store: SessionStore,
    config: GatewayConfig,
    secrets: Secrets,
    health: ProviderHealthRegistry | None = None,
    llm_override: Any | None = None,
    enable_vad: bool = True,
    on_session_end: Callable[[str], Awaitable[None]] | None = None,
    idle_timeout_secs: float | None = DEFAULT_IDLE_TIMEOUT_SECS,
) -> S2SPipelineBundle:
    """Assemble the per-session speech-to-speech pipeline (same inputs as the cascade)."""
    install_safe_datachannel_guard(transport)
    backpressure_check = make_datachannel_backpressure_checker(transport)

    s2s = config.s2s
    llm = llm_override if llm_override is not None else build_live_service(s2s, secrets)

    heard_tap = HeardTextTap()
    turns_path = Path(config.tracing.log_dir) / config.tracing.turns_file
    tracer = S2STurnTracer(
        session_id=agent_session.session_id,
        agent_id=agent_session.agent_id,
        output_path=turns_path,
        log_transcripts=config.tracing.log_transcripts,
        health=health,
    )
    session_proc_ref: list[S2SSessionProcessor] = []

    async def _push_caption(payload: dict[str, Any]) -> None:
        if not session_proc_ref:
            return
        if (
            payload.get("type") == "caption.user"
            and payload.get("final") is False
            and backpressure_check()
        ):
            return
        safe_payload = sanitize_caption_payload(payload)
        with contextlib.suppress(Exception):
            await session_proc_ref[0].push_frame(
                OutputTransportMessageUrgentFrame(message=safe_payload)
            )

    relay = AgentTurnRelay(
        session=agent_session,
        store=store,
        heard_tap=heard_tap,
        bridge_config=config.bridge,
        policy=config.policy_for(agent_session.agent_id),
        tracer=tracer,
        tool_timeout_s=s2s.tool_timeout_s,
        on_caption=_push_caption,
    )

    async def _ask_agent(params: Any) -> None:
        args = params.arguments or {}
        try:
            result = await relay.ask(str(args.get("user_text", "")))
            payload = result.to_tool_payload()
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await params.result_callback({"reply": "", "action": "silent"})
            raise
        except Exception as exc:
            logger.exception(
                f"S2S ask_agent tool handler failed for {agent_session.session_id}: {exc}"
            )
            payload = {"reply": _AGENT_ERROR_TEXT, "action": "reply"}
        await params.result_callback(payload)

    llm.register_function(s2s.tool_name, _ask_agent)

    vad = create_vad_analyzer(config.turn_taking) if enable_vad else None
    aggregators = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(vad_analyzer=vad),
    )
    session_proc = S2SSessionProcessor(relay=relay, store=store, on_session_end=on_session_end)
    session_proc_ref.append(session_proc)

    pipeline = Pipeline(
        [
            transport.input(),
            aggregators.user(),
            llm,
            session_proc,
            transport.output(),
            aggregators.assistant(),
            heard_tap,
        ]
    )
    task = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[tracer],
        idle_timeout_secs=idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    terminal_error_handled = [False]

    @task.event_handler("on_pipeline_error")
    async def _on_pipeline_error(_worker: PipelineWorker, error: ErrorFrame) -> None:
        is_terminal = bool(
            error.fatal or (error.processor is not None and not error.processor.is_usable)
        )
        if not is_terminal or terminal_error_handled[0]:
            return
        terminal_error_handled[0] = True
        logger.error(
            f"Terminal S2S pipeline error for session {agent_session.session_id} "
            f"(processor={getattr(error.processor, 'name', 'unknown')}): {error.error}"
        )
        await _push_terminal_error_captions(
            transport=transport,
            task=task,
            reason="provider_error",
            message="A voice service error occurred. Ending this session now.",
        )
        with contextlib.suppress(Exception):
            await store.end(agent_session.session_id, "provider_error")
        if on_session_end is not None:
            with contextlib.suppress(Exception):
                await on_session_end("provider_error")

    return S2SPipelineBundle(
        pipeline=pipeline,
        task=task,
        tracer=tracer,
        relay=relay,
        heard_tap=heard_tap,
        llm=llm,
    )
