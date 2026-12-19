"""Gate 7: speech-to-speech (S2S) voice mode behind the same agent contract.

The cascade path is `STT -> AgentBridgeProcessor -> TTS`. The S2S path replaces STT, TTS and
turn handling with one realtime audio model (Gemini Live). Agents stay plain text agents:
the realtime model calls an `ask_agent` tool for each user turn, the gateway forwards that
turn to the agent as `transcript.final`, collects the agent's `speak` chunks, applies the same
Layer 1 guardrails and returns the text, which the realtime model then speaks.

What is identical to the cascade: agent contract, session store, transcript, Layer 1 input
and output policy, interruption events (`user.interrupted` with heard text),
`playback.finished`, session end rules, per-turn latency log (tagged `voice_mode="s2s"`).

What differs (documented trade-offs, see README Gate 7): the realtime model, not the gateway,
decides turn ends and speaks the reply, so spoken wording is not guaranteed to match the
agent text byte for byte, and the extra tool round trip adds latency.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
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
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import BaseTransport

from voice_gateway.bridge.base import AgentSession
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
from voice_gateway.pipeline.guardrails import SessionPolicyGuard
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.session.models import TranscriptEntry
from voice_gateway.session.store import SessionStore
from voice_gateway.tracing.turn_tracer import TurnTiming, _ms_between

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
        clock: Callable[[], float] | None = None,
    ) -> None:
        super().__init__()
        self._session_id = session_id
        self._agent_id = agent_id
        self._output_path = output_path
        self._log_transcripts = log_transcripts
        self._clock = clock or time.perf_counter
        self.completed_turns: list[TurnTiming] = []
        self._seen: set[int] = set()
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
            self.flush_pending()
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
        if frame.id in self._seen:
            return
        self._seen.add(frame.id)
        if len(self._seen) > 4096:
            self._seen.clear()
        now = self._clock()

        if isinstance(frame, EndFrame | CancelFrame):
            if type(data.destination).__name__ == "PipelineSink":
                self.flush_pending()
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            if self._interrupted and self._t_tool_start is not None:
                self.flush_pending()
            if self._t_tool_end is None:
                self._t_vad_stop = None
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._t_tool_end is None:
                self._t_vad_stop = now
        elif isinstance(frame, TTSAudioRawFrame):
            if self._t_tool_end is not None and self._t_first_audio is None:
                self._t_first_audio = now
        elif isinstance(frame, InterruptionFrame):
            if self._t_first_audio is not None and self._t_interrupted is None:
                self._interrupted = True
                self._t_interrupted = now
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if self._interrupted and self._t_interrupted is not None:
                self._t_silence = now
            self.flush_pending()

    def flush_pending(self) -> None:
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
        if self._output_path is not None:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            with self._output_path.open("a", encoding="utf-8") as f:
                import json

                f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        self._reset()


def _utc_iso() -> str:
    from datetime import UTC, datetime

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
    ) -> None:
        self._session = session
        self._store = store
        self._heard_tap = heard_tap
        self._cfg = bridge_config
        self._guard = SessionPolicyGuard(policy or AgentPolicyConfig())
        self._tracer = tracer
        self._on_caption = on_caption
        self._timeout_s = (
            tool_timeout_s if tool_timeout_s is not None else bridge_config.turn_timeout_s
        )
        self._seq = SequenceGenerator(start=1)
        self._queues: dict[str, asyncio.Queue[Speak | ErrorEvent | None]] = {}
        self._reader: asyncio.Task[None] | None = None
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

    def start(self) -> None:
        if self._reader is None:
            self._reader = asyncio.create_task(
                self._read_events(), name=f"s2s-agent-reader-{self._session.session_id}"
            )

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
                    if event.turn_id and event.turn_id in self._queues:
                        self._queues[event.turn_id].put_nowait(event)
                    elif event.code == "agent_disconnected":
                        logger.warning(f"S2S agent disconnected for {self._session.session_id}")
                elif isinstance(event, SessionEnded):
                    if self._guard.can_agent_end_session():
                        self.pending_end_reason = event.reason or "agent_ended"
                    break
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception(f"S2S agent reader crashed for {self._session.session_id}: {exc}")

    async def _emit_caption(self, payload: dict[str, Any]) -> None:
        if self._on_caption is not None:
            with contextlib.suppress(Exception):
                await self._on_caption(payload)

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
            self.pending_end_reason = verdict.reason
            goodbye = verdict.speak_text or ""
            if goodbye:
                await self._emit_caption({"type": "caption.system", "text": goodbye})
            return RelayResult(reply=goodbye, action="end", end_reason=verdict.reason)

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
        await self._session.send(
            TranscriptFinal(
                agent_id=self._session.agent_id,
                session_id=self._session.session_id,
                seq=self._seq.next(),
                turn_id=turn_id,
                text=text,
            )
        )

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
                    logger.warning(f"S2S agent error {item.code}: {item.message}")
                    return await self._finish(turn_id, [], fallback=_AGENT_ERROR_TEXT)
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
            await self._send_interrupted(turn_id, heard="")
            return await self._finish(turn_id, [], fallback=_TURN_TIMEOUT_TEXT, record=False)
        except asyncio.CancelledError:
            # Realtime model was interrupted while we were waiting for the agent.
            await self._send_interrupted(turn_id, heard="")
            self._queues.pop(turn_id, None)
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
        loop_tripped = self._guard.finalize_agent_turn(turn_id) if record else False
        if loop_tripped:
            logger.warning(f"S2S loop breaker tripped for session={self._session.session_id}")
            reply = self._guard.policy.duplicate_reply_fallback_text
            self._active_reply = reply
            self.pending_end_reason = "agent_loop_detected"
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
        heard = self._heard_tap.get_heard_text(turn_id)
        if heard:
            await self._store.append_transcript(
                self._session.session_id,
                TranscriptEntry(role="assistant", text=heard, turn_id=turn_id, interrupted=True),
            )
        self._heard_tap.clear_turn(turn_id)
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
        heard = self._heard_tap.get_heard_text(turn_id) or self._active_reply
        if heard:
            await self._store.append_transcript(
                self._session.session_id,
                TranscriptEntry(role="assistant", text=heard, turn_id=turn_id, interrupted=False),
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
        if self._reader is not None and not self._reader.done():
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader


class S2SSessionProcessor(FrameProcessor):
    """Pipeline glue: lifecycle, interruption and playback events for the relay."""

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
        self._ended = False

    async def _end_session(self, reason: str) -> None:
        if self._ended:
            return
        self._ended = True
        with contextlib.suppress(Exception):
            await self.push_frame(
                OutputTransportMessageUrgentFrame(
                    message={"type": "session.ended", "reason": reason}
                )
            )
        await self._store.end(self._relay._session.session_id, reason)  # noqa: SLF001
        if self._on_session_end is not None:
            await self._on_session_end(reason)
        else:
            await self.push_frame(EndFrame())

    async def _end_after_grace(self, reason: str) -> None:
        try:
            await asyncio.sleep(self._end_grace_s)
            await self._end_session(reason)
        except asyncio.CancelledError:
            return

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            self._relay.start()
        elif isinstance(frame, EndFrame | CancelFrame):
            if self._end_task is not None and not self._end_task.done():
                self._end_task.cancel()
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
            # Reply is audible; end shortly after if the model never reports BotStopped.
            self._end_task = asyncio.create_task(
                self._end_after_grace(self._relay.pending_end_reason)
            )

        await self.push_frame(frame, direction)


def build_live_service(s2s: S2SConfig, secrets: Secrets) -> Any:
    """Create the Gemini Live service with the single `ask_agent` relay tool declared."""
    if secrets.google_api_key is None or not secrets.google_api_key.get_secret_value():
        raise ValueError("GOOGLE_API_KEY must be set in environment / .env for S2S mode")

    from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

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
    llm_override: Any | None = None,
    enable_vad: bool = True,
    on_session_end: Callable[[str], Awaitable[None]] | None = None,
) -> S2SPipelineBundle:
    """Assemble the per-session speech-to-speech pipeline (same inputs as the cascade)."""
    s2s = config.s2s
    llm = llm_override if llm_override is not None else build_live_service(s2s, secrets)

    heard_tap = HeardTextTap()
    turns_path = Path(config.tracing.log_dir) / config.tracing.turns_file
    tracer = S2STurnTracer(
        session_id=agent_session.session_id,
        agent_id=agent_session.agent_id,
        output_path=turns_path,
        log_transcripts=config.tracing.log_transcripts,
    )
    session_proc_ref: list[S2SSessionProcessor] = []

    async def _push_caption(payload: dict[str, Any]) -> None:
        if session_proc_ref:
            await session_proc_ref[0].push_frame(OutputTransportMessageUrgentFrame(message=payload))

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
        result = await relay.ask(str(args.get("user_text", "")))
        await params.result_callback(result.to_tool_payload())

    llm.register_function(s2s.tool_name, _ask_agent)

    vad = (
        SileroVADAnalyzer(
            params=VADParams(
                confidence=config.turn_taking.vad_confidence,
                start_secs=config.turn_taking.vad_start_secs,
                stop_secs=config.turn_taking.vad_stop_secs,
            )
        )
        if enable_vad
        else None
    )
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
    )
    return S2SPipelineBundle(
        pipeline=pipeline,
        task=task,
        tracer=tracer,
        relay=relay,
        heard_tap=heard_tap,
        llm=llm,
    )
