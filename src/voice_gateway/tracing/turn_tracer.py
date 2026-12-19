"""Per-turn latency tracing observer (Gate 1+) and p50/p95/p99 reporting."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection

from voice_gateway.providers.failover import ProviderHealthRegistry


def _ms_between(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    diff = (end - start) * 1000.0
    return round(max(0.0, diff), 2)


@dataclass
class TurnTiming:
    session_id: str
    agent_id: str
    turn_id: str
    timestamp: str
    n_words: int
    interrupted: bool = False
    user_text: str | None = None
    assistant_text: str | None = None
    # Per-stage latencies (milliseconds), aligned with PLAN.md budget
    first_partial_ms: float | None = None
    endpointing_ms: float | None = None
    stt_final_ms: float | None = None
    agent_first_ms: float | None = None
    tts_first_audio_ms: float | None = None
    to_playback_ms: float | None = None
    gateway_overhead_ms: float | None = None
    total_e2e_ms: float | None = None
    interruption_to_silence_ms: float | None = None
    voice_mode: str = "cascade"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TurnTracer(BaseObserver):
    """Observes Pipecat frames to log per-stage latencies for every turn to JSONL.

    Never stores raw audio. Stores transcripts when `log_transcripts=True`.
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
    ) -> None:
        super().__init__()
        self._session_id = session_id
        self._agent_id = agent_id
        self._output_path = output_path
        self._log_transcripts = log_transcripts
        self._health = health
        self._clock = clock or time.perf_counter

        self.completed_turns: list[TurnTiming] = []
        self._seen_frames: set[int] = set()
        self._turn_seq = 0
        self._last_user_msg_count = 0
        self._reset_current()

    def _reset_current(self) -> None:
        self._t_vad_start: float | None = None
        self._t_first_partial: float | None = None
        self._t_vad_stop: float | None = None
        self._t_stt_final: float | None = None
        self._t_turn_end: float | None = None
        self._t_agent_first_chunk: float | None = None
        self._t_tts_first_audio: float | None = None
        self._t_bot_started: float | None = None
        self._t_interrupted: float | None = None
        self._t_silence_after_interrupt: float | None = None
        self._current_turn_id: str | None = None
        self._user_text: str = ""
        self._assistant_chunks: list[str] = []
        self._interrupted: bool = False
        # Staged timestamps for the next turn when the user barges in before
        # BotStoppedSpeakingFrame flushes the interrupted turn.
        self._next_vad_start: float | None = None
        self._next_first_partial: float | None = None
        self._next_vad_stop: float | None = None
        self._next_stt_final: float | None = None

    def set_active_turn_id(self, turn_id: str) -> None:
        self._current_turn_id = turn_id

    def discard_current(self) -> None:
        """Reset current in-flight timestamps when Layer 1 drops a noise turn."""
        self._reset_current()

    def _record_and_flush(self) -> None:
        if self._t_turn_end is None and self._t_stt_final is None:
            return
        self._turn_seq += 1
        turn_id = self._current_turn_id or f"turn-{self._turn_seq}"
        anchor_start = self._t_vad_stop or self._t_stt_final or self._t_turn_end
        endpointing = _ms_between(self._t_vad_stop, self._t_turn_end)
        stt_final = _ms_between(self._t_vad_stop, self._t_stt_final)
        agent_first = _ms_between(self._t_turn_end, self._t_agent_first_chunk)
        tts_first = _ms_between(self._t_agent_first_chunk, self._t_tts_first_audio)
        to_playback = _ms_between(self._t_tts_first_audio, self._t_bot_started)
        total_e2e = _ms_between(anchor_start, self._t_bot_started or self._t_tts_first_audio)
        gw_overhead: float | None = None
        if total_e2e is not None and agent_first is not None:
            gw_overhead = round(max(0.0, total_e2e - agent_first), 2)

        assistant_full = " ".join(c.strip() for c in self._assistant_chunks if c.strip())
        record = TurnTiming(
            session_id=self._session_id,
            agent_id=self._agent_id,
            turn_id=turn_id,
            timestamp=datetime.now(UTC).isoformat(),
            n_words=len(self._user_text.split()) if self._user_text else 0,
            interrupted=self._interrupted,
            user_text=self._user_text if self._log_transcripts else None,
            assistant_text=assistant_full if self._log_transcripts else None,
            first_partial_ms=_ms_between(self._t_vad_start, self._t_first_partial),
            endpointing_ms=endpointing,
            stt_final_ms=stt_final,
            agent_first_ms=agent_first,
            tts_first_audio_ms=tts_first,
            to_playback_ms=to_playback,
            gateway_overhead_ms=gw_overhead,
            total_e2e_ms=total_e2e,
            interruption_to_silence_ms=_ms_between(
                self._t_interrupted, self._t_silence_after_interrupt
            ),
        )
        self.completed_turns.append(record)
        if self._output_path is not None:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            with self._output_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        self._reset_current()

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        fid = frame.id
        if fid in self._seen_frames:
            return
        self._seen_frames.add(fid)
        if len(self._seen_frames) > 4096:
            self._seen_frames.clear()

        now = self._clock()

        if isinstance(frame, EndFrame | CancelFrame):
            if type(data.destination).__name__ == "PipelineSink":
                self.flush_pending()
            return

        if isinstance(frame, ErrorFrame) and self._health is not None:
            prov_name = frame.processor.name if frame.processor else "unknown"
            is_timeout = (
                isinstance(frame.exception, TimeoutError)
                or "timeout" in (frame.error or "").lower()
            )
            self._health.record_error(prov_name, is_timeout=is_timeout)
            return

        if isinstance(frame, VADUserStartedSpeakingFrame):
            if self._t_turn_end is None:
                if self._t_vad_stop is not None:
                    # A new utterance began before the prior VAD stop produced a turn.
                    self._t_vad_start = now
                    self._t_first_partial = None
                    self._t_vad_stop = None
                    self._t_stt_final = None
                    self._user_text = ""
                elif self._t_vad_start is None:
                    self._t_vad_start = now
            elif self._interrupted:
                self._next_vad_start = now
                self._next_first_partial = None
                self._next_vad_stop = None
                self._next_stt_final = None
        elif isinstance(frame, InterimTranscriptionFrame):
            if frame.text.strip():
                if self._t_turn_end is None:
                    if self._t_first_partial is None:
                        self._t_first_partial = now
                elif self._interrupted and self._next_first_partial is None:
                    self._next_first_partial = now
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._t_turn_end is None:
                self._t_vad_stop = now
            elif self._interrupted:
                self._next_vad_stop = now
        elif isinstance(frame, TranscriptionFrame):
            if frame.text.strip():
                if self._t_turn_end is None:
                    self._t_stt_final = now
                    self._user_text = (
                        f"{self._user_text} {frame.text}".strip()
                        if self._user_text
                        else frame.text.strip()
                    )
                elif self._interrupted:
                    self._next_stt_final = now
        elif isinstance(frame, LLMContextFrame):
            # Ignore upstream context sync frames pushed by LLMAssistantAggregator
            if data.direction != FrameDirection.DOWNSTREAM:
                return
            msgs = frame.context.get_messages()
            user_msgs = [m for m in msgs if m.get("role") == "user"]
            if len(user_msgs) <= self._last_user_msg_count:
                return
            self._last_user_msg_count = len(user_msgs)
            # If a previous turn (e.g. an interrupted turn whose BotStoppedSpeakingFrame
            # never arrived) is still open, flush it first so turns never merge or produce
            # negative/zero clamped latencies.
            if self._t_turn_end is not None or self._t_agent_first_chunk is not None:
                staged = (
                    self._next_vad_start,
                    self._next_first_partial,
                    self._next_vad_stop,
                    self._next_stt_final,
                )
                self._record_and_flush()
                (
                    self._t_vad_start,
                    self._t_first_partial,
                    self._t_vad_stop,
                    self._t_stt_final,
                ) = staged
            self._t_turn_end = now
            content = user_msgs[-1].get("content", "")
            if isinstance(content, str) and content.strip():
                self._user_text = content.strip()
        elif isinstance(frame, LLMTextFrame | AggregatedTextFrame):
            # Ignore TTSTextFrame (subclass of AggregatedTextFrame) and non-agent sources
            # so ServiceSwitcher/TTS/PipelineSink re-emissions don't duplicate assistant_text.
            if (
                isinstance(frame, TTSTextFrame)
                or type(data.source).__name__ != "AgentBridgeProcessor"
            ):
                return
            if self._t_turn_end is None:
                self._t_turn_end = self._t_stt_final or now
            if self._t_agent_first_chunk is None and frame.text.strip():
                self._t_agent_first_chunk = now
            if frame.text:
                self._assistant_chunks.append(frame.text)
        elif isinstance(frame, TTSAudioRawFrame):
            if self._t_agent_first_chunk is not None and self._t_tts_first_audio is None:
                self._t_tts_first_audio = now
        elif isinstance(frame, BotStartedSpeakingFrame):
            if self._t_agent_first_chunk is not None and self._t_bot_started is None:
                self._t_bot_started = now
        elif isinstance(frame, InterruptionFrame):
            if self._t_agent_first_chunk is not None or self._t_bot_started is not None:
                self._interrupted = True
                if self._t_interrupted is None:
                    self._t_interrupted = now
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if self._interrupted and self._t_interrupted is not None:
                self._t_silence_after_interrupt = now
            self._record_and_flush()

    def flush_pending(self) -> None:
        """Flush any in-flight turn when a pipeline finishes without BotStoppedSpeakingFrame."""
        if self._t_turn_end is not None or self._t_agent_first_chunk is not None:
            self._record_and_flush()
