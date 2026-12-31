"""Per-turn latency tracing observer (Gate 1+), bounded LRU dedupe, and async rotating JSONL."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import queue
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger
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

DEFAULT_MAX_LOG_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_BACKUP_COUNT = 3
DEFAULT_WRITER_QUEUE_SIZE = 2048
DEFAULT_MAX_COMPLETED_TURNS = 500
DEFAULT_SEEN_CACHE_SIZE = 4096


def _ms_between(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    diff = (end - start) * 1000.0
    return round(max(0.0, diff), 2)


class BoundedFrameIdCache:
    """Bounded LRU frame-id cache that evicts only the oldest ID (never wipes mid-pipeline)."""

    def __init__(self, maxsize: int = DEFAULT_SEEN_CACHE_SIZE) -> None:
        self._maxsize = max(1, maxsize)
        self._seen: OrderedDict[int, None] = OrderedDict()

    def __len__(self) -> int:
        return len(self._seen)

    def __contains__(self, fid: int) -> bool:
        return fid in self._seen

    def add_and_check_seen(self, fid: int) -> bool:
        """Return True if `fid` was already seen; otherwise record it and evict oldest if full."""
        if fid in self._seen:
            self._seen.move_to_end(fid)
            return True
        self._seen[fid] = None
        if len(self._seen) > self._maxsize:
            self._seen.popitem(last=False)
        return False


class AsyncRotatingJSONLWriter:
    """Non-blocking background JSONL writer with size-based rotation and 0o600 permissions."""

    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = DEFAULT_MAX_LOG_BYTES,
        backup_count: int = DEFAULT_BACKUP_COUNT,
        max_queue_size: int = DEFAULT_WRITER_QUEUE_SIZE,
    ) -> None:
        self._path = path.resolve()
        self._max_bytes = max(1024, max_bytes)
        self._backup_count = max(0, backup_count)
        self._queue: queue.Queue[str | threading.Event | None] = queue.Queue(
            maxsize=max(16, max_queue_size)
        )
        self._dropped = 0
        self._thread = threading.Thread(
            target=self._run,
            name=f"jsonl-writer-{self._path.name}",
            daemon=True,
        )
        self._thread.start()

    @property
    def dropped_count(self) -> int:
        return self._dropped

    def enqueue(self, line: str) -> bool:
        """Queue a single JSONL line without blocking the caller (event-loop safe)."""
        payload = line if line.endswith("\n") else f"{line}\n"
        try:
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            # Drop the oldest queued line so memory stays bounded and active calls never stall.
            try:
                old = self._queue.get_nowait()
                if isinstance(old, threading.Event):
                    old.set()
            except queue.Empty:
                pass
            self._dropped += 1
            if self._dropped == 1 or self._dropped % 100 == 0:
                logger.warning(
                    f"JSONL writer queue full for {self._path}; dropped {self._dropped} records"
                )
            try:
                self._queue.put_nowait(payload)
                return True
            except queue.Full:
                return False

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait until all previously enqueued lines have been written to disk."""
        marker = threading.Event()
        try:
            self._queue.put(marker, timeout=timeout)
        except queue.Full:
            return False
        return marker.wait(timeout=timeout)

    async def aflush(self, timeout: float = 2.0) -> bool:
        """Async flush off the event loop."""
        return await asyncio.to_thread(self.flush, timeout)

    def _rotate_if_needed(self, incoming_bytes: int) -> None:
        if not self._path.exists():
            return
        try:
            current_size = self._path.stat().st_size
        except OSError:
            return
        if current_size + incoming_bytes <= self._max_bytes:
            return
        if self._backup_count <= 0:
            with contextlib.suppress(OSError):
                self._path.unlink()
            return

        for idx in range(self._backup_count, 0, -1):
            src = self._path if idx == 1 else self._path.with_name(f"{self._path.name}.{idx - 1}")
            dst = self._path.with_name(f"{self._path.name}.{idx}")
            if src.exists():
                try:
                    os.replace(src, dst)
                except OSError as exc:
                    logger.warning(f"Failed rotating {src} -> {dst}: {exc}")

    def _write_line(self, payload: str) -> None:
        encoded = payload.encode("utf-8")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._rotate_if_needed(len(encoded))
            fd = os.open(
                self._path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            try:
                os.write(fd, encoded)
            finally:
                os.close(fd)
            with contextlib.suppress(OSError):
                os.chmod(self._path, 0o600)
        except OSError as exc:
            logger.error(f"Failed writing JSONL record to {self._path}: {exc}")

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            if isinstance(item, threading.Event):
                item.set()
                continue
            self._write_line(item)


_WRITERS_LOCK = threading.Lock()
_WRITERS: dict[tuple[Path, int, int], AsyncRotatingJSONLWriter] = {}


def get_jsonl_writer(
    path: Path,
    *,
    max_bytes: int = DEFAULT_MAX_LOG_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
) -> AsyncRotatingJSONLWriter:
    """Return a shared non-blocking rotating writer for `path`."""
    key = (path.resolve(), max(1024, max_bytes), max(0, backup_count))
    with _WRITERS_LOCK:
        writer = _WRITERS.get(key)
        if writer is None:
            writer = AsyncRotatingJSONLWriter(
                path,
                max_bytes=key[1],
                backup_count=key[2],
            )
            _WRITERS[key] = writer
        return writer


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

    Never stores raw audio. Uses a bounded LRU frame-ID cache, bounded in-memory
    turn history, and a non-blocking rotating JSONL writer so file I/O never stalls
    the asyncio event loop.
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
        self._seen_frames = BoundedFrameIdCache(maxsize=DEFAULT_SEEN_CACHE_SIZE)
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
        if self._writer is not None:
            self._writer.enqueue(json.dumps(record.to_dict(), ensure_ascii=False))
        self._reset_current()

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if self._seen_frames.add_and_check_seen(frame.id):
            return

        now = self._clock()

        if isinstance(frame, EndFrame | CancelFrame):
            if type(data.destination).__name__ == "PipelineSink":
                if self._t_turn_end is not None or self._t_agent_first_chunk is not None:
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
            if self._health is not None:
                src_name = getattr(data.source, "name", None)
                if isinstance(src_name, str) and src_name:
                    self._health.record_success(src_name)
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
            user_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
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
            # Ignore TTSTextFrame (subclass of AggregatedTextFrame), slow fillers, and
            # non-agent sources so ServiceSwitcher/TTS/fillers don't pollute assistant_text.
            if (
                isinstance(frame, TTSTextFrame)
                or type(data.source).__name__ != "AgentBridgeProcessor"
                or (getattr(frame, "metadata", None) or {}).get("vg_filler")
            ):
                return
            if self._t_turn_end is None:
                self._t_turn_end = self._t_stt_final or now
            if self._t_agent_first_chunk is None and frame.text.strip():
                self._t_agent_first_chunk = now
            if frame.text:
                self._assistant_chunks.append(frame.text)
        elif isinstance(frame, TTSAudioRawFrame):
            if self._health is not None:
                src_name = getattr(data.source, "name", None)
                if isinstance(src_name, str) and src_name:
                    self._health.record_success(src_name)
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
            # Ignore a BotStoppedSpeakingFrame emitted solely by a slow-agent filler
            # before the real agent turn has produced any chunk.
            if self._t_agent_first_chunk is None and not self._interrupted:
                return
            if self._interrupted and self._t_interrupted is not None:
                self._t_silence_after_interrupt = now
            self._record_and_flush()

    def flush_pending(self) -> None:
        """Flush any in-flight turn and drain the async writer on teardown."""
        if self._t_turn_end is not None or self._t_agent_first_chunk is not None:
            self._record_and_flush()
        if self._writer is not None:
            self._writer.flush()
