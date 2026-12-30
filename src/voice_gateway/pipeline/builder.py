"""Pipeline assembly for voice sessions and bare audio loopback (Gate 1-5).

Includes:
- Shared read-only ONNX `InferenceSession` caching (and async pre-warming) for Silero VAD
  and LocalSmartTurnV3 so new sessions don't stall the event loop loading model weights.
- `ProcessorUnusablePolicy.END` + `on_pipeline_error` handler for clean session teardown
  on permanent provider failures.
- Guarded WebRTC DataChannel caption truncation & `bufferedAmount` backpressure protection.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnxruntime as ort
from loguru import logger
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn, SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroOnnxModel, SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_start import (
    MinWordsUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import (
    SpeechTimeoutUserTurnStopStrategy,
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.env import env_truthy

from voice_gateway.bridge.base import AgentSession
from voice_gateway.config import GatewayConfig, Secrets, TurnTakingConfig
from voice_gateway.pipeline.agent_processor import (
    MAX_CAPTION_PAYLOAD_BYTES,
    AgentBridgeProcessor,
    sanitize_caption_payload,
)
from voice_gateway.pipeline.backchannel import (
    BackchannelFilterProcessor,
    InterruptionOverrideUserTurnStartStrategy,
)
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.pipeline.silence_trim import LeadingSilenceTrimmerProcessor
from voice_gateway.pipeline.turn_stop import (
    IncompleteUtteranceStopStrategy,
    SilentVADUserTurnStartStrategy,
)
from voice_gateway.providers.factory import build_stt_processor, build_tts_processor
from voice_gateway.providers.failover import ProviderHealthRegistry
from voice_gateway.session.store import SessionStore
from voice_gateway.tracing.turn_tracer import TurnTracer

DEFAULT_IDLE_TIMEOUT_SECS = 90.0
DATACHANNEL_BACKPRESSURE_BYTES = 65536  # 64 KB

_ONNX_CACHE_LOCK = threading.Lock()
_CACHED_SILERO_SESSION: ort.InferenceSession | None = None
_CACHED_SMART_TURN_SESSIONS: dict[int, ort.InferenceSession] = {}


def _resolve_package_resource(package_path: str, model_name: str) -> str:
    try:
        import importlib_resources as impresources

        return str(impresources.files(package_path).joinpath(model_name))
    except BaseException:
        from importlib import resources as impresources

        try:
            with impresources.path(package_path, model_name) as f:
                return str(f)
        except BaseException:
            return str(impresources.files(package_path).joinpath(model_name))


def _get_cached_silero_session() -> ort.InferenceSession:
    global _CACHED_SILERO_SESSION
    with _ONNX_CACHE_LOCK:
        if _CACHED_SILERO_SESSION is not None:
            return _CACHED_SILERO_SESSION
        model_path = _resolve_package_resource("pipecat.audio.vad.data", "silero_vad.onnx")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        if "CPUExecutionProvider" in ort.get_available_providers():
            session = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"], sess_options=opts
            )
        else:
            session = ort.InferenceSession(model_path, sess_options=opts)
        _CACHED_SILERO_SESSION = session
        logger.debug("Cached shared Silero VAD ONNX InferenceSession")
        return session


def _get_cached_smart_turn_session(cpu_count: int = 1) -> ort.InferenceSession:
    with _ONNX_CACHE_LOCK:
        cached = _CACHED_SMART_TURN_SESSIONS.get(cpu_count)
        if cached is not None:
            return cached
        model_path = _resolve_package_resource(
            "pipecat.audio.turn.smart_turn.data", "smart-turn-v3.2-cpu.onnx"
        )
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = cpu_count
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(model_path, sess_options=so)
        _CACHED_SMART_TURN_SESSIONS[cpu_count] = session
        logger.debug("Cached shared Local Smart Turn v3 ONNX InferenceSession")
        return session


class _CachedSileroVADAnalyzer(SileroVADAnalyzer):
    """SileroVADAnalyzer sharing read-only ONNX weights with fresh per-session recurrent state."""

    def __init__(self, *, sample_rate: int | None = None, params: VADParams | None = None):
        VADAnalyzer.__init__(self, sample_rate=sample_rate, params=params)
        model = object.__new__(SileroOnnxModel)
        model.session = _get_cached_silero_session()
        model.sample_rates = [8000, 16000]
        model.reset_states()
        self._model = model
        self._windows_since_reset = 0
        self._low_confidence_windows = 0


class _CachedLocalSmartTurnAnalyzerV3(LocalSmartTurnAnalyzerV3):
    """LocalSmartTurnAnalyzerV3 sharing read-only ONNX weights with fresh per-session buffers."""

    def __init__(self, *, cpu_count: int = 1, **kwargs):
        BaseSmartTurn.__init__(self, **kwargs)
        self._log_data = env_truthy("PIPECAT_SMART_TURN_LOG_DATA", default=False)
        self._resampler = None
        self._session = _get_cached_smart_turn_session(cpu_count=cpu_count)


def create_vad_analyzer(cfg: TurnTakingConfig) -> SileroVADAnalyzer:
    """Create a per-session SileroVADAnalyzer backed by the cached ONNX session."""
    return _CachedSileroVADAnalyzer(
        params=VADParams(
            confidence=cfg.vad_confidence,
            start_secs=cfg.vad_start_secs,
            stop_secs=cfg.vad_stop_secs,
        )
    )


def create_smart_turn_analyzer(cfg: TurnTakingConfig) -> LocalSmartTurnAnalyzerV3:
    """Create a per-session LocalSmartTurnAnalyzerV3 backed by the cached ONNX session."""
    return _CachedLocalSmartTurnAnalyzerV3(
        params=SmartTurnParams(stop_secs=cfg.smart_turn_stop_secs)
    )


def prewarm_audio_models() -> None:
    """Synchronously warm the shared Silero VAD and SmartTurn ONNX sessions."""
    _get_cached_silero_session()
    _get_cached_smart_turn_session()


async def prewarm_audio_models_async() -> None:
    """Pre-warm ONNX audio models off the asyncio event loop."""
    await asyncio.to_thread(prewarm_audio_models)


def _extract_webrtc_connection(transport: Any) -> Any | None:
    """Best-effort lookup of the underlying SmallWebRTCConnection on a transport."""
    for owner in (transport, getattr(transport, "_output", None)):
        if owner is None:
            continue
        conn = getattr(owner, "_webrtc_connection", None)
        if conn is not None:
            return conn
        client = getattr(owner, "_client", None)
        if client is not None:
            conn = getattr(client, "_webrtc_connection", None)
            if conn is not None:
                return conn
    return None


def make_datachannel_backpressure_checker(
    transport: Any,
    *,
    threshold_bytes: int = DATACHANNEL_BACKPRESSURE_BYTES,
) -> Callable[[], bool]:
    """Return a fast predicate indicating whether the WebRTC DataChannel is congested."""

    def _is_backpressured() -> bool:
        conn = _extract_webrtc_connection(transport)
        if conn is None:
            return False
        dc = getattr(conn, "_data_channel", None)
        if dc is None:
            return False
        if getattr(dc, "readyState", "open") != "open":
            return True
        buffered = getattr(dc, "bufferedAmount", 0)
        return isinstance(buffered, int | float) and buffered >= threshold_bytes

    return _is_backpressured


def install_safe_datachannel_guard(
    transport: Any,
    *,
    max_bytes: int = MAX_CAPTION_PAYLOAD_BYTES,
    backpressure_bytes: int = DATACHANNEL_BACKPRESSURE_BYTES,
) -> None:
    """Guard `SmallWebRTCConnection.send_app_message` against close/size/congestion errors."""
    conn = _extract_webrtc_connection(transport)
    if conn is None or getattr(conn, "_vg_dc_guarded", False):
        return
    orig_send = getattr(conn, "send_app_message", None)
    if not callable(orig_send):
        return

    def _guarded_send_app_message(message: Any) -> None:
        safe_msg = (
            sanitize_caption_payload(message, max_bytes=max_bytes)
            if isinstance(message, dict)
            else message
        )
        dc = getattr(conn, "_data_channel", None)
        if (
            isinstance(safe_msg, dict)
            and safe_msg.get("type") == "caption.user"
            and safe_msg.get("final") is False
            and dc is not None
            and (
                getattr(dc, "readyState", "open") != "open"
                or (getattr(dc, "bufferedAmount", 0) or 0) >= backpressure_bytes
            )
        ):
            return
        if dc is not None and getattr(dc, "readyState", "open") in ("closing", "closed"):
            return
        try:
            orig_send(safe_msg)
        except Exception as exc:
            logger.debug(f"Suppressed WebRTC DataChannel send error: {exc}")

    conn.send_app_message = _guarded_send_app_message

    orig_flush = getattr(conn, "_flush_message_queue", None)
    if callable(orig_flush):

        def _guarded_flush() -> None:
            try:
                orig_flush()
            except Exception as exc:
                logger.debug(f"Suppressed WebRTC DataChannel flush error: {exc}")

        conn._flush_message_queue = _guarded_flush

    conn._vg_dc_guarded = True


async def _push_terminal_error_captions(
    *,
    transport: Any,
    task: PipelineWorker,
    reason: str,
    message: str,
) -> None:
    """Best-effort send of system notice + session.ended over DataChannel on terminal error."""
    payloads = [
        sanitize_caption_payload({"type": "caption.system", "text": message}),
        sanitize_caption_payload({"type": "session.ended", "reason": reason}),
    ]
    conn = _extract_webrtc_connection(transport)
    if conn is not None and callable(getattr(conn, "send_app_message", None)):
        for payload in payloads:
            with contextlib.suppress(Exception):
                conn.send_app_message(payload)
        return

    # Non-SmallWebRTC transport (e.g. headless test transport): deliver directly to
    # transport.output() so the message isn't ordered behind an in-flight EndFrame.
    out_proc = transport.output() if callable(getattr(transport, "output", None)) else None
    if out_proc is not None:
        for payload in payloads:
            with contextlib.suppress(Exception):
                await out_proc.process_frame(
                    OutputTransportMessageUrgentFrame(message=payload),
                    FrameDirection.DOWNSTREAM,
                )
        return

    if not task.has_finished():
        for payload in payloads:
            with contextlib.suppress(Exception):
                await task.queue_frame(OutputTransportMessageUrgentFrame(message=payload))


def build_user_turn_strategies(cfg: TurnTakingConfig) -> UserTurnStrategies:
    """Build Pipecat 1.17.0 UserTurnStrategies from TurnTakingConfig."""
    if cfg.interruption_strategy == "vad":
        start_strategies = [
            VADUserTurnStartStrategy(),
            TranscriptionUserTurnStartStrategy(),
        ]
    else:
        # When bot is silent: start immediately on VAD so SmartTurn v3 and
        # IncompleteUtteranceStopStrategy see the full VAD lifecycle.
        # When bot is speaking: allow single-word stop/wait/no overrides immediately,
        # otherwise require >= min_interruption_words to block coughs & backchannels.
        start_strategies = [
            SilentVADUserTurnStartStrategy(),
            InterruptionOverrideUserTurnStartStrategy(),
            MinWordsUserTurnStartStrategy(
                min_words=cfg.min_interruption_words,
                use_interim=True,
            ),
        ]

    if cfg.use_smart_turn:
        stop_strategies = [
            TurnAnalyzerUserTurnStopStrategy(turn_analyzer=create_smart_turn_analyzer(cfg))
        ]
    else:
        stop_strategies = [SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=cfg.vad_stop_secs)]

    if cfg.enable_incomplete_utterance_guard:
        stop_strategies.append(IncompleteUtteranceStopStrategy(hold_secs=cfg.incomplete_hold_secs))

    return UserTurnStrategies(start=start_strategies, stop=stop_strategies)


@dataclass
class VoicePipelineBundle:
    pipeline: Pipeline
    task: PipelineWorker
    tracer: TurnTracer
    agent_processor: AgentBridgeProcessor
    heard_tap: HeardTextTap
    backchannel_filter: BackchannelFilterProcessor


def build_voice_pipeline(
    *,
    transport: BaseTransport,
    agent_session: AgentSession,
    store: SessionStore,
    config: GatewayConfig,
    secrets: Secrets,
    health: ProviderHealthRegistry | None = None,
    stt_override: FrameProcessor | None = None,
    tts_override: FrameProcessor | None = None,
    enable_vad: bool = True,
    on_session_end: Callable[[str], Awaitable[None]] | None = None,
    idle_timeout_secs: float | None = DEFAULT_IDLE_TIMEOUT_SECS,
) -> VoicePipelineBundle:
    """Assemble the per-session Pipecat voice pipeline."""
    install_safe_datachannel_guard(transport)
    backpressure_check = make_datachannel_backpressure_checker(transport)

    stt = stt_override or build_stt_processor(config.stt, secrets, health=health)
    tts = tts_override or build_tts_processor(config.tts, secrets, health=health)

    vad = create_vad_analyzer(config.turn_taking) if enable_vad else None

    turn_strategies = build_user_turn_strategies(config.turn_taking)
    context = LLMContext()
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad,
            user_turn_strategies=turn_strategies,
        ),
    )

    backchannel_filter = BackchannelFilterProcessor(
        enabled=(config.turn_taking.interruption_strategy == "backchannel_filter"),
        backchannel_words=config.turn_taking.backchannel_words,
        min_interruption_words=config.turn_taking.min_interruption_words,
    )

    turns_path = Path(config.tracing.log_dir) / config.tracing.turns_file
    tracer = TurnTracer(
        session_id=agent_session.session_id,
        agent_id=agent_session.agent_id,
        output_path=turns_path,
        log_transcripts=config.tracing.log_transcripts,
        health=health,
    )

    heard_tap = HeardTextTap()
    agent_processor = AgentBridgeProcessor(
        session=agent_session,
        store=store,
        heard_tap=heard_tap,
        bridge_config=config.bridge,
        policy=config.policy_for(agent_session.agent_id),
        tracer=tracer,
        on_session_end=on_session_end,
        is_caption_backpressured=backpressure_check,
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            backchannel_filter,
            aggregators.user(),
            agent_processor,
            tts,
            LeadingSilenceTrimmerProcessor(),
            transport.output(),
            aggregators.assistant(),
            heard_tap,
        ]
    )

    task = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=config.tts.sample_rate,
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
            f"Terminal pipeline error for session {agent_session.session_id} "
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

    return VoicePipelineBundle(
        pipeline=pipeline,
        task=task,
        tracer=tracer,
        agent_processor=agent_processor,
        heard_tap=heard_tap,
        backchannel_filter=backchannel_filter,
    )


class _AudioLoopbackProcessor(FrameProcessor):
    """Converts InputAudioRawFrame directly to OutputAudioRawFrame (bare audio test)."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            await self.push_frame(
                OutputAudioRawFrame(
                    audio=frame.audio,
                    sample_rate=frame.sample_rate,
                    num_channels=frame.num_channels,
                ),
                direction,
            )
            return
        await self.push_frame(frame, direction)


def build_loopback_pipeline(
    transport: BaseTransport,
    *,
    idle_timeout_secs: float | None = DEFAULT_IDLE_TIMEOUT_SECS,
) -> PipelineWorker:
    """Gate 1 bare audio loopback: mic -> WebRTC -> server -> WebRTC -> speaker."""
    install_safe_datachannel_guard(transport)
    pipeline = Pipeline(
        [
            transport.input(),
            _AudioLoopbackProcessor(),
            transport.output(),
        ]
    )
    return PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            enable_metrics=False,
        ),
        idle_timeout_secs=idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
