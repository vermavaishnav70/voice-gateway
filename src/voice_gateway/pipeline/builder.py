"""Pipeline assembly for voice sessions and bare audio loopback (Gate 1-5)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import Frame, InputAudioRawFrame, OutputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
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

from voice_gateway.bridge.base import AgentSession
from voice_gateway.config import GatewayConfig, Secrets, TurnTakingConfig
from voice_gateway.pipeline.agent_processor import AgentBridgeProcessor
from voice_gateway.pipeline.backchannel import BackchannelFilterProcessor
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.pipeline.turn_stop import (
    IncompleteUtteranceStopStrategy,
    SilentVADUserTurnStartStrategy,
)
from voice_gateway.providers.factory import build_stt_processor, build_tts_processor
from voice_gateway.providers.failover import ProviderHealthRegistry
from voice_gateway.session.store import SessionStore
from voice_gateway.tracing.turn_tracer import TurnTracer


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
        # When bot is speaking: require >= min_interruption_words to prevent
        # coughs and short backchannels from interrupting playback.
        start_strategies = [
            SilentVADUserTurnStartStrategy(),
            MinWordsUserTurnStartStrategy(
                min_words=cfg.min_interruption_words,
                use_interim=True,
            ),
        ]

    if cfg.use_smart_turn:
        stop_strategies = [
            TurnAnalyzerUserTurnStopStrategy(
                turn_analyzer=LocalSmartTurnAnalyzerV3(
                    params=SmartTurnParams(stop_secs=cfg.smart_turn_stop_secs)
                )
            )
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
) -> VoicePipelineBundle:
    """Assemble the per-session Pipecat voice pipeline."""
    stt = stt_override or build_stt_processor(config.stt, secrets, health=health)
    tts = tts_override or build_tts_processor(config.tts, secrets, health=health)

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
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            backchannel_filter,
            aggregators.user(),
            agent_processor,
            tts,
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
    )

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


def build_loopback_pipeline(transport: BaseTransport) -> PipelineWorker:
    """Gate 1 bare audio loopback: mic -> WebRTC -> server -> WebRTC -> speaker."""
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
    )
