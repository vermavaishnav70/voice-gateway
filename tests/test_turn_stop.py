"""Tests for pause-safe `IncompleteUtteranceStopStrategy` (thinking pauses & fillers)."""

from __future__ import annotations

import asyncio

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)

from voice_gateway.config import TurnTakingConfig
from voice_gateway.pipeline.builder import build_user_turn_strategies
from voice_gateway.pipeline.turn_stop import (
    IncompleteUtteranceStopStrategy,
    SilentVADUserTurnStartStrategy,
    is_incomplete_utterance,
)


@pytest.mark.parametrize(
    "text",
    [
        "So",
        "Um",
        "Uh...",
        "Well",
        "Okay so",
        "Let me think",
        "I mean",
        "I used Redis and",
        "We chose WebRTC because",
        "The gateway routes events to",
        "First we validate the token,",
        "We deployed it on um",
        # User-reported mid-sentence thinking-pause cutoffs:
        "Can you",
        "The major architectural tradeoff is like",
        "Can I view the",
        "managing multiple agents on the interview side and",
        "Both the major architecture",
        "The tradeoff is",
        "Could you",
        "Tell me",
        "What is",
    ],
)
def test_incomplete_utterance_detected(text: str) -> None:
    assert is_incomplete_utterance(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Yes.",
        "No.",
        "Okay.",
        "Yes I do.",
        "Thank you.",
        "I used Redis for session checkpoints.",
        "What are your support hours?",
        "How many marks currently?",
        "Can you repeat the question?",
        "Both the major architecture and reliability parts are done.",
        "We switched to NVIDIA Magpie TTS for lower latency.",
    ],
)
def test_complete_utterance_passes_immediately(text: str) -> None:
    assert is_incomplete_utterance(text) is False


@pytest.mark.asyncio
async def test_complete_utterance_releases_with_zero_hold() -> None:
    strat = IncompleteUtteranceStopStrategy(hold_secs=1.0)
    stopped: list[object] = []

    @strat.event_handler("on_user_turn_stopped")
    async def _on_stopped(_s, params) -> None:
        stopped.append(params)

    await strat.handle_user_turn_started()
    await strat.process_frame(VADUserStartedSpeakingFrame())
    await strat.process_frame(VADUserStoppedSpeakingFrame())
    await strat.process_frame(
        TranscriptionFrame(text="I used Redis for caching.", user_id="u", timestamp="")
    )

    assert len(stopped) == 1
    assert strat.decision_scheduled is False


@pytest.mark.asyncio
async def test_thinking_pause_on_so_holds_and_merges_when_user_resumes() -> None:
    strat = IncompleteUtteranceStopStrategy(hold_secs=0.15)
    stopped: list[object] = []

    @strat.event_handler("on_user_turn_stopped")
    async def _on_stopped(_s, params) -> None:
        stopped.append(params)

    await strat.handle_user_turn_started()
    await strat.process_frame(VADUserStartedSpeakingFrame())
    await strat.process_frame(VADUserStoppedSpeakingFrame())
    await strat.process_frame(TranscriptionFrame(text="So", user_id="u", timestamp=""))

    # Must NOT cut the user off right away while they think
    assert len(stopped) == 0
    assert strat.decision_scheduled is True

    # User resumes speaking within the grace period
    await asyncio.sleep(0.04)
    await strat.process_frame(VADUserStartedSpeakingFrame())
    assert strat.decision_scheduled is False
    await strat.process_frame(VADUserStoppedSpeakingFrame())
    await strat.process_frame(
        TranscriptionFrame(text="we used WebRTC with SmartTurn.", user_id="u", timestamp="")
    )

    # Now releases immediately as ONE merged turn
    assert len(stopped) == 1
    assert strat.current_text() == "So we used WebRTC with SmartTurn."


@pytest.mark.asyncio
async def test_incomplete_tail_eventually_releases_after_hold_secs() -> None:
    strat = IncompleteUtteranceStopStrategy(hold_secs=0.06)
    stopped: list[object] = []

    @strat.event_handler("on_user_turn_stopped")
    async def _on_stopped(_s, params) -> None:
        stopped.append(params)

    await strat.handle_user_turn_started()
    await strat.process_frame(VADUserStartedSpeakingFrame())
    await strat.process_frame(VADUserStoppedSpeakingFrame())
    await strat.process_frame(
        TranscriptionFrame(text="We used Redis because", user_id="u", timestamp="")
    )

    assert len(stopped) == 0
    assert strat.decision_scheduled is True

    await asyncio.sleep(0.10)
    assert len(stopped) == 1
    assert strat.decision_scheduled is False


def test_build_user_turn_strategies_includes_incomplete_guard() -> None:
    strategies = build_user_turn_strategies(
        TurnTakingConfig(use_smart_turn=False, enable_incomplete_utterance_guard=True)
    )
    assert any(isinstance(s, SilentVADUserTurnStartStrategy) for s in strategies.start)
    assert any(isinstance(s, IncompleteUtteranceStopStrategy) for s in strategies.stop)


@pytest.mark.asyncio
async def test_silent_vad_start_fires_when_silent_but_blocks_while_bot_speaking() -> None:
    strat = SilentVADUserTurnStartStrategy()
    started: list[object] = []

    @strat.event_handler("on_user_turn_started")
    async def _on_started(_s, params) -> None:
        started.append(params)

    # Bot is silent -> VAD starts turn immediately so SmartTurn & Incomplete guard stay synced
    await strat.process_frame(VADUserStartedSpeakingFrame())
    assert len(started) == 1

    # Bot starts speaking -> VAD must NOT interrupt (MinWords + BackchannelFilter handle it)
    await strat.process_frame(BotStartedSpeakingFrame())
    await strat.process_frame(VADUserStartedSpeakingFrame())
    assert len(started) == 1

    # Bot stops speaking -> VAD starts turn again cleanly
    await strat.process_frame(BotStoppedSpeakingFrame())
    await strat.process_frame(VADUserStartedSpeakingFrame())
    assert len(started) == 2


@pytest.mark.asyncio
async def test_can_you_pause_merges_with_rest_of_question() -> None:
    """Mid-sentence pause on 'Can you' holds and merges with the rest of the question."""
    strat = IncompleteUtteranceStopStrategy(hold_secs=0.15)
    stopped: list[object] = []

    @strat.event_handler("on_user_turn_stopped")
    async def _on_stopped(_s, params) -> None:
        stopped.append(params)

    await strat.handle_user_turn_started()
    await strat.process_frame(VADUserStartedSpeakingFrame())
    await strat.process_frame(VADUserStoppedSpeakingFrame())
    await strat.process_frame(TranscriptionFrame(text="Can you", user_id="u", timestamp=""))

    assert len(stopped) == 0
    assert strat.decision_scheduled is True

    await asyncio.sleep(0.04)
    await strat.process_frame(VADUserStartedSpeakingFrame())
    await strat.process_frame(VADUserStoppedSpeakingFrame())
    await strat.process_frame(
        TranscriptionFrame(text="repeat the architecture question?", user_id="u", timestamp="")
    )

    assert len(stopped) == 1
    assert strat.current_text() == "Can you repeat the architecture question?"
