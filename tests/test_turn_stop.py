"""Tests for pause-safe `IncompleteUtteranceStopStrategy` (thinking pauses & fillers)."""

from __future__ import annotations

import asyncio

import pytest
from pipecat.frames.frames import (
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)

from voice_gateway.config import TurnTakingConfig
from voice_gateway.pipeline.builder import build_user_turn_strategies
from voice_gateway.pipeline.turn_stop import (
    IncompleteUtteranceStopStrategy,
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
        "I used Redis for session checkpoints.",
        "What are your support hours?",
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
    assert any(isinstance(s, IncompleteUtteranceStopStrategy) for s in strategies.stop)
