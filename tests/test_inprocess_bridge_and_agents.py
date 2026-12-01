"""Gate 1-3 InProcessBridge, Echo, Interview Panel, Adapter, FAQ, and LocalTextHarness tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import ClassVar

import httpx
import pytest
from fastapi import FastAPI, Form
from fastapi.responses import StreamingResponse

from voice_gateway.agents.echo import EchoAgent
from voice_gateway.agents.interview import InterviewPanelAgent
from voice_gateway.agents.interview_panel_adapter import MultiAgentInterviewPanelAdapter
from voice_gateway.bridge.base import AgentUnavailable
from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.contract.events import (
    PlaybackFinished,
    Speak,
    StopSpeaking,
    TranscriptFinal,
    UserInterrupted,
)
from voice_gateway.sdk.local_test import LocalTextHarness


class _MultiChunkSlowAgent(AgentHandler):
    agent_id: ClassVar[str] = "slow_multi"

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        yield "First sentence."
        await asyncio.sleep(0.05)
        yield "Second sentence that should be cancelled."
        await asyncio.sleep(0.05)
        yield "Third sentence never sent."


class _SelfStoppingAgent(AgentHandler):
    agent_id: ClassVar[str] = "self_stop"

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        yield "Starting reply."
        ctx.request_stop_speaking()
        yield "Withdrawn chunk."


@pytest.mark.asyncio
async def test_inprocess_bridge_echo_and_unavailable() -> None:
    reg = AgentRegistry()
    reg.register(EchoAgent())
    bridge = InProcessBridge(reg)

    with pytest.raises(AgentUnavailable):
        await bridge.open_session(agent_id="missing", session_id="s-0")

    sess = await bridge.open_session(agent_id="echo", session_id="s-1")
    await sess.send(
        TranscriptFinal(
            agent_id="echo",
            session_id="s-1",
            seq=2,
            turn_id="t-1",
            text="hello world",
        )
    )
    events = []
    async for ev in sess.events():
        events.append(ev)
        if isinstance(ev, Speak) and ev.final:
            break
    await sess.close()

    texts = [ev.text for ev in events if isinstance(ev, Speak) and ev.text]
    assert texts == ["You said: hello world"]
    assert isinstance(events[-1], Speak)
    assert events[-1].final is True


@pytest.mark.asyncio
async def test_inprocess_bridge_cancels_turn_and_drops_stale_speak() -> None:
    reg = AgentRegistry()
    reg.register(_MultiChunkSlowAgent())
    bridge = InProcessBridge(reg)
    sess = await bridge.open_session(agent_id="slow_multi", session_id="s-2")

    await sess.send(
        TranscriptFinal(
            agent_id="slow_multi",
            session_id="s-2",
            seq=2,
            turn_id="t-cancel",
            text="tell me a story",
        )
    )
    await asyncio.sleep(0.015)
    await sess.send(
        UserInterrupted(
            agent_id="slow_multi",
            session_id="s-2",
            seq=3,
            turn_id="t-cancel",
            heard_text="First sentence.",
        )
    )
    # Give any stray task time to settle; no second/third chunks may appear
    await asyncio.sleep(0.08)
    await sess.close()

    collected = [ev async for ev in sess.events()]
    texts = [ev.text for ev in collected if isinstance(ev, Speak)]
    assert all("Third sentence" not in t for t in texts)


@pytest.mark.asyncio
async def test_inprocess_bridge_stop_speaking() -> None:
    reg = AgentRegistry()
    reg.register(_SelfStoppingAgent())
    bridge = InProcessBridge(reg)
    sess = await bridge.open_session(agent_id="self_stop", session_id="s-stop")

    await sess.send(
        TranscriptFinal(
            agent_id="self_stop",
            session_id="s-stop",
            seq=2,
            turn_id="t-stop",
            text="go",
        )
    )
    seen = []
    async for ev in sess.events():
        seen.append(ev)
        if isinstance(ev, StopSpeaking):
            break
    await sess.close()
    assert any(isinstance(ev, StopSpeaking) and ev.turn_id == "t-stop" for ev in seen)


@pytest.mark.asyncio
async def test_interview_agent_full_flow_idempotent_scoring_and_interruption_history() -> None:
    agent = InterviewPanelAgent()
    harness = LocalTextHarness(agent, session_id="int-1")
    await harness.start()

    # Turn 1: intro + Q1
    r1 = await harness.say("Hi, I am ready to start.", auto_playback_finished=False)
    assert "system design interview" in r1.full_text.lower()
    # Interrupt mid-turn: only heard_text should be committed to agent history
    await harness.interrupt(r1.turn_id, "Welcome to your system design interview.")
    state = agent.get_state("int-1")
    assert state is not None
    assistant_entries = [m for m in state.history if m["role"] == "assistant"]
    assert len(assistant_entries) == 1
    assert assistant_entries[0]["text"] == "Welcome to your system design interview."

    # Turn 2..4: answer all 3 questions -> scorecard
    r2 = await harness.say(
        "I would separate WebRTC audio pipeline, STT, TTS, WebSocket bridge, "
        "and bounded queues for low latency."
    )
    assert "disconnects mid-turn" in r2.full_text.lower()
    assert r2.checkpoint is not None
    assert "architecture" in r2.checkpoint["scores"]

    # Re-sending same turn_id must not double-score
    prev_score_count = len(state.scored_turn_ids)
    await agent.on_playback_finished(
        PlaybackFinished(agent_id="interview", session_id="int-1", seq=99, turn_id=r2.turn_id)
    )
    assert len(state.scored_turn_ids) == prev_score_count

    r3 = await harness.say(
        "I would use heartbeats, cancel the turn, play a filler on timeout, "
        "and resume from Redis checkpoint."
    )
    assert "evaluate turn-end" in r3.full_text.lower()

    r4 = await harness.say(
        "Measure WER, p95 latency, backchannel false stops, and interruption "
        "accuracy on a benchmark dataset."
    )
    assert "scorecard" in r4.full_text.lower()

    # Resume a fresh agent instance from the saved checkpoint
    agent2 = InterviewPanelAgent()
    harness2 = LocalTextHarness(agent2, session_id="int-1")
    await harness2.start(resumed=True, checkpoint=r4.checkpoint)
    r5 = await harness2.say("Thanks!")
    assert "complete" in r5.full_text.lower()
    await harness.close()
    await harness2.close()


@pytest.mark.asyncio
async def test_faq_eval_exceeds_90_percent_target() -> None:
    from evals.faq.run_faq_eval import TARGET_MIN_ACCURACY, run_faq_eval

    acc, failures = await run_faq_eval()
    assert acc > TARGET_MIN_ACCURACY, f"FAQ accuracy {acc:.1%} failed: {failures}"


@pytest.mark.asyncio
async def test_multi_agent_interview_panel_http_sse_adapter() -> None:
    """Tests MultiAgentInterviewPanelAdapter against the exact Panel API schema."""
    fake_panel = FastAPI()
    turn_counter = [0]
    seen_voice_modes: list[bool] = []

    @fake_panel.post("/api/sessions", status_code=201)
    async def create_panel_session(
        job_role: str = Form(...),
        job_description: str = Form(...),
        difficulty: str = Form(default="medium"),
        voice_mode: bool = Form(default=False),
        max_turns: int = Form(default=9),
    ):
        seen_voice_modes.append(voice_mode)
        return {
            "session_id": "panel-sess-42",
            "status": "active",
            "job_role": job_role,
            "difficulty": difficulty,
            "max_turns": max_turns,
            "voice_mode": voice_mode,
        }

    @fake_panel.post("/api/sessions/{sid}/turn")
    async def panel_turn(sid: str):
        turn_counter[0] += 1
        idx = turn_counter[0]

        async def gen():
            if idx == 1:
                chunks = [
                    {"type": "token", "content": "Tell me about "},
                    {"type": "token", "content": "your distributed cache. "},
                    {"type": "token", "content": "How did you handle eviction?"},
                    {"type": "agent_done", "agent": "technical"},
                ]
                for item in chunks:
                    yield f"data: {json.dumps(item)}\n\n"
            else:
                done = {"type": "session_complete", "scorecard_ready": True}
                yield f"data: {json.dumps(done)}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @fake_panel.get("/api/sessions/{sid}/scorecard")
    async def panel_scorecard(sid: str):
        return {
            "session_id": sid,
            "summary": "Strong architectural depth.",
            "strengths": ["Clear trade-offs"],
            "improvement_areas": ["More metrics"],
            "resume_accuracy": {
                "verified_claims": [],
                "unverified_claims": [],
                "inflated_claims": [],
            },
            "per_dimension_scores": {"technical_depth": 9},
            "final_score": 88,
            "hire_recommendation": "yes",
        }

    transport = httpx.ASGITransport(app=fake_panel)
    async with httpx.AsyncClient(transport=transport, base_url="http://panel.local") as client:
        adapter = MultiAgentInterviewPanelAdapter(http_client=client)
        harness = LocalTextHarness(
            adapter,
            agent_config={"job_role": "Backend Engineer", "difficulty": "hard"},
        )
        await harness.start()

        r1 = await harness.say("Ready for the interview.")
        assert seen_voice_modes == [False]  # Panel TTS disabled; gateway owns audio
        assert len(r1.chunks) == 2  # Streamed sentence by sentence!
        assert r1.chunks[0] == "Tell me about your distributed cache."
        assert r1.chunks[1] == "How did you handle eviction?"
        assert r1.checkpoint is not None
        assert r1.checkpoint["panel_session_id"] == "panel-sess-42"

        r2 = await harness.say("We used LRU with TTL jitter.")
        assert "88 out of 100" in r2.full_text
        assert "yes" in r2.full_text
        await harness.close()
