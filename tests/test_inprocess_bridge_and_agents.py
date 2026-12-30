"""InProcessBridge, EchoAgent, and LocalTextHarness tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import ClassVar

import pytest

from voice_gateway.agents.echo import EchoAgent
from voice_gateway.bridge.base import AgentUnavailable
from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.contract.events import (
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
async def test_local_text_harness_with_echo_agent() -> None:
    harness = LocalTextHarness(EchoAgent(), session_id="echo-local-1")
    await harness.start()
    res = await harness.say("hello gateway")
    assert res.full_text == "You said: hello gateway"
    await harness.close()
