"""Tests for Layer 1 gateway-side agent policy, guardrails, sanitization, and loop breaker."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import ClassVar

import pytest
from pipecat.frames.frames import AggregatedTextFrame, LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, run_test

from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.config import AgentPolicyConfig, BridgeConfig, load_config
from voice_gateway.contract.events import SessionEnded, TranscriptFinal
from voice_gateway.pipeline.agent_processor import AgentBridgeProcessor
from voice_gateway.pipeline.guardrails import (
    SessionPolicyGuard,
    contains_profanity,
    is_user_exit_command,
    sanitize_spoken_text,
)
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.session.models import SessionRecord
from voice_gateway.session.store import MemorySessionStore


def test_sanitize_spoken_text_strips_markdown_code_and_urls() -> None:
    raw = (
        "## Summary\n"
        "- Use **Redis** with `EX` TTL.\n"
        "See [the docs](https://example.com/docs) or https://foo.bar/baz\n"
        "```python\nprint('secret')\n```"
    )
    cleaned = sanitize_spoken_text(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "##" not in cleaned
    assert "https://" not in cleaned
    assert "print(" not in cleaned
    assert "Use Redis with EX TTL." in cleaned
    assert "the docs" in cleaned


def test_profanity_detection_english_and_hinglish_without_false_positives() -> None:
    assert contains_profanity("This is fucking broken") is True
    assert contains_profanity("अरे मादरचोद सुन नहीं रहा है?") is True
    assert contains_profanity("he bhosdike") is True
    # Must NOT trigger false positives on benign words
    assert contains_profanity("I built a classic microservices assessment platform") is False
    assert contains_profanity("Let us discuss Redis caching and WebRTC.") is False


def test_user_exit_phrase_matching() -> None:
    phrases = AgentPolicyConfig().user_exit_phrases
    assert is_user_exit_command("end the interview", phrases) is True
    assert is_user_exit_command("Okay, just end the interview.", phrases) is True
    assert is_user_exit_command("Your interview should be closed right now.", phrases) is True
    assert is_user_exit_command("Please stop the session now.", phrases) is True
    assert is_user_exit_command("Let us talk about interview system design.", phrases) is False
    assert (
        is_user_exit_command(
            "So at this page you should end the interview and route it to a",
            phrases,
        )
        is False
    )


def test_toml_per_agent_policy_inheritance(tmp_path: Path) -> None:
    cfg, _secrets = load_config(Path("config/gateway.toml"))
    echo_pol = cfg.policy_for("echo")
    default_pol = cfg.policy_for("custom-agent")

    assert echo_pol.profanity_action == "pass"
    assert echo_pol.enable_user_exit_phrases is False
    assert echo_pol.max_consecutive_duplicate_replies == 0
    assert default_pol.max_turns == 50
    assert default_pol.profanity_action == "warn_and_skip"
    assert default_pol.max_reply_chars_per_turn == 1200

    override_toml = tmp_path / "override.toml"
    override_toml.write_text(
        """
[agent_policy]
max_turns = 50
profanity_action = "warn_and_skip"
max_reply_chars_per_turn = 1200

[agent_policies.test-bot]
max_turns = 30
max_reply_chars_per_turn = 900
min_user_words = 2
""".strip()
        + "\n",
        encoding="utf-8",
    )
    override_cfg, _ = load_config(override_toml)
    bot_pol = override_cfg.policy_for("test-bot")
    assert bot_pol.max_turns == 30
    assert bot_pol.profanity_action == "warn_and_skip"
    assert bot_pol.max_reply_chars_per_turn == 900
    assert bot_pol.min_user_words == 2


def test_policy_guard_profanity_strikes_duration_and_turn_limits() -> None:
    clock = [0.0]
    guard = SessionPolicyGuard(
        AgentPolicyConfig(
            max_turns=2,
            max_session_duration_s=100.0,
            profanity_action="warn_and_skip",
            max_profanity_warnings=1,
            min_user_chars=2,
        ),
        clock=lambda: clock[0],
    )

    # 1-char noise dropped
    assert guard.check_user_input("a").action == "drop"

    # First profanity -> warn_and_skip (does NOT consume a normal turn)
    v1 = guard.check_user_input("what the fuck")
    assert v1.action == "warn_and_skip"
    assert guard.turn_count == 0

    # Two normal turns allowed
    assert guard.check_user_input("First real answer.").action == "allow"
    assert guard.check_user_input("Second real answer.").action == "allow"

    # Third turn hits max_turns -> end_session
    v_max = guard.check_user_input("Third real answer.")
    assert v_max.action == "end_session"
    assert v_max.reason == "max_turns_reached"

    # Second profanity exceeds max_profanity_warnings=1 -> end_session
    guard2 = SessionPolicyGuard(
        AgentPolicyConfig(profanity_action="warn_and_skip", max_profanity_warnings=1),
        clock=lambda: clock[0],
    )
    assert guard2.check_user_input("bullshit").action == "warn_and_skip"
    v_end = guard2.check_user_input("bullshit again")
    assert v_end.action == "end_session"
    assert v_end.reason == "profanity_limit_exceeded"

    # Wall-clock limit
    clock[0] = 200.0
    v_dur = guard.check_user_input("Hello?")
    assert v_dur.action == "end_session"
    assert v_dur.reason == "max_session_duration_reached"


def test_policy_guard_drops_stray_single_words_when_min_user_words_is_two() -> None:
    """min_user_words=2 drops stray 1-word pickups while allowing explicit 1-word intents."""
    cfg, _ = load_config(Path("config/gateway.toml"))
    assert cfg.stt.languages == ["en-IN", "en-US"]

    strict_pol = AgentPolicyConfig(min_user_words=2)
    guard = SessionPolicyGuard(strict_pol)

    # Stray single-word noise / side-speech is dropped silently without consuming a turn
    v_noise = guard.check_user_input("Sarah")
    assert v_noise.action == "drop"
    assert v_noise.reason == "below_min_user_words"
    assert guard.turn_count == 0

    # Explicit single-word conversational intents still pass
    for word in ("Hello", "Ready", "Yes", "No", "Repeat"):
        v_ok = guard.check_user_input(word)
        assert v_ok.action == "allow"

    # Full multi-word question passes
    v_q = guard.check_user_input("How many marks currently?")
    assert v_q.action == "allow"

    # Echo policy still permits single arbitrary words
    echo_guard = SessionPolicyGuard(cfg.policy_for("echo"))
    assert echo_guard.check_user_input("Sarah").action == "allow"


def test_policy_guard_char_cap_and_loop_breaker() -> None:
    guard = SessionPolicyGuard(
        AgentPolicyConfig(
            max_reply_chars_per_turn=25,
            max_consecutive_duplicate_replies=2,
        )
    )
    r1 = guard.filter_agent_chunk("t1", "This is a very long reply that exceeds twenty five chars.")
    assert r1.truncated is True
    assert len(r1.text) <= 25
    # Subsequent chunk on same turn gets dropped
    r2 = guard.filter_agent_chunk("t1", "More text")
    assert r2.text == ""
    assert r2.truncated is True
    assert guard.finalize_agent_turn("t1") is False

    # Loop breaker: 2 consecutive duplicates after original reply -> trips on 3rd identical turn
    g_loop = SessionPolicyGuard(AgentPolicyConfig(max_consecutive_duplicate_replies=2))
    for tid, expected_trip in (("a", False), ("b", False), ("c", True)):
        g_loop.filter_agent_chunk(tid, "That wraps up all three rounds.")
        assert g_loop.finalize_agent_turn(tid) is expected_trip


@pytest.mark.asyncio
async def test_pipeline_profanity_and_exit_never_reach_agent() -> None:
    """Layer 1 blocks profanity and handles spoken exit BEFORE the agent sees them."""

    class _TrackingAgent(AgentHandler):
        agent_id: ClassVar[str] = "tracked"

        def __init__(self) -> None:
            self.seen_turns: list[str] = []

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            self.seen_turns.append(event.text)
            yield "## Answer\n- Use **Redis** at https://redis.io."

    agent = _TrackingAgent()
    reg = AgentRegistry()
    reg.register(agent)
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="pol-1", agent_id="tracked"))
    agent_sess = await bridge.open_session(agent_id="tracked", session_id="pol-1")

    ended_reasons: list[str] = []

    async def _on_end(reason: str) -> None:
        ended_reasons.append(reason)

    proc = AgentBridgeProcessor(
        session=agent_sess,
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(),
        policy=AgentPolicyConfig(
            profanity_action="warn_and_skip",
            max_profanity_warnings=2,
            enable_user_exit_phrases=True,
            strip_markdown=True,
        ),
        emit_captions=False,
        on_session_end=_on_end,
    )

    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "What the fuck is this?"})
    ctx_profane = LLMContext(messages=list(ctx.get_messages()))

    ctx.add_message({"role": "user", "content": "How should we persist state?"})
    ctx_clean = LLMContext(messages=list(ctx.get_messages()))

    ctx.add_message({"role": "user", "content": "Okay, just end the interview."})
    ctx_exit = LLMContext(messages=list(ctx.get_messages()))

    down, _up = await run_test(
        proc,
        frames_to_send=[
            LLMContextFrame(context=ctx_profane),
            SleepFrame(sleep=0.04),
            LLMContextFrame(context=ctx_clean),
            SleepFrame(sleep=0.05),
            LLMContextFrame(context=ctx_exit),
            SleepFrame(sleep=0.04),
        ],
    )

    # Only the clean question reached the agent! Profanity & exit command were intercepted.
    assert agent.seen_turns == ["How should we persist state?"]

    spoken = [
        f.text for f in down if isinstance(f, LLMTextFrame | AggregatedTextFrame) and f.text.strip()
    ]
    assert any("respectful" in s.lower() for s in spoken)
    assert any("Use Redis" in s and "**" not in s and "https://" not in s for s in spoken)
    assert any("ending the session" in s.lower() for s in spoken)
    assert ended_reasons == ["user_exit_command"]


@pytest.mark.asyncio
async def test_pipeline_loop_breaker_and_blocked_agent_end() -> None:
    """Loop breaker ends session when an agent repeats itself consecutively."""

    class _StuckRepeatingAgent(AgentHandler):
        agent_id: ClassVar[str] = "stuck"

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            yield "That wraps up all three rounds of our mock interview."

    reg = AgentRegistry()
    reg.register(_StuckRepeatingAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="pol-loop", agent_id="stuck"))
    agent_sess = await bridge.open_session(agent_id="stuck", session_id="pol-loop")

    ended_reasons: list[str] = []

    async def _on_end(reason: str) -> None:
        ended_reasons.append(reason)

    proc = AgentBridgeProcessor(
        session=agent_sess,
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(),
        policy=AgentPolicyConfig(
            max_consecutive_duplicate_replies=1,
            allow_agent_end_session=False,
        ),
        emit_captions=False,
        on_session_end=_on_end,
    )

    # Verify allow_agent_end_session=False ignores agent's own SessionEnded
    await proc._handle_agent_session_ended(
        SessionEnded(agent_id="stuck", session_id="pol-loop", seq=1, reason="agent_tried")
    )
    assert ended_reasons == []

    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "First user message."})
    ctx1 = LLMContext(messages=list(ctx.get_messages()))
    ctx.add_message({"role": "user", "content": "Second user message."})
    ctx2 = LLMContext(messages=list(ctx.get_messages()))

    down, _up = await run_test(
        proc,
        frames_to_send=[
            LLMContextFrame(context=ctx1),
            SleepFrame(sleep=0.05),
            LLMContextFrame(context=ctx2),
            SleepFrame(sleep=0.05),
        ],
    )

    spoken = [
        f.text for f in down if isinstance(f, LLMTextFrame | AggregatedTextFrame) and f.text.strip()
    ]
    assert any("repeating itself" in s.lower() for s in spoken)
    assert ended_reasons == ["agent_loop_detected"]
