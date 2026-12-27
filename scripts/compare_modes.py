"""Gate 7 comparison: Cascade (STT -> Agent -> TTS) vs Speech-to-Speech (S2S)
on the exact same multi-turn conversations across the exact same agents.

Runs both `faq` and `interview` agents with zero agent-side changes and compares:
- Per-stage latency (p50 / p95 / mean, with sample count n)
- Reply parity (identical agent replies produced in both modes)
- Transcript & checkpoint persistence in SessionStore
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    LLMContextFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from voice_gateway.agents.faq import FAQAgent
from voice_gateway.agents.interview import InterviewPanelAgent
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.config import BridgeConfig
from voice_gateway.pipeline.agent_processor import AgentBridgeProcessor
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.pipeline.s2s import AgentTurnRelay, S2SSessionProcessor, S2STurnTracer
from voice_gateway.providers.fake import FakeLiveS2SService, FakeTTSService
from voice_gateway.session.models import SessionRecord
from voice_gateway.session.store import MemorySessionStore
from voice_gateway.tracing.report import format_report, summarize_records
from voice_gateway.tracing.turn_tracer import TurnTracer

CONVERSATIONS: dict[str, list[str]] = {
    "faq": [
        "What are your support hours?",
        "How much does the Pro pricing plan cost?",
        "How does provider failover work?",
        "Can you book me a flight to Paris?",
    ],
    "interview": [
        "Hello, I am ready to start the interview.",
        (
            "I decoupled the voice gateway from the agents using a versioned "
            "WebSocket contract and bounded queues."
        ),
        "I used Redis for session checkpoints so sessions recover cleanly after a gateway restart.",
    ],
}


class _CascadePlaybackSink(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self._speaking = False
        self._in_flight_tts = 0
        self._saw_tts = False
        self._saw_end = False
        self.turn_done = asyncio.Event()

    def reset_turn(self) -> None:
        self._saw_tts = False
        self._saw_end = False
        self.turn_done.clear()

    async def _maybe_finish(self, direction: FrameDirection) -> None:
        if self._saw_end and self._saw_tts and self._in_flight_tts == 0:
            if self._speaking:
                self._speaking = False
                await self.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
                await self.push_frame(BotStoppedSpeakingFrame(), direction)
            self.turn_done.set()

    async def process_frame(self, frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        name = frame.__class__.__name__
        if name == "TTSStartedFrame":
            self._in_flight_tts += 1
            self._saw_tts = True
            if not self._speaking:
                self._speaking = True
                await self.push_frame(BotStartedSpeakingFrame(), direction)
        elif name == "TTSStoppedFrame":
            self._in_flight_tts = max(0, self._in_flight_tts - 1)
            await self.push_frame(frame, direction)
            await self._maybe_finish(direction)
            return
        elif name == "LLMFullResponseEndFrame":
            self._saw_end = True
            await self.push_frame(frame, direction)
            await self._maybe_finish(direction)
            return
        await self.push_frame(frame, direction)


@dataclass
class ModeRun:
    voice_mode: str
    agent_id: str
    turns: list[dict[str, Any]]
    replies: list[str]
    transcript_count: int


async def _run_cascade_conversation(
    agent_id: str,
    utterances: list[str],
    *,
    tts_latency_s: float = 0.02,
) -> ModeRun:
    reg = AgentRegistry()
    reg.register(FAQAgent())
    reg.register(InterviewPanelAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()

    session_id = f"cmp-cascade-{agent_id}"
    await store.create(
        SessionRecord(session_id=session_id, agent_id=agent_id, voice_mode="cascade")
    )
    agent_session = await bridge.open_session(agent_id=agent_id, session_id=session_id)
    tracer = TurnTracer(session_id=session_id, agent_id=agent_id, output_path=None)
    heard_tap = HeardTextTap()
    proc = AgentBridgeProcessor(
        session=agent_session,
        store=store,
        heard_tap=heard_tap,
        bridge_config=BridgeConfig(),
        tracer=tracer,
        emit_captions=False,
    )
    tts = FakeTTSService(latency_s=tts_latency_s, chunks_per_utterance=2)
    sink = _CascadePlaybackSink()
    pipeline = Pipeline([proc, tts, sink, heard_tap])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        observers=[tracer],
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def _feed() -> None:
        ctx = LLMContext()
        for text in utterances:
            sink.reset_turn()
            await worker.queue_frame(VADUserStartedSpeakingFrame())
            await worker.queue_frame(VADUserStoppedSpeakingFrame())
            await worker.queue_frame(TranscriptionFrame(text=text, user_id="u", timestamp=""))
            ctx.add_message({"role": "user", "content": text})
            await worker.queue_frame(LLMContextFrame(context=ctx))
            await asyncio.wait_for(sink.turn_done.wait(), timeout=5.0)
            await asyncio.sleep(0.01)
        await worker.queue_frame(EndFrame())

    runner_task = asyncio.create_task(runner.run())
    try:
        await asyncio.sleep(0.03)
        await _feed()
        await runner_task
    finally:
        if not runner_task.done():
            runner_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner_task
        await agent_session.close("compare_modes_done")

    rec = await store.get(session_id)
    turns = [t.to_dict() for t in tracer.completed_turns]
    replies = [str(t.get("assistant_text") or "").strip() for t in turns]
    return ModeRun(
        voice_mode="cascade",
        agent_id=agent_id,
        turns=turns,
        replies=replies,
        transcript_count=len(rec.transcript) if rec else 0,
    )


async def _run_s2s_conversation(
    agent_id: str,
    utterances: list[str],
    *,
    model_latency_s: float = 0.02,
) -> ModeRun:
    reg = AgentRegistry()
    reg.register(FAQAgent())
    reg.register(InterviewPanelAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()

    session_id = f"cmp-s2s-{agent_id}"
    await store.create(SessionRecord(session_id=session_id, agent_id=agent_id, voice_mode="s2s"))
    agent_session = await bridge.open_session(agent_id=agent_id, session_id=session_id)
    tracer = S2STurnTracer(session_id=session_id, agent_id=agent_id, output_path=None)
    heard_tap = HeardTextTap()
    relay = AgentTurnRelay(
        session=agent_session,
        store=store,
        heard_tap=heard_tap,
        bridge_config=BridgeConfig(),
        tracer=tracer,
    )
    llm = FakeLiveS2SService(model_latency_s=model_latency_s)

    async def _ask_agent(params) -> None:
        args = params.arguments or {}
        res = await relay.ask(str(args.get("user_text", "")))
        await params.result_callback(res.to_tool_payload())

    llm.register_function("ask_agent", _ask_agent)
    session_proc = S2SSessionProcessor(relay=relay, store=store)
    pipeline = Pipeline([llm, session_proc, heard_tap])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        observers=[tracer],
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def _feed() -> None:
        for text in utterances:
            await llm.simulate_user_turn(text)
            await asyncio.sleep(0.01)
        await worker.queue_frame(EndFrame())

    runner_task = asyncio.create_task(runner.run())
    try:
        await asyncio.sleep(0.03)
        await _feed()
        await runner_task
    finally:
        if not runner_task.done():
            runner_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner_task
        await agent_session.close("compare_modes_done")

    rec = await store.get(session_id)
    turns = [t.to_dict() for t in tracer.completed_turns]
    replies = [str(t.get("assistant_text") or "").strip() for t in turns]
    return ModeRun(
        voice_mode="s2s",
        agent_id=agent_id,
        turns=turns,
        replies=replies,
        transcript_count=len(rec.transcript) if rec else 0,
    )


async def run_comparison(provider_latency_s: float = 0.02) -> dict[str, Any]:
    cascade_turns: list[dict[str, Any]] = []
    s2s_turns: list[dict[str, Any]] = []
    parity_by_agent: dict[str, dict[str, Any]] = {}

    for agent_id, utterances in CONVERSATIONS.items():
        c_run = await _run_cascade_conversation(
            agent_id, utterances, tts_latency_s=provider_latency_s
        )
        s_run = await _run_s2s_conversation(
            agent_id, utterances, model_latency_s=provider_latency_s
        )
        cascade_turns.extend(c_run.turns)
        s2s_turns.extend(s_run.turns)
        if len(c_run.replies) != len(utterances) or len(s_run.replies) != len(utterances):
            raise AssertionError(
                f"Turn count mismatch for agent '{agent_id}': expected {len(utterances)}, "
                f"got cascade={len(c_run.replies)}, s2s={len(s_run.replies)}"
            )
        exact_matches = sum(1 for a, b in zip(c_run.replies, s_run.replies, strict=True) if a == b)
        parity_by_agent[agent_id] = {
            "turns": len(utterances),
            "exact_reply_matches": exact_matches,
            "cascade_transcript_entries": c_run.transcript_count,
            "s2s_transcript_entries": s_run.transcript_count,
            "parity_ok": (
                exact_matches == len(utterances)
                and c_run.transcript_count == s_run.transcript_count
            ),
        }

    return {
        "provider_latency_ms": round(provider_latency_s * 1000.0, 1),
        "parity_by_agent": parity_by_agent,
        "cascade": summarize_records(cascade_turns),
        "s2s": summarize_records(s2s_turns),
    }


async def _amain() -> None:
    parser = argparse.ArgumentParser(description="Gate 7 Cascade vs S2S comparison")
    parser.add_argument("--provider-latency-ms", type=float, default=20.0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    result = await run_comparison(args.provider_latency_ms / 1000.0)
    print("\n=== Gate 7 Comparison: Same Conversations (FAQ + Interview) ===")
    parity_failed = False
    for agent_id, stats in result["parity_by_agent"].items():
        if not stats.get("parity_ok", False):
            parity_failed = True
        print(
            f"  agent={agent_id:<10} turns={stats['turns']} "
            f"exact_reply_matches={stats['exact_reply_matches']}/{stats['turns']} "
            f"transcript_entries(cascade={stats['cascade_transcript_entries']}, "
            f"s2s={stats['s2s_transcript_entries']})"
        )
    print("\n--- Cascade (STT -> Agent -> TTS) ---")
    print(format_report(result["cascade"]))
    print("\n--- Speech-to-Speech (S2S -> ask_agent -> Native Audio) ---")
    print(format_report(result["s2s"]))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if parity_failed:
        print(
            "\nParity comparison FAILED: cascade and s2s outputs did not match.",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(_amain())
