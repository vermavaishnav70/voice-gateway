"""Concurrency load test (1 session vs 10 concurrent sessions with fake providers).

Measures latency p50/p95/p99, error count, and process RSS memory without hitting
external API rate limits or incurring provider cost.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Literal

from loguru import logger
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

from voice_gateway.agents.echo import EchoAgent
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


class _FakePlaybackSink(FrameProcessor):
    """Emits BotStarted/BotStoppedSpeakingFrame once per full assistant turn."""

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


async def _run_one_session(
    session_idx: int,
    turns_per_session: int,
    bridge: InProcessBridge,
    store: MemorySessionStore,
    tts_latency_s: float,
) -> list[dict]:
    session_id = f"load-sess-{session_idx}"
    await store.create(SessionRecord(session_id=session_id, agent_id="echo"))
    agent_session = await bridge.open_session(agent_id="echo", session_id=session_id)
    tracer = TurnTracer(session_id=session_id, agent_id="echo", output_path=None)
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
    sink = _FakePlaybackSink()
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
        questions = [
            "What are your support hours?",
            "How much does the Pro pricing plan cost?",
            "How does provider failover work?",
        ]
        for t in range(turns_per_session):
            q = questions[t % len(questions)]
            sink.reset_turn()
            await worker.queue_frame(VADUserStartedSpeakingFrame())
            await worker.queue_frame(VADUserStoppedSpeakingFrame())
            await worker.queue_frame(TranscriptionFrame(text=q, user_id="u", timestamp=""))
            ctx.add_message({"role": "user", "content": q})
            await worker.queue_frame(LLMContextFrame(context=ctx))
            await asyncio.wait_for(sink.turn_done.wait(), timeout=5.0)
            # Yield briefly so TurnTracer processes BotStoppedSpeakingFrame before next turn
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
        await agent_session.close("load_test_done")
    return [t.to_dict() for t in tracer.completed_turns]


async def _run_one_s2s_session(
    session_idx: int,
    turns_per_session: int,
    bridge: InProcessBridge,
    store: MemorySessionStore,
    model_latency_s: float,
) -> list[dict]:
    session_id = f"load-s2s-{session_idx}"
    await store.create(SessionRecord(session_id=session_id, agent_id="echo", voice_mode="s2s"))
    agent_session = await bridge.open_session(agent_id="echo", session_id=session_id)
    tracer = S2STurnTracer(session_id=session_id, agent_id="echo", output_path=None)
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
        questions = [
            "What are your support hours?",
            "How much does the Pro pricing plan cost?",
            "How does provider failover work?",
        ]
        for t in range(turns_per_session):
            q = questions[t % len(questions)]
            await llm.simulate_user_turn(q)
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
        await agent_session.close("load_test_done")
    return [t.to_dict() for t in tracer.completed_turns]


async def run_benchmark(
    sessions: int,
    turns: int,
    tts_latency_s: float,
    *,
    voice_mode: Literal["cascade", "s2s"] = "cascade",
) -> dict:
    reg = AgentRegistry()
    reg.register(EchoAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()

    t0 = time.perf_counter()
    cpu0 = time.process_time()
    if voice_mode == "s2s":
        coros = [
            _run_one_s2s_session(i, turns, bridge, store, tts_latency_s) for i in range(sessions)
        ]
    else:
        coros = [_run_one_session(i, turns, bridge, store, tts_latency_s) for i in range(sessions)]
    results = await asyncio.gather(*coros, return_exceptions=True)
    wall_s = time.perf_counter() - t0
    cpu_s = time.process_time() - cpu0

    all_records: list[dict] = []
    errors = 0
    for idx, item in enumerate(results):
        if isinstance(item, Exception):
            errors += 1
            logger.error(f"Load test session {idx} failed [{voice_mode}]: {item!r}")
            print(
                f"ERROR: load test [{voice_mode}] session {idx} failed: {item!r}",
                file=sys.stderr,
            )
        else:
            all_records.extend(item)

    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss is in bytes; Linux is KiB
    rss_mb = raw_rss / (1024 * 1024) if sys.platform == "darwin" else raw_rss / 1024.0
    return {
        "voice_mode": voice_mode,
        "sessions": sessions,
        "turns_per_session": turns,
        "completed_turns": len(all_records),
        "errors": errors,
        "wall_s": round(wall_s, 3),
        "cpu_s": round(cpu_s, 3),
        "cpu_pct": round(100.0 * cpu_s / wall_s, 1) if wall_s > 0 else 0.0,
        "max_rss_mb": round(rss_mb, 1),
        "provider_latency_ms": round(tts_latency_s * 1000.0, 1),
        "platform": (
            f"{platform.system()} {platform.machine()} / Python {platform.python_version()}"
        ),
        "summary": summarize_records(all_records),
    }


async def _amain() -> None:
    parser = argparse.ArgumentParser(description="Voice Gateway concurrency benchmark")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--tts-latency-ms", type=float, default=20.0)
    parser.add_argument("--mode", choices=("cascade", "s2s", "both"), default="cascade")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    modes: tuple[Literal["cascade", "s2s"], ...] = (
        ("cascade", "s2s") if args.mode == "both" else (args.mode,)
    )
    all_runs: list[dict] = []
    failed = False
    for mode in modes:
        for n_sessions in (1, 10):
            res = await run_benchmark(
                n_sessions,
                args.turns,
                args.tts_latency_ms / 1000.0,
                voice_mode=mode,
            )
            all_runs.append(res)
            expected_turns = n_sessions * args.turns
            if res["errors"] > 0 or res["completed_turns"] < expected_turns:
                failed = True
            print(
                f"\n=== Load test [{mode}]: {n_sessions} session(s) x {args.turns} turns "
                f"(completed={res['completed_turns']}/{expected_turns}, errors={res['errors']}, "
                f"wall={res['wall_s']}s, cpu={res['cpu_s']}s ({res['cpu_pct']}%), "
                f"max_rss={res['max_rss_mb']} MB) ==="
            )
            print(format_report(res["summary"]))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_runs, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")

    if failed:
        print(
            "\nLoad test FAILED: one or more runs had errors or incomplete turns.",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(_amain())
