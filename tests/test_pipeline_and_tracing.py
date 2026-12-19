"""Pipecat pipeline tests with fake providers: turn flow, interruption, backchannel, tracing."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import ClassVar

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
    UserBackchannelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.workers.runner import WorkerRunner

from voice_gateway.agents.echo import EchoAgent
from voice_gateway.bridge.handler import AgentHandler, TurnContext
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.config import BridgeConfig
from voice_gateway.contract.events import TranscriptFinal, UserInterrupted
from voice_gateway.pipeline.agent_processor import AgentBridgeProcessor
from voice_gateway.pipeline.backchannel import BackchannelFilterProcessor, is_backchannel_text
from voice_gateway.pipeline.heard_text import HeardTextTap
from voice_gateway.providers.fake import FakeTTSService
from voice_gateway.session.models import SessionRecord
from voice_gateway.session.store import MemorySessionStore
from voice_gateway.tracing.report import format_report, load_jsonl, summarize_records
from voice_gateway.tracing.turn_tracer import TurnTracer


class _RecordingEchoAgent(AgentHandler):
    agent_id: ClassVar[str] = "rec_echo"

    def __init__(self, *, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.interruptions: list[UserInterrupted] = []

    async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if ctx.cancelled.is_set():
            return
        yield f"First part for {event.text}."
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if ctx.cancelled.is_set():
            return
        yield "Second part after pause."

    async def on_user_interrupted(self, event: UserInterrupted) -> None:
        self.interruptions.append(event)


class _SimplePlaybackTap(FrameProcessor):
    """Emits BotStartedSpeakingFrame / BotStoppedSpeakingFrame for headless pipeline tests."""

    def __init__(self) -> None:
        super().__init__()
        self._speaking = False

    async def process_frame(self, frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        cls = frame.__class__.__name__
        if cls == "TTSStartedFrame" and not self._speaking:
            self._speaking = True
            await self.push_frame(BotStartedSpeakingFrame(), direction)
        elif cls == "TTSStoppedFrame" and self._speaking:
            self._speaking = False
            await self.push_frame(BotStoppedSpeakingFrame(), direction)
        await self.push_frame(frame, direction)


@pytest.mark.asyncio
async def test_pipeline_user_turn_echo_and_tracer(tmp_path: Path) -> None:
    reg = AgentRegistry()
    reg.register(EchoAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="pipe-1", agent_id="echo"))
    agent_sess = await bridge.open_session(agent_id="echo", session_id="pipe-1")

    turns_file = tmp_path / "turns.jsonl"
    tracer = TurnTracer(
        session_id="pipe-1",
        agent_id="echo",
        output_path=turns_file,
        log_transcripts=True,
    )
    heard_tap = HeardTextTap()
    proc = AgentBridgeProcessor(
        session=agent_sess,
        store=store,
        heard_tap=heard_tap,
        bridge_config=BridgeConfig(),
        tracer=tracer,
        emit_captions=False,
    )
    tts = FakeTTSService(chunks_per_utterance=2, chunk_duration_ms=20)
    sink = _SimplePlaybackTap()

    pipeline = Pipeline([proc, tts, sink, heard_tap])
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "test latency"})

    down, _up = await run_test(
        pipeline,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            InterimTranscriptionFrame(text="test", user_id="u", timestamp=""),
            VADUserStoppedSpeakingFrame(),
            TranscriptionFrame(text="test latency", user_id="u", timestamp=""),
            LLMContextFrame(context=ctx),
            SleepFrame(sleep=0.15),
        ],
        observers=[tracer],
    )

    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
    assert any(isinstance(f, TTSTextFrame) and "You said: test latency" in f.text for f in down)

    # Verify JSONL turn trace contains all required stage fields and transcript
    rows = load_jsonl(turns_file)
    assert len(rows) >= 1
    row = rows[0]
    assert row["user_text"] == "test latency"
    assert "You said: test latency" in (row["assistant_text"] or "")
    for field in (
        "first_partial_ms",
        "endpointing_ms",
        "stt_final_ms",
        "agent_first_ms",
        "tts_first_audio_ms",
        "to_playback_ms",
        "gateway_overhead_ms",
        "total_e2e_ms",
    ):
        assert row[field] is not None, f"Missing timing field {field}"

    summary = summarize_records(rows)
    report_text = format_report(summary)
    assert "Total E2E" in report_text
    assert "Agent first chunk" in report_text


@pytest.mark.asyncio
async def test_interruption_reports_only_heard_text() -> None:
    agent = _RecordingEchoAgent(delay_s=0.06)
    reg = AgentRegistry()
    reg.register(agent)
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="pipe-int", agent_id="rec_echo"))
    agent_sess = await bridge.open_session(agent_id="rec_echo", session_id="pipe-int")

    heard_tap = HeardTextTap()
    proc = AgentBridgeProcessor(
        session=agent_sess,
        store=store,
        heard_tap=heard_tap,
        bridge_config=BridgeConfig(),
        emit_captions=False,
    )
    tts = FakeTTSService(chunks_per_utterance=2, chunk_duration_ms=20)
    pipeline = Pipeline([proc, tts, heard_tap])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    runner_task = asyncio.create_task(runner.run())
    await asyncio.sleep(0.02)

    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "interruption check"})
    await worker.queue_frame(LLMContextFrame(context=ctx))
    # Wait for first sentence to reach TTS & HeardTextTap, before second sentence arrives
    await asyncio.sleep(0.09)
    await worker.queue_frame(InterruptionFrame())
    await asyncio.sleep(0.08)
    await worker.queue_frame(EndFrame())
    await runner_task

    assert len(agent.interruptions) == 1
    heard = agent.interruptions[0].heard_text
    assert "First part for interruption check." in heard
    assert "Second part" not in heard


@pytest.mark.asyncio
async def test_slow_agent_filler_and_timeout() -> None:
    class _VerySlowAgent(AgentHandler):
        agent_id: ClassVar[str] = "very_slow"

        async def on_turn(self, ctx: TurnContext, event: TranscriptFinal) -> AsyncIterator[str]:
            await asyncio.sleep(2.0)
            yield "Too late."

    reg = AgentRegistry()
    reg.register(_VerySlowAgent())
    bridge = InProcessBridge(reg)
    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="pipe-slow", agent_id="very_slow"))
    agent_sess = await bridge.open_session(agent_id="very_slow", session_id="pipe-slow")

    heard_tap = HeardTextTap()
    cfg = BridgeConfig(
        slow_filler_s=0.04,
        turn_timeout_s=0.10,
        slow_filler_text="Hold on a moment.",
    )
    proc = AgentBridgeProcessor(
        session=agent_sess,
        store=store,
        heard_tap=heard_tap,
        bridge_config=cfg,
        emit_captions=False,
    )
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "hard question"})
    down, _up = await run_test(
        proc,
        frames_to_send=[LLMContextFrame(context=ctx), SleepFrame(sleep=0.18)],
    )
    texts = [f.text for f in down if isinstance(f, LLMTextFrame)]
    assert any("Hold on a moment." in t for t in texts)
    assert any("took too long" in t for t in texts)
    assert all("Too late." not in t for t in texts)


@pytest.mark.asyncio
async def test_backchannel_filter_suppresses_mm_hmm_but_allows_real_interruptions() -> None:
    lexicon = frozenset({"mm-hmm", "mhm", "uh-huh", "yeah", "okay", "ok", "right"})
    assert is_backchannel_text("mm-hmm", lexicon, min_interruption_words=2) is True
    assert is_backchannel_text("Yeah, okay!", lexicon, min_interruption_words=2) is True
    assert is_backchannel_text("Wait, stop right there", lexicon, min_interruption_words=2) is False

    bf = BackchannelFilterProcessor(
        enabled=True,
        backchannel_words=list(lexicon),
        min_interruption_words=2,
    )
    down, _up = await run_test(
        bf,
        frames_to_send=[
            # While bot is silent, "okay" MUST pass through normally
            TranscriptionFrame(text="okay", user_id="u", timestamp=""),
            SleepFrame(sleep=0.02),
            # Bot starts speaking (SleepFrame lets DataFrames run while speaking)
            BotStartedSpeakingFrame(),
            SleepFrame(sleep=0.02),
            # "mm-hmm" while speaking -> converted to UserBackchannelFrame (not TranscriptionFrame)
            TranscriptionFrame(text="mm-hmm", user_id="u", timestamp=""),
            # Real interruption (>=2 non-backchannel words) -> passes through as TranscriptionFrame
            TranscriptionFrame(text="wait hold on please", user_id="u", timestamp=""),
            SleepFrame(sleep=0.02),
            BotStoppedSpeakingFrame(),
        ],
    )

    transcriptions = [f.text for f in down if isinstance(f, TranscriptionFrame)]
    backchannels = [f.text for f in down if isinstance(f, UserBackchannelFrame)]
    assert "okay" in transcriptions
    assert "wait hold on please" in transcriptions
    assert "mm-hmm" not in transcriptions
    assert backchannels == ["mm-hmm"]


@pytest.mark.asyncio
async def test_mid_turn_disconnect_without_reconnect_apologizes_and_ends_session() -> None:
    """PLAN.md failure rule: disconnect mid-turn -> cancel + apology -> goodbye + end."""
    from voice_gateway.contract.events import ErrorEvent

    class _DroppingSession:
        session_id = "sess-drop"
        agent_id = "faq"

        def __init__(self) -> None:
            self._queue: asyncio.Queue = asyncio.Queue()
            self._connected = True

        @property
        def is_connected(self) -> bool:
            return self._connected

        async def send(self, event) -> None:
            if isinstance(event, TranscriptFinal):
                # Drop immediately after turn starts
                self._connected = False
                await self._queue.put(
                    ErrorEvent(
                        agent_id="faq",
                        session_id="sess-drop",
                        seq=1,
                        code="agent_disconnected",
                        message="socket dropped",
                        retryable=True,
                    )
                )

        async def events(self):
            while True:
                item = await self._queue.get()
                if item is None:
                    break
                yield item

        async def wait_reconnected(self, timeout_s: float) -> bool:
            await asyncio.sleep(min(timeout_s, 0.03))
            return False

        async def close(self, reason: str = "normal") -> None:
            await self._queue.put(None)

    store = MemorySessionStore()
    await store.create(SessionRecord(session_id="sess-drop", agent_id="faq"))
    ended_reasons: list[str] = []

    async def _on_end(reason: str) -> None:
        ended_reasons.append(reason)

    proc = AgentBridgeProcessor(
        session=_DroppingSession(),
        store=store,
        heard_tap=HeardTextTap(),
        bridge_config=BridgeConfig(
            reconnect_wait_s=0.03,
            disconnect_apology_text="Lost connection briefly.",
            disconnect_goodbye_text="Could not reconnect, ending now.",
        ),
        emit_captions=False,
        on_session_end=_on_end,
    )
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "hello?"})
    down, _up = await run_test(
        proc,
        frames_to_send=[LLMContextFrame(context=ctx), SleepFrame(sleep=0.12)],
        send_end_frame=True,
    )
    spoken = [f.text for f in down if isinstance(f, LLMTextFrame)]
    assert any("Lost connection briefly." in t for t in spoken)
    assert any("Could not reconnect, ending now." in t for t in spoken)
    assert ended_reasons == ["agent_disconnected"]
    rec = await store.get("sess-drop")
    assert rec is not None and rec.status == "ended"
    assert rec.end_reason == "agent_disconnected"


@pytest.mark.asyncio
async def test_turn_tracer_ignores_upstream_context_and_duplicate_tts_text() -> None:
    """Regression test: multi-turn agent_first_ms must not include idle time between turns."""
    from pipecat.frames.frames import AggregatedTextFrame
    from pipecat.observers.base_observer import FramePushed
    from pipecat.utils.text.base_text_aggregator import TextType

    clock = [0.0]
    tracer = TurnTracer(
        session_id="s-multi",
        agent_id="echo",
        output_path=None,
        log_transcripts=True,
        clock=lambda: clock[0],
    )
    fake_agent_src = type("AgentBridgeProcessor", (), {})()
    fake_tts_src = type("FakeTTSService", (), {})()
    fake_sink_src = type("PipelineSink", (), {})()
    ctx = LLMContext()

    async def push(frame, direction=FrameDirection.DOWNSTREAM, src=fake_agent_src) -> None:
        await tracer.on_push_frame(
            FramePushed(
                source=src,
                destination=fake_tts_src,
                frame=frame,
                direction=direction,
                timestamp=int(clock[0] * 1e9),
            )
        )

    # Turn 1
    ctx.add_message({"role": "user", "content": "Hello"})
    clock[0] = 1.000
    await push(VADUserStoppedSpeakingFrame())
    clock[0] = 1.400
    await push(TranscriptionFrame(text="Hello", user_id="u", timestamp=""))
    await push(LLMContextFrame(context=ctx))
    clock[0] = 1.402
    await push(AggregatedTextFrame(text="You said: Hello.", text_type=TextType.SENTENCE))
    # TTSService and PipelineSink re-emit TTSTextFrame/AggregatedTextFrame — must NOT duplicate
    await push(
        AggregatedTextFrame(text="You said: Hello.", text_type=TextType.SENTENCE),
        src=fake_tts_src,
    )
    await push(
        TTSTextFrame(text="You said: Hello.", text_type=TextType.SENTENCE),
        src=fake_sink_src,
    )
    # Late background VAD / Transcription while bot speaks must not overwrite timestamps
    clock[0] = 2.000
    await push(VADUserStoppedSpeakingFrame())
    await push(TranscriptionFrame(text="mm-hmm", user_id="u", timestamp=""))
    clock[0] = 2.402
    await push(TTSAudioRawFrame(audio=b"\x00\x00", sample_rate=24000, num_channels=1))
    await push(BotStartedSpeakingFrame())
    clock[0] = 3.000
    await push(BotStoppedSpeakingFrame())

    # Simulate LLMAssistantAggregator pushing LLMContextFrame UPSTREAM after Turn 1
    ctx.add_message({"role": "assistant", "content": "You said: Hello."})
    clock[0] = 3.010
    await push(LLMContextFrame(context=ctx), direction=FrameDirection.UPSTREAM)

    # 10 seconds of idle silence before Turn 2!
    ctx.add_message({"role": "user", "content": "Second turn"})
    clock[0] = 13.000
    await push(VADUserStoppedSpeakingFrame())
    clock[0] = 13.450
    await push(TranscriptionFrame(text="Second turn", user_id="u", timestamp=""))
    await push(LLMContextFrame(context=ctx))
    clock[0] = 13.455
    await push(AggregatedTextFrame(text="You said: Second turn.", text_type=TextType.SENTENCE))
    clock[0] = 14.455
    await push(TTSAudioRawFrame(audio=b"\x00\x00", sample_rate=24000, num_channels=1))
    await push(BotStartedSpeakingFrame())
    clock[0] = 15.000
    await push(BotStoppedSpeakingFrame())

    assert len(tracer.completed_turns) == 2
    t1, t2 = tracer.completed_turns
    assert t1.user_text == "Hello"
    assert t1.assistant_text == "You said: Hello."
    assert t1.endpointing_ms == pytest.approx(400.0, abs=1.0)
    assert t1.stt_final_ms == pytest.approx(400.0, abs=1.0)
    assert t2.user_text == "Second turn"
    assert t2.assistant_text == "You said: Second turn."
    assert t2.endpointing_ms == pytest.approx(450.0, abs=1.0)
    assert t2.agent_first_ms == pytest.approx(5.0, abs=1.0)
    assert t2.tts_first_audio_ms == pytest.approx(1000.0, abs=1.0)


@pytest.mark.asyncio
async def test_turn_tracer_flushes_interrupted_turn_before_next_turn() -> None:
    """Interrupted turns without BotStoppedSpeakingFrame must not bleed into the next turn."""
    from pipecat.frames.frames import AggregatedTextFrame
    from pipecat.observers.base_observer import FramePushed
    from pipecat.utils.text.base_text_aggregator import TextType

    clock = [1.0]
    tracer = TurnTracer(
        session_id="int-leak-1",
        agent_id="interview",
        output_path=None,
        clock=lambda: clock[0],
    )

    class _FakeAgentProc:
        pass

    _FakeAgentProc.__name__ = "AgentBridgeProcessor"
    agent_src = _FakeAgentProc()

    async def push(frame, direction=FrameDirection.DOWNSTREAM, source=None):
        await tracer.on_push_frame(
            FramePushed(
                source=source or agent_src,
                destination=object(),
                frame=frame,
                direction=direction,
                timestamp=int(clock[0] * 1_000_000_000),
            )
        )

    # Turn 1 starts, plays audio, and gets interrupted WITHOUT BotStoppedSpeakingFrame arriving
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "First answer"})
    clock[0] = 1.000
    await push(VADUserStartedSpeakingFrame())
    clock[0] = 1.500
    await push(VADUserStoppedSpeakingFrame())
    clock[0] = 1.700
    await push(TranscriptionFrame(text="First answer", user_id="u", timestamp=""))
    await push(LLMContextFrame(context=ctx))
    clock[0] = 1.710
    await push(AggregatedTextFrame(text="First reply.", text_type=TextType.SENTENCE))
    clock[0] = 1.910
    await push(TTSAudioRawFrame(audio=b"\x00\x00", sample_rate=24000, num_channels=1))
    await push(BotStartedSpeakingFrame())
    clock[0] = 2.100
    await push(InterruptionFrame())

    # Turn 2 begins right after interruption while Turn 1 still never saw BotStoppedSpeakingFrame
    clock[0] = 5.000
    await push(VADUserStartedSpeakingFrame())
    clock[0] = 5.500
    await push(VADUserStoppedSpeakingFrame())
    clock[0] = 5.750
    ctx.add_message({"role": "user", "content": "Second answer"})
    await push(TranscriptionFrame(text="Second answer", user_id="u", timestamp=""))
    await push(LLMContextFrame(context=ctx))
    clock[0] = 5.760
    await push(AggregatedTextFrame(text="Second reply.", text_type=TextType.SENTENCE))
    clock[0] = 5.960
    await push(TTSAudioRawFrame(audio=b"\x00\x00", sample_rate=24000, num_channels=1))
    await push(BotStartedSpeakingFrame())
    clock[0] = 6.500
    await push(BotStoppedSpeakingFrame())

    assert len(tracer.completed_turns) == 2
    t1, t2 = tracer.completed_turns
    assert t1.interrupted is True
    assert t1.assistant_text == "First reply."
    assert t2.interrupted is False
    assert t2.user_text == "Second answer"
    assert t2.assistant_text == "Second reply."
    assert t2.endpointing_ms == pytest.approx(250.0, abs=1.0)
    assert t2.agent_first_ms == pytest.approx(10.0, abs=1.0)
    assert t2.tts_first_audio_ms == pytest.approx(200.0, abs=1.0)
    assert t2.total_e2e_ms == pytest.approx(460.0, abs=1.0)


@pytest.mark.asyncio
async def test_interview_agent_clarification_cutoff_and_skip() -> None:
    """Built-in interview agent handles clarification, cut-off fragments, and skips cleanly."""
    from voice_gateway.agents.interview import InterviewPanelAgent

    reg = AgentRegistry()
    reg.register(InterviewPanelAgent())
    bridge = InProcessBridge(reg)
    sess = await bridge.open_session(agent_id="interview", session_id="int-clarify-1")
    seq = 2

    async def ask(text: str) -> str:
        nonlocal seq
        tid = f"t-{seq}"
        await sess.send(
            TranscriptFinal(
                agent_id="interview",
                session_id="int-clarify-1",
                seq=seq,
                turn_id=tid,
                text=text,
            )
        )
        seq += 1
        parts: list[str] = []
        async for ev in sess.events():
            if ev.type == "speak" and ev.turn_id == tid:
                if ev.text:
                    parts.append(ev.text)
                if ev.final:
                    break
        return " ".join(parts)

    r1 = await ask("Hello.")
    assert "system design interview" in r1.lower()

    # Clarification should re-state question without scoring or advancing
    r2 = await ask("What do you mean by it?")
    assert "re-state" in r2.lower()
    assert "good point" not in r2.lower()

    # Cut-off fragment should ask to finish without scoring
    r3 = await ask("So I will")
    assert "cut off" in r3.lower()

    # Skip should move on politely instead of praising
    r4 = await ask("I can't recall that.")
    assert "move on" in r4.lower()
    await sess.close()
