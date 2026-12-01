"""Gate 1-2 event contract and control message tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from voice_gateway.contract.control import (
    AgentHello,
    AgentReady,
    AgentRejected,
    HeartbeatPing,
    HeartbeatPong,
    parse_control_message,
)
from voice_gateway.contract.events import (
    ErrorEvent,
    PlaybackFinished,
    SequenceGenerator,
    SessionEnded,
    SessionStarted,
    Speak,
    StopSpeaking,
    TranscriptFinal,
    TranscriptPartial,
    UserInterrupted,
    parse_agent_event,
    parse_gateway_event,
)


def test_unknown_fields_ignored_forward_compatibility() -> None:
    raw = {
        "v": 1,
        "type": "transcript.final",
        "agent_id": "faq",
        "session_id": "sess-1",
        "seq": 3,
        "turn_id": "turn-1",
        "text": "Hello gateway",
        "future_field_from_v1_2": {"nested": True},
        "confidence": 0.99,
    }
    ev = parse_gateway_event(raw)
    assert isinstance(ev, TranscriptFinal)
    assert ev.text == "Hello gateway"
    assert ev.turn_id == "turn-1"
    assert not hasattr(ev, "future_field_from_v1_2")


def test_agent_events_round_trip_and_unknown_fields() -> None:
    speak = Speak(
        agent_id="interview",
        session_id="sess-2",
        seq=1,
        turn_id="turn-9",
        text="Welcome.",
        final=True,
        checkpoint={"question_index": 1},
    )
    payload = speak.model_dump(mode="json")
    payload["extra_experimental"] = 42
    parsed = parse_agent_event(payload)
    assert isinstance(parsed, Speak)
    assert parsed.final is True
    assert parsed.checkpoint == {"question_index": 1}


def test_sequence_generator_strictly_monotonic() -> None:
    gen = SequenceGenerator()
    values = [gen.next() for _ in range(5)]
    assert values == [1, 2, 3, 4, 5]
    assert gen.current == 5


def test_unsupported_version_rejected_by_event_schema() -> None:
    with pytest.raises(ValidationError):
        parse_gateway_event(
            {
                "v": 2,
                "type": "session.started",
                "agent_id": "echo",
                "session_id": "s1",
                "seq": 1,
            }
        )


def test_event_names_contain_no_domain_specific_terms() -> None:
    event_classes = [
        SessionStarted,
        TranscriptPartial,
        TranscriptFinal,
        UserInterrupted,
        PlaybackFinished,
        Speak,
        StopSpeaking,
        ErrorEvent,
        SessionEnded,
    ]
    names = [cls.model_fields["type"].default for cls in event_classes]
    for name in names:
        assert "interview" not in name
        assert "score" not in name
        assert "candidate" not in name


def test_control_messages_parse() -> None:
    for msg in (
        AgentHello(agent_id="faq", instance_id="i-1", v=1),
        AgentReady(agent_id="faq", instance_id="i-1", v=1),
        AgentRejected(code="unsupported_version", message="bad v"),
        HeartbeatPing(nonce="abc"),
        HeartbeatPong(nonce="abc"),
    ):
        parsed = parse_control_message(msg.model_dump_json())
        assert type(parsed) is type(msg)
