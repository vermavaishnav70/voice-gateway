"""Built-in demo agents (Echo, Interview Panel, FAQ Bot)."""

from voice_gateway.agents.echo import EchoAgent
from voice_gateway.agents.faq import DEFAULT_FAQ_ENTRIES, UNKNOWN_ANSWER, FAQAgent, FAQEntry
from voice_gateway.agents.interview import (
    DEFAULT_QUESTIONS,
    InterviewPanelAgent,
    LangGraphRunner,
)
from voice_gateway.agents.interview_panel_adapter import MultiAgentInterviewPanelAdapter

__all__ = [
    "DEFAULT_FAQ_ENTRIES",
    "DEFAULT_QUESTIONS",
    "UNKNOWN_ANSWER",
    "EchoAgent",
    "FAQAgent",
    "FAQEntry",
    "InterviewPanelAgent",
    "LangGraphRunner",
    "MultiAgentInterviewPanelAdapter",
]
