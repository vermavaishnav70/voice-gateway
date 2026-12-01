"""Run an agent over the Voice Gateway Python SDK (ws:///wss://) or in local text mode.

Examples:
  # Connect the mock interview agent over WebSocket:
  uv run python scripts/run_agent.py interview --key dev-interview-key

  # Connect the real Multi-Agent-Interview-Panel backend via HTTP/SSE adapter:
  uv run python scripts/run_agent.py interview-panel --key dev-interview-key \
      --panel-url http://127.0.0.1:8000

  # Connect the FAQ bot over WebSocket:
  uv run python scripts/run_agent.py faq --key dev-faq-key

  # Test any agent locally by typing with no audio or gateway needed:
  uv run python scripts/run_agent.py faq --local
"""

from __future__ import annotations

import argparse
import asyncio
import os

from voice_gateway.agents import (
    EchoAgent,
    FAQAgent,
    InterviewPanelAgent,
    MultiAgentInterviewPanelAdapter,
)
from voice_gateway.sdk import AgentClient, run_local_cli


def _build_handler(kind: str, panel_url: str):
    if kind == "echo":
        return EchoAgent()
    if kind == "interview":
        return InterviewPanelAgent()
    if kind == "interview-panel":
        return MultiAgentInterviewPanelAdapter(panel_base_url=panel_url)
    if kind == "faq":
        return FAQAgent()
    raise ValueError(f"Unknown agent kind: {kind}")


async def _amain() -> None:
    parser = argparse.ArgumentParser(description="Run a Voice Gateway agent via SDK")
    parser.add_argument(
        "agent",
        choices=["echo", "interview", "interview-panel", "faq"],
        help="Agent implementation to run",
    )
    parser.add_argument(
        "--gateway-url",
        default=os.environ.get("VOICE_GATEWAY_WS_URL", "ws://127.0.0.1:7860/ws/agent"),
        help="Gateway WebSocket URL (ws:// or wss://)",
    )
    parser.add_argument(
        "--key",
        default=os.environ.get("VOICE_GATEWAY_AGENT_KEY", ""),
        help="Agent bearer API key (or set VOICE_GATEWAY_AGENT_KEY)",
    )
    parser.add_argument(
        "--panel-url",
        default=os.environ.get("INTERVIEW_PANEL_URL", "http://127.0.0.1:8000"),
        help="Base URL of Multi-Agent-Interview-Panel backend (for interview-panel)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run in local text-only test mode (no audio, no gateway required)",
    )
    args = parser.parse_args()

    handler = _build_handler(args.agent, args.panel_url)
    if args.local:
        await run_local_cli(handler)
        return

    if not args.key:
        raise SystemExit(
            "--key (or VOICE_GATEWAY_AGENT_KEY env var) is required for WebSocket mode"
        )

    client = AgentClient(
        gateway_url=args.gateway_url,
        api_key=args.key,
        handler=handler,
    )
    try:
        await client.run_forever()
    except KeyboardInterrupt:
        await client.close()


if __name__ == "__main__":
    asyncio.run(_amain())
