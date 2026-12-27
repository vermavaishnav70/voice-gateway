"""Run an agent over the Voice Gateway Python SDK (ws:///wss://) or in local text mode.

Examples:
  # Connect the mock interview agent over WebSocket (prefer env var for secret keys):
  VOICE_GATEWAY_AGENT_KEY=dev-interview-key uv run python scripts/run_agent.py interview

  # Connect the real Multi-Agent-Interview-Panel backend via HTTP/SSE adapter:
  VOICE_GATEWAY_AGENT_KEY=dev-interview-key uv run python scripts/run_agent.py interview-panel \
      --panel-url http://127.0.0.1:8000

  # Connect the FAQ bot over WebSocket:
  VOICE_GATEWAY_AGENT_KEY=dev-faq-key uv run python scripts/run_agent.py faq

  # Test any agent locally by typing with no audio or gateway needed:
  uv run python scripts/run_agent.py faq --local
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import sys
from pathlib import Path
from urllib.parse import urlparse

from loguru import logger

from voice_gateway.agents import (
    EchoAgent,
    FAQAgent,
    InterviewPanelAgent,
    MultiAgentInterviewPanelAdapter,
)
from voice_gateway.sdk import AgentClient, run_local_cli
from voice_gateway.sdk.client import FATAL_REJECTION_CODES

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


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


def _warn_if_plaintext_non_loopback(gateway_url: str) -> None:
    parsed = urlparse(gateway_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "ws" and host not in _LOOPBACK_HOSTS:
        logger.warning(
            f"Sending bearer credentials over plaintext ws:// to non-loopback host "
            f"'{host or gateway_url}'. Use wss:// in production!"
        )


def _resolve_api_key(args: argparse.Namespace) -> str:
    if args.key_file is not None:
        key_path = Path(args.key_file)
        if not key_path.is_file():
            raise SystemExit(f"Key file not found: {key_path}")
        return key_path.read_text(encoding="utf-8").strip()
    return str(args.key or "").strip()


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
        help=(
            "Agent bearer API key (prefer VOICE_GATEWAY_AGENT_KEY env var or --key-file "
            "so the secret is not visible in process listings)"
        ),
    )
    parser.add_argument(
        "--key-file",
        default=None,
        help="Path to file containing the agent bearer API key",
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

    api_key = _resolve_api_key(args)
    if not api_key:
        raise SystemExit(
            "--key, --key-file, or VOICE_GATEWAY_AGENT_KEY env var is required for WebSocket mode"
        )

    _warn_if_plaintext_non_loopback(args.gateway_url)

    client = AgentClient(
        gateway_url=args.gateway_url,
        api_key=api_key,
        handler=handler,
    )

    loop = asyncio.get_running_loop()
    close_tasks: list[asyncio.Task[None]] = []
    registered_signals: list[signal.Signals] = []

    def _on_signal(sig_name: str) -> None:
        logger.info(f"Received {sig_name}; shutting down agent '{handler.agent_id}' gracefully")
        if not close_tasks:
            close_tasks.append(loop.create_task(client.close()))

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _on_signal, sig.name)
            registered_signals.append(sig)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        await client.run_forever()
    finally:
        for sig in registered_signals:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)
        if close_tasks:
            await asyncio.gather(*close_tasks, return_exceptions=True)
        await client.close()

    if client.last_rejection is not None and client.last_rejection.code in FATAL_REJECTION_CODES:
        print(
            f"Agent '{handler.agent_id}' stopped due to fatal gateway rejection "
            f"({client.last_rejection.code}): {client.last_rejection.message}",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_amain())
