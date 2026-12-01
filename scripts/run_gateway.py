"""Start the Voice Gateway HTTP/WebRTC/WebSocket server."""

from __future__ import annotations

import argparse

import uvicorn

from voice_gateway.app import create_app
from voice_gateway.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Voice Gateway server")
    parser.add_argument("--config", default=None, help="Path to gateway TOML config")
    parser.add_argument("--host", default=None, help="Bind host (overrides config)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (overrides config)")
    parser.add_argument(
        "--no-default-agents",
        action="store_true",
        help="Do not register in-process echo/interview/faq agents (remote SDK agents only)",
    )
    args = parser.parse_args()

    cfg, secrets = load_config(args.config)
    app = create_app(
        config=cfg,
        secrets=secrets,
        register_default_inprocess_agents=not args.no_default_agents,
    )
    uvicorn.run(
        app,
        host=args.host or cfg.server.host,
        port=args.port or cfg.server.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
