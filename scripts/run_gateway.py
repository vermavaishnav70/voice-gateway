"""Start the Voice Gateway HTTP/WebRTC/WebSocket server."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from voice_gateway.app import create_app
from voice_gateway.bridge.websocket import DEFAULT_MAX_WS_FRAME_BYTES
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

    if args.config is not None:
        config_path = Path(args.config)
        if not config_path.is_file():
            raise SystemExit(f"Config file not found: {config_path}")

    cfg, secrets = load_config(args.config)
    app = create_app(
        config=cfg,
        secrets=secrets,
        register_default_inprocess_agents=not args.no_default_agents,
    )
    host = args.host if args.host is not None else cfg.server.host
    port = args.port if args.port is not None else cfg.server.port
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        ws_max_size=DEFAULT_MAX_WS_FRAME_BYTES,
        timeout_graceful_shutdown=20,
        proxy_headers=True,
        forwarded_allow_ips="*",
        server_header=False,
    )


if __name__ == "__main__":
    main()
