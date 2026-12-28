"""FastAPI Voice Gateway server (WebRTC signaling, WebSocket agent bridge, admin & metrics)."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import math
import os
import re
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, Header, HTTPException, Request, Response, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.frames.frames import EndFrame, LLMRunFrame
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner
from pydantic import BaseModel, ConfigDict, Field, field_validator
from redis.asyncio import from_url as redis_from_url
from redis.exceptions import RedisError

from voice_gateway.agents.echo import EchoAgent
from voice_gateway.agents.faq import FAQAgent
from voice_gateway.agents.interview import InterviewPanelAgent
from voice_gateway.auth import (
    CONSOLE_COOKIE_NAME,
    DUMMY_PASSWORD_HASH,
    AuthStore,
    ConsoleSessionClaims,
    ConsoleSessionManager,
    DuplicateEmailError,
    MemoryAuthStore,
    PostgresAuthStore,
    SlidingWindowRateLimiter,
    hash_password_async,
    normalize_email,
    verify_password_async,
)
from voice_gateway.auth.supabase import (
    SupabaseAuthClient,
    SupabaseAuthError,
    SupabaseAuthUnavailableError,
    SupabaseEmailExistsError,
    SupabaseInvalidCredentialsError,
)
from voice_gateway.bridge.auth import (
    USER_KEY_AGENT_WILDCARD,
    AgentKeyManager,
    KeyAlreadyRevokedError,
    validate_agent_id,
)
from voice_gateway.bridge.base import AgentUnavailable
from voice_gateway.bridge.hybrid import HybridBridge
from voice_gateway.bridge.inprocess import InProcessBridge
from voice_gateway.bridge.registry import AgentRegistry
from voice_gateway.bridge.websocket import WebSocketBridge
from voice_gateway.config import GatewayConfig, Secrets, load_config
from voice_gateway.pipeline.builder import build_loopback_pipeline, build_voice_pipeline
from voice_gateway.pipeline.s2s import build_s2s_pipeline
from voice_gateway.providers.failover import ProviderHealthRegistry
from voice_gateway.session.access import (
    SessionAccessError,
    SessionAccessManager,
    SessionConflictError,
    SessionLimitError,
)
from voice_gateway.session.manager import SessionManager
from voice_gateway.session.redis_store import RedisSessionStore
from voice_gateway.session.store import MemorySessionStore, SessionStore
from voice_gateway.tracing.report import summarize_by_mode, summarize_records

_SDP_LINE_RE = re.compile(r"^[a-z]=.*")
_MAX_AGENT_CONFIG_BYTES = 32_768
_MAX_REQUEST_DATA_BYTES = 8_192
_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self' wss: ws:; "
    "media-src 'self' blob:; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)
_TIMINGS_WRITE_LOCK = threading.Lock()


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _normalize_origin(raw: str) -> str:
    parsed = urlsplit(raw.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        return ""
    host = parsed.hostname.lower()
    port = parsed.port
    if (scheme == "http" and port in (None, 80)) or (scheme == "https" and port in (None, 443)):
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def _extract_scope_headers(scope: dict[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for k, v in scope.get("headers") or ():
        headers[k.decode("latin1").lower()] = v.decode("latin1")
    return headers


def _is_secure_from_headers(
    headers: dict[str, str],
    scheme: str,
    cookie_secure_override: bool | None,
) -> bool:
    if cookie_secure_override is not None:
        return cookie_secure_override
    fwd = headers.get("x-forwarded-proto", "")
    if fwd:
        first_hop = fwd.split(",", 1)[0].strip().lower()
        return first_hop == "https"
    return (scheme or "").lower() == "https"


def _append_bounded_jsonl(path: Path, line: str, *, max_bytes: int) -> None:
    """Append a single JSONL line safely with size-based single-backup rotation."""
    with _TIMINGS_WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        if max_bytes > 0 and path.exists():
            try:
                if path.stat().st_size + len(line.encode("utf-8")) > max_bytes:
                    backup = path.with_suffix(path.suffix + ".1")
                    os.replace(path, backup)
            except OSError:
                pass
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


def _safe_load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL turn metrics resiliently off the event loop, skipping malformed lines."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                logger.warning(f"Skipping malformed JSONL line {line_no} in {path}")
                continue
            if isinstance(parsed, dict):
                rows.append(parsed)
    return rows


class _BodyTooLargeError(Exception):
    pass


class MaxBodySizeMiddleware:
    """ASGI middleware rejecting HTTP request bodies exceeding `max_bytes` with HTTP 413."""

    def __init__(self, app: Any, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return

        headers = _extract_scope_headers(scope)
        content_length = headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": f"Request body exceeds limit ({self.max_bytes} bytes)"},
                    )
                    await resp(scope, receive, send)
                    return
            except ValueError:
                resp = JSONResponse(
                    status_code=400, content={"detail": "Invalid Content-Length header"}
                )
                await resp(scope, receive, send)
                return

        received = 0
        response_started = False

        async def _limited_receive() -> dict[str, Any]:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                received += len(body)
                if received > self.max_bytes:
                    raise _BodyTooLargeError()
            return message

        async def _tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, _limited_receive, _tracking_send)
        except _BodyTooLargeError:
            if not response_started:
                resp = JSONResponse(
                    status_code=413,
                    content={"detail": f"Request body exceeds limit ({self.max_bytes} bytes)"},
                )
                await resp(scope, receive, send)


class SecurityHeadersMiddleware:
    """ASGI middleware attaching strict security headers and no-store cache control on /api/*."""

    def __init__(self, app: Any, *, cookie_secure_override: bool | None = None) -> None:
        self.app = app
        self.cookie_secure_override = cookie_secure_override

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        req_headers = _extract_scope_headers(scope)
        path = str(scope.get("path", ""))
        is_https = _is_secure_from_headers(
            req_headers,
            str(scope.get("scheme", "http")),
            self.cookie_secure_override,
        )

        async def _send_with_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                raw_headers = list(message.get("headers") or ())
                existing_names = {k.lower() for k, _ in raw_headers}

                def _add(name: bytes, value: bytes) -> None:
                    if name.lower() not in existing_names:
                        raw_headers.append((name, value))
                        existing_names.add(name.lower())

                _add(b"content-security-policy", _CSP_POLICY.encode("ascii"))
                _add(b"x-frame-options", b"DENY")
                _add(b"x-content-type-options", b"nosniff")
                _add(b"referrer-policy", b"strict-origin-when-cross-origin")
                if is_https:
                    _add(
                        b"strict-transport-security",
                        b"max-age=31536000; includeSubDomains",
                    )
                if path.startswith("/api/"):
                    _add(b"cache-control", b"no-store")
                message = {**message, "headers": raw_headers}
            await send(message)

        await self.app(scope, receive, _send_with_headers)


class CSRFProtectionMiddleware:
    """Verify Origin/Referer + CSRF header on cookie-authenticated state-changing requests."""

    _MUTATING_METHODS = frozenset({"POST", "DELETE", "PUT", "PATCH"})

    def __init__(
        self,
        app: Any,
        *,
        allowed_origins: list[str],
        cookie_secure_override: bool | None = None,
    ) -> None:
        self.app = app
        self.allowed_origins = {_normalize_origin(o) for o in allowed_origins if o} - {""}
        self.cookie_secure_override = cookie_secure_override

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        if method not in self._MUTATING_METHODS:
            await self.app(scope, receive, send)
            return

        headers = _extract_scope_headers(scope)
        raw_cookie = headers.get("cookie", "")
        if not raw_cookie:
            await self.app(scope, receive, send)
            return

        cookie = SimpleCookie()
        with contextlib.suppress(Exception):
            cookie.load(raw_cookie)
        if CONSOLE_COOKIE_NAME not in cookie:
            await self.app(scope, receive, send)
            return

        origin = headers.get("origin")
        referer = headers.get("referer")
        if not origin and not referer:
            await self.app(scope, receive, send)
            return

        is_https = _is_secure_from_headers(
            headers,
            str(scope.get("scheme", "http")),
            self.cookie_secure_override,
        )
        req_scheme = "https" if is_https else "http"
        req_host = (headers.get("x-forwarded-host") or headers.get("host") or "").split(",")[0]
        expected_origin = (
            _normalize_origin(f"{req_scheme}://{req_host.strip()}") if req_host else ""
        )
        x_requested_with = headers.get("x-requested-with", "").strip().lower()

        candidate_raw = origin if origin is not None else (referer or "")
        candidate_origin = _normalize_origin(candidate_raw)

        same_origin = bool(
            candidate_origin and expected_origin and candidate_origin == expected_origin
        )
        trusted_cors_with_header = bool(
            candidate_origin
            and candidate_origin in self.allowed_origins
            and x_requested_with == "fetch"
        )

        if not (same_origin or trusted_cors_with_header):
            resp = JSONResponse(
                status_code=403,
                content={"detail": "Cross-origin cookie request rejected"},
            )
            await resp(scope, receive, send)
            return

        await self.app(scope, receive, send)


class CreateSessionRequest(BaseModel):
    agent_id: str = Field(min_length=1, max_length=64)
    client_id: str = Field(default="browser", min_length=1, max_length=128)
    agent_config: dict[str, Any] = Field(default_factory=dict)
    resume_session_id: str | None = Field(default=None, max_length=128)
    voice_mode: Literal["cascade", "s2s"] | None = None

    @field_validator("agent_id")
    @classmethod
    def _check_agent_id(cls, value: str) -> str:
        return validate_agent_id(value)

    @field_validator("client_id")
    @classmethod
    def _check_client_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or _has_control_chars(value):
            raise ValueError("client_id must be non-empty and contain no control characters")
        return cleaned

    @field_validator("agent_config")
    @classmethod
    def _check_agent_config_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(value, separators=(",", ":")).encode("utf-8")
        if len(encoded) > _MAX_AGENT_CONFIG_BYTES:
            raise ValueError(
                f"agent_config exceeds maximum serialized size of {_MAX_AGENT_CONFIG_BYTES} bytes"
            )
        return value


class OfferPayload(BaseModel):
    sdp: str = Field(min_length=4, max_length=65_536)
    type: Literal["offer", "answer"]
    pc_id: str | None = Field(default=None, max_length=128)
    restart_pc: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    request_data: dict[str, Any] | None = None

    @field_validator("sdp")
    @classmethod
    def _check_sdp(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("SDP must not contain NUL bytes")
        lines = [line.strip() for line in value.splitlines() if line.strip()]
        if not lines or lines[0] != "v=0":
            raise ValueError("Invalid SDP: must begin with 'v=0'")
        for line in lines:
            if not _SDP_LINE_RE.match(line):
                raise ValueError("Invalid SDP line format")
        return value

    @field_validator("request_data")
    @classmethod
    def _check_request_data(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        encoded = json.dumps(value, separators=(",", ":")).encode("utf-8")
        if len(encoded) > _MAX_REQUEST_DATA_BYTES:
            raise ValueError(
                f"request_data exceeds maximum serialized size of {_MAX_REQUEST_DATA_BYTES} bytes"
            )
        return value


class IceCandidatePayload(BaseModel):
    candidate: str = Field(default="", max_length=2048)
    sdp_mid: str = Field(default="0", max_length=64)
    sdp_mline_index: int = Field(default=0, ge=0, le=64)


class PatchOfferPayload(BaseModel):
    pc_id: str = Field(min_length=1, max_length=128)
    candidates: list[IceCandidatePayload] = Field(default_factory=list, max_length=64)


class ClientTimingPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=128)
    agent_id: str | None = Field(default=None, max_length=64)
    metric: Literal["e2e_ms", "interruption_to_silence_ms"]
    value_ms: float = Field(ge=0.0, le=3_600_000.0, allow_inf_nan=False)
    note: str | None = Field(default=None, max_length=256)

    @field_validator("session_id")
    @classmethod
    def _check_session_id(cls, value: str) -> str:
        if not value.strip() or _has_control_chars(value):
            raise ValueError("Invalid session_id")
        return value.strip()

    @field_validator("agent_id")
    @classmethod
    def _check_opt_agent_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_agent_id(value)

    @field_validator("note")
    @classmethod
    def _check_note(cls, value: str | None) -> str | None:
        if value is not None and _has_control_chars(value):
            raise ValueError("note must not contain control characters")
        return value


class CreateUserKeyRequest(BaseModel):
    name: str = Field(default="", max_length=80)
    label: str = Field(default="", max_length=80)

    @field_validator("name", "label")
    @classmethod
    def _check_text(cls, value: str) -> str:
        if _has_control_chars(value):
            raise ValueError("name must not contain control characters")
        return value.strip()

    @property
    def resolved_name(self) -> str:
        return self.name or self.label


class IssueKeyRequest(BaseModel):
    agent_id: str = Field(min_length=1, max_length=64)
    label: str = Field(default="", max_length=80)

    @field_validator("agent_id")
    @classmethod
    def _check_agent_id(cls, value: str) -> str:
        return validate_agent_id(value)

    @field_validator("label")
    @classmethod
    def _check_label(cls, value: str) -> str:
        if _has_control_chars(value):
            raise ValueError("label must not contain control characters")
        return value.strip()


class AuthCredentialsRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)


class OAuthCallbackRequest(BaseModel):
    access_token: str = Field(min_length=10, max_length=8192)


def _sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats & exceptions so 422 responses never 500."""
    if isinstance(value, float):
        return str(value) if not math.isfinite(value) else value
    if isinstance(value, BaseException):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


@dataclass
class GatewayState:
    config: GatewayConfig
    secrets: Secrets
    store: SessionStore
    auth_store: AuthStore
    console_sessions: ConsoleSessionManager
    key_manager: AgentKeyManager
    registry: AgentRegistry
    inprocess_bridge: InProcessBridge
    ws_bridge: WebSocketBridge
    bridge: HybridBridge
    access: SessionAccessManager
    sessions: SessionManager
    health: ProviderHealthRegistry
    webrtc_handler: SmallWebRTCRequestHandler
    loopback_handler: SmallWebRTCRequestHandler
    rate_limiter: SlidingWindowRateLimiter
    redis_client: Any = None
    shutting_down: bool = False
    loopback_tasks: dict[str, asyncio.Task[Any]] = field(default_factory=dict)
    loopback_owners: dict[str, str] = field(default_factory=dict)


def _extract_token(authorization: str | None, header_token: str | None) -> str | None:
    if header_token:
        return header_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    return None


def _is_valid_admin(secrets: Secrets, admin_key: str | None) -> bool:
    expected = secrets.admin_api_key.get_secret_value()
    return bool(admin_key and hmac.compare_digest(admin_key, expected))


def _verify_admin(secrets: Secrets, admin_key: str | None) -> None:
    if not _is_valid_admin(secrets, admin_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key")


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        first = fwd.split(",", 1)[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _is_persistence_error(exc: Exception) -> bool:
    if isinstance(exc, RedisError | ConnectionError):
        return True
    mod = type(exc).__module__ or ""
    return mod.startswith("asyncpg")


def create_app(
    *,
    config: GatewayConfig | None = None,
    secrets: Secrets | None = None,
    store: SessionStore | None = None,
    auth_store: AuthStore | None = None,
    register_default_inprocess_agents: bool = True,
    web_dir: Path | None = None,
) -> FastAPI:
    """Create and wire the FastAPI Voice Gateway application.

    Use `scripts/run_gateway.py` or `uvicorn --factory voice_gateway.app:create_app`
    to run the server without eager import-time initialization.
    """
    if config is None or secrets is None:
        loaded_cfg, loaded_secrets = load_config()
        config = config or loaded_cfg
        secrets = secrets or loaded_secrets

    # Fail fast in production when admin or session signing secrets are weak/defaults.
    secrets.validate_for_production()

    redis_client = None
    if store is None:
        if secrets.redis_url:
            redis_client = redis_from_url(
                secrets.redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                health_check_interval=30,
            )
            store = RedisSessionStore(
                redis_client,
                transcript_ttl_s=config.limits.transcript_ttl_s,
            )
        else:
            store = MemorySessionStore(transcript_ttl_s=config.limits.transcript_ttl_s)

    if auth_store is None:
        db_url = secrets.effective_database_url()
        if db_url:
            auth_store = PostgresAuthStore(db_url)
        else:
            if secrets.require_persistent_store:
                raise RuntimeError(
                    "GATEWAY_REQUIRE_PERSISTENT_STORE=true requires DATABASE_URL or "
                    "GATEWAY_DATABASE_URL to be configured"
                )
            logger.warning(
                "DATABASE_URL is not set; using ephemeral MemoryAuthStore — "
                "console users and API keys will be lost on restart"
            )
            auth_store = MemoryAuthStore()

    console_sessions = ConsoleSessionManager(
        secrets.session_signing_secret.get_secret_value(),
        ttl_s=config.limits.console_session_ttl_s,
    )
    supabase_auth: SupabaseAuthClient | None = None
    if secrets.supabase_url and secrets.supabase_publishable_key:
        supabase_auth = SupabaseAuthClient(
            secrets.supabase_url,
            secrets.supabase_publishable_key,
        )
        logger.info(f"Supabase Auth enabled ({secrets.supabase_url})")
    key_manager = AgentKeyManager(initial_keys=secrets.parsed_agent_keys(), store=auth_store)
    registry = AgentRegistry()
    if register_default_inprocess_agents and config.bridge.register_default_agents:
        registry.register(EchoAgent())
        registry.register(InterviewPanelAgent())
        registry.register(FAQAgent())

    inprocess_bridge = InProcessBridge(
        registry,
        queue_maxsize=config.bridge.session_queue_maxsize,
    )
    ws_bridge = WebSocketBridge(
        key_manager=key_manager,
        store=store,
        config=config.bridge,
    )
    bridge = HybridBridge(
        ws_bridge=ws_bridge,
        inprocess_bridge=inprocess_bridge,
        mode=config.bridge.mode,
    )
    access = SessionAccessManager(
        secrets.session_signing_secret.get_secret_value(),
        ttl_s=config.limits.session_token_ttl_s,
    )
    session_manager = SessionManager(
        bridge=bridge,
        store=store,
        access=access,
        config=config,
    )
    health = ProviderHealthRegistry()
    ice_dicts = secrets.ice_servers_json()
    ice_servers = [IceServer(**entry) for entry in ice_dicts] or None
    webrtc_handler = SmallWebRTCRequestHandler(ice_servers=ice_servers)
    loopback_handler = SmallWebRTCRequestHandler(ice_servers=ice_servers)
    rate_limiter = SlidingWindowRateLimiter()
    scrypt_semaphore = asyncio.Semaphore(4)

    state = GatewayState(
        config=config,
        secrets=secrets,
        store=store,
        auth_store=auth_store,
        console_sessions=console_sessions,
        key_manager=key_manager,
        registry=registry,
        inprocess_bridge=inprocess_bridge,
        ws_bridge=ws_bridge,
        bridge=bridge,
        access=access,
        sessions=session_manager,
        health=health,
        webrtc_handler=webrtc_handler,
        loopback_handler=loopback_handler,
        rate_limiter=rate_limiter,
        redis_client=redis_client,
    )

    async def _disconnect_ws_by_key_id(key_id: str) -> None:
        fn = getattr(ws_bridge, "disconnect_by_key_id", None)
        if callable(fn):
            try:
                await fn(key_id)
            except Exception as exc:
                logger.warning(f"Error disconnecting WS for key_id={key_id}: {exc}")

    async def _disconnect_ws_agent(agent_id: str) -> None:
        fn = getattr(ws_bridge, "disconnect_agent", None)
        if callable(fn):
            try:
                await fn(agent_id)
            except Exception as exc:
                logger.warning(f"Error disconnecting WS agent '{agent_id}': {exc}")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state.shutting_down = False
        await auth_store.init()
        persisted_keys = await key_manager.load_from_store()
        if redis_client is not None:
            try:
                await asyncio.wait_for(redis_client.ping(), timeout=5.0)
            except Exception as exc:
                logger.error(f"Redis startup ping failed: {exc}")
                raise RuntimeError(f"Redis startup connectivity check failed: {exc}") from exc
        session_manager.start_background_tasks()
        logger.info(
            f"Voice Gateway starting: stt={config.stt.provider}/{config.stt.model} "
            f"tts={config.tts.provider}/{config.tts.model} "
            f"bridge_mode={config.bridge.mode} "
            f"interruption={config.turn_taking.interruption_strategy} "
            f"auth_store={type(auth_store).__name__} persisted_keys={persisted_keys}"
        )
        try:
            yield
        finally:
            state.shutting_down = True
            with contextlib.suppress(Exception):
                await session_manager.stop_background_tasks()

            ws_shutdown = getattr(ws_bridge, "shutdown", None)
            if callable(ws_shutdown):
                try:
                    await asyncio.wait_for(ws_shutdown(), timeout=5.0)
                except Exception as exc:
                    logger.warning(f"Error shutting down ws_bridge: {exc}")

            try:
                await session_manager.shutdown(timeout_s=10.0)
            except Exception as exc:
                logger.warning(f"Error shutting down session_manager: {exc}")

            active_lb = list(state.loopback_tasks.values())
            state.loopback_tasks.clear()
            state.loopback_owners.clear()
            for t in active_lb:
                if not t.done():
                    t.cancel()
            if active_lb:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        asyncio.gather(*active_lb, return_exceptions=True),
                        timeout=5.0,
                    )

            for label, close_coro in (
                ("webrtc_handler", webrtc_handler.close()),
                ("loopback_handler", loopback_handler.close()),
                ("auth_store", auth_store.close()),
            ):
                try:
                    await asyncio.wait_for(close_coro, timeout=5.0)
                except Exception as exc:
                    logger.warning(f"Error closing {label}: {exc}")

            if supabase_auth is not None:
                try:
                    await asyncio.wait_for(supabase_auth.aclose(), timeout=5.0)
                except Exception as exc:
                    logger.warning(f"Error closing supabase_auth: {exc}")

            if redis_client is not None:
                try:
                    await asyncio.wait_for(redis_client.aclose(), timeout=5.0)
                except Exception as exc:
                    logger.warning(f"Error closing redis_client: {exc}")

    app = FastAPI(
        title="Voice Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.gateway = state

    # Middleware order (registered innermost -> outermost):
    # CSRFProtection -> MaxBodySize -> CORS -> SecurityHeaders
    app.add_middleware(
        CSRFProtectionMiddleware,
        allowed_origins=config.server.cors_origins,
        cookie_secure_override=secrets.cookie_secure,
    )
    app.add_middleware(
        MaxBodySizeMiddleware,
        max_bytes=config.limits.max_request_body_bytes,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.server.cors_origins,
        allow_credentials=config.server.allow_credentials,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Api-Key",
            "X-Admin-Key",
            "X-Session-Token",
            "X-Requested-With",
        ],
    )
    app.add_middleware(
        SecurityHeadersMiddleware,
        cookie_secure_override=secrets.cookie_secure,
    )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": _sanitize_json_value(exc.errors())},
        )

    @app.exception_handler(RedisError)
    async def _handle_redis_error(_request: Request, exc: RedisError) -> JSONResponse:
        logger.error(f"Redis backend error: {exc}")
        return JSONResponse(
            status_code=503,
            content={"detail": "Session store temporarily unavailable"},
        )

    @app.exception_handler(ConnectionError)
    async def _handle_connection_error(_request: Request, exc: ConnectionError) -> JSONResponse:
        logger.error(f"Backend connectivity error: {exc}")
        return JSONResponse(
            status_code=503,
            content={"detail": "Persistence backend temporarily unavailable"},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        if _is_persistence_error(exc):
            logger.error(f"Persistence backend error: {exc}")
            return JSONResponse(
                status_code=503,
                content={"detail": "Persistence backend temporarily unavailable"},
            )
        raise exc

    # ── Auth & Rate-Limit Helpers ────────────────────────────────────

    def _check_rate_limit(key: str, *, limit: int) -> None:
        if not config.limits.rate_limit_enabled:
            return
        allowed, retry_after = rate_limiter.check(
            key,
            limit=limit,
            window_s=config.limits.rate_limit_window_s,
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Too many requests; please retry shortly",
                headers={"Retry-After": str(retry_after)},
            )

    def _is_secure_request(request: Request) -> bool:
        if secrets.cookie_secure is not None:
            return secrets.cookie_secure
        fwd = request.headers.get("x-forwarded-proto") or ""
        if fwd:
            first_hop = fwd.split(",", 1)[0].strip().lower()
            return first_hop == "https"
        return (request.url.scheme or "").lower() == "https"

    def _set_console_cookie(response: Response, request: Request, token: str) -> None:
        response.set_cookie(
            key=CONSOLE_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            secure=_is_secure_request(request),
            max_age=config.limits.console_session_ttl_s,
            path="/",
        )

    async def _current_console_user(request: Request) -> ConsoleSessionClaims | None:
        raw_cookie = request.cookies.get(CONSOLE_COOKIE_NAME)
        claims = console_sessions.verify(raw_cookie)
        if claims is None:
            return None
        if claims.jti:
            is_revoked_fn = getattr(auth_store, "is_console_token_revoked", None)
            if callable(is_revoked_fn) and await is_revoked_fn(claims.jti):
                return None
        user = await auth_store.get_user_by_id(claims.user_id)
        if user is None:
            return None
        return claims

    async def _require_console_user(request: Request) -> ConsoleSessionClaims:
        claims = await _current_console_user(request)
        if claims is None:
            raise HTTPException(status_code=401, detail="Sign in required")
        return claims

    async def _require_console_or_admin(
        request: Request,
        x_admin_key: str | None,
    ) -> str:
        """Require Console user cookie or X-Admin-Key; return principal string."""
        if _is_valid_admin(secrets, x_admin_key):
            return "admin"
        claims = await _current_console_user(request)
        if claims is not None:
            return f"user:{claims.user_id}"
        raise HTTPException(status_code=401, detail="Console sign-in or X-Admin-Key required")

    async def _is_any_authenticated(
        request: Request,
        *,
        authorization: str | None,
        x_api_key: str | None,
        x_session_token: str | None,
        x_admin_key: str | None,
        suppress_store_errors: bool = False,
    ) -> bool:
        # 1. Admin key (no DB access required)
        if _is_valid_admin(secrets, x_admin_key):
            return True
        # 2. Session token (X-Session-Token or Bearer)
        session_tok = _extract_token(authorization, x_session_token)
        if session_tok:
            with contextlib.suppress(SessionAccessError):
                access.verify(session_tok)
                return True
        # 3. API key (X-Api-Key or Bearer)
        raw_key = _extract_token(authorization, x_api_key)
        if raw_key:
            try:
                rec = await key_manager.verify_raw_key_record_async(
                    raw_key, required_scope="session"
                )
                if rec is not None:
                    return True
            except Exception:
                if not suppress_store_errors:
                    raise
        # 4. Console user cookie
        try:
            if await _current_console_user(request) is not None:
                return True
        except Exception:
            if not suppress_store_errors:
                raise
        return False

    # ── Health, Readiness & Metrics ──────────────────────────────────

    @app.get("/api/health")
    async def get_health(
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        is_authed = await _is_any_authenticated(
            request,
            authorization=authorization,
            x_api_key=x_api_key,
            x_session_token=x_session_token,
            x_admin_key=x_admin_key,
            suppress_store_errors=True,
        )
        if not is_authed:
            return {"status": "ok"}
        return {
            "status": "ok",
            "stt": {
                "provider": config.stt.provider,
                "model": config.stt.model,
                "fallbacks": [f.provider for f in config.stt.fallbacks],
            },
            "tts": {
                "provider": config.tts.provider,
                "model": config.tts.model,
                "voice": config.tts.voice,
                "fallbacks": [f.provider for f in config.tts.fallbacks],
            },
            "s2s": {
                "provider": config.s2s.provider,
                "model": config.s2s.model,
                "voice": config.s2s.voice,
            },
            "interruption_strategy": config.turn_taking.interruption_strategy,
            "bridge_mode": config.bridge.mode,
            "turn_configured": bool(secrets.turn_urls_raw.strip()),
            "voice_modes": {
                "default": config.voice.default_mode,
                "available": ["cascade", *(["s2s"] if config.voice.allow_s2s else [])],
                "s2s_model": config.s2s.model if config.voice.allow_s2s else None,
            },
            "sessions": {
                "active": session_manager.active_session_count,
                "max_concurrent": config.limits.max_concurrent_sessions,
            },
            "active_sessions": session_manager.active_session_count,
            "max_concurrent_sessions": config.limits.max_concurrent_sessions,
            "auth": {
                "store": "postgres" if isinstance(auth_store, PostgresAuthStore) else "memory",
                "provider": "supabase" if supabase_auth is not None else "local",
                "require_api_key_for_sessions": config.limits.require_api_key_for_sessions,
            },
        }

    @app.get("/api/ready")
    async def get_ready() -> Response:
        if state.shutting_down:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reason": "shutting_down"},
            )
        if isinstance(auth_store, PostgresAuthStore):
            try:
                await asyncio.wait_for(auth_store.ping(), timeout=3.0)
            except Exception as exc:
                logger.warning(f"Readiness check failed (postgres): {exc}")
                return JSONResponse(
                    status_code=503,
                    content={"status": "not_ready", "reason": "postgres_unavailable"},
                )
        if redis_client is not None:
            try:
                await asyncio.wait_for(redis_client.ping(), timeout=3.0)
            except Exception as exc:
                logger.warning(f"Readiness check failed (redis): {exc}")
                return JSONResponse(
                    status_code=503,
                    content={"status": "not_ready", "reason": "redis_unavailable"},
                )
        elif isinstance(store, RedisSessionStore):
            try:
                await asyncio.wait_for(store.ping(), timeout=3.0)
            except Exception as exc:
                logger.warning(f"Readiness check failed (redis): {exc}")
                return JSONResponse(
                    status_code=503,
                    content={"status": "not_ready", "reason": "redis_unavailable"},
                )
        return JSONResponse(status_code=200, content={"status": "ready"})

    @app.get("/api/metrics")
    async def get_metrics(
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify_admin(secrets, x_admin_key)
        turns_path = Path(config.tracing.log_dir) / config.tracing.turns_file
        records = await asyncio.to_thread(_safe_load_jsonl, turns_path)
        return {
            "active_sessions": session_manager.active_session_count,
            "provider_health": health.snapshot(),
            "latency": summarize_records(records),
            "latency_by_mode": summarize_by_mode(records),
        }

    @app.get("/api/agents")
    async def list_agents(
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        # 1. Admin key: sees global WS agents + demo agents
        if _is_valid_admin(secrets, x_admin_key):
            return {"agents": bridge.list_agents(owner_id=None, include_inprocess=True)}

        # 2. Console user cookie: sees their own private WS agents + global WS + demo agents
        claims = await _current_console_user(request)
        if claims is not None:
            return {
                "agents": bridge.list_agents(
                    owner_id=f"user:{claims.user_id}",
                    include_inprocess=True,
                    include_global_ws=True,
                )
            }

        # 3. API key: user keys see ONLY their own connected WS agents (no demo agents)
        raw_key = _extract_token(authorization, x_api_key)
        if raw_key:
            key_rec = await key_manager.verify_raw_key_record_async(
                raw_key, required_scope="session"
            )
            if key_rec is not None:
                if key_rec.owner_id is not None:
                    return {
                        "agents": bridge.list_agents(
                            owner_id=f"user:{key_rec.owner_id}",
                            include_inprocess=False,
                            include_global_ws=False,
                        )
                    }
                return {"agents": bridge.list_agents(owner_id=None, include_inprocess=True)}

        # 4. Session token
        session_tok = _extract_token(authorization, x_session_token)
        if session_tok:
            with contextlib.suppress(SessionAccessError):
                access.verify(session_tok)
                return {"agents": bridge.list_agents(owner_id=None, include_inprocess=True)}

        raise HTTPException(status_code=401, detail="Authentication required")

    @app.get("/api/ice-servers")
    async def get_ice_servers(
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if not await _is_any_authenticated(
            request,
            authorization=authorization,
            x_api_key=x_api_key,
            x_session_token=x_session_token,
            x_admin_key=x_admin_key,
        ):
            raise HTTPException(status_code=401, detail="Authentication required")
        return {"ice_servers": secrets.ice_servers_json()}

    # ── Console Authentication & User API Keys ───────────────────────

    @app.post("/api/auth/signup", status_code=201)
    async def auth_signup(
        body: AuthCredentialsRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        ip = _client_ip(request)
        _check_rate_limit(f"auth:signup:ip:{ip}", limit=config.limits.auth_rate_limit_per_ip)
        try:
            email = normalize_email(body.email)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _check_rate_limit(
            f"auth:signup:email:{email}",
            limit=config.limits.auth_rate_limit_per_email,
        )
        if supabase_auth is not None:
            try:
                sb_user = await supabase_auth.signup(email, body.password)
            except SupabaseEmailExistsError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except SupabaseAuthUnavailableError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except SupabaseAuthError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            existing = await auth_store.get_user_by_id(sb_user.user_id)
            if existing is None:
                try:
                    user = await auth_store.create_user(
                        sb_user.email,
                        "!supabase-auth",
                        user_id=sb_user.user_id,
                    )
                except DuplicateEmailError:
                    existing = await auth_store.get_user_by_email(sb_user.email)
                    if existing is None:
                        raise HTTPException(
                            status_code=409, detail="An account with this email already exists"
                        ) from None
                    user = existing
            else:
                user = existing
            if not sb_user.email_confirmed:
                return {
                    "authenticated": False,
                    "confirmation_required": True,
                    "user_id": user.user_id,
                    "email": user.email,
                }
            token, _exp = console_sessions.issue(user_id=user.user_id, email=user.email)
            _set_console_cookie(response, request, token)
            return {"authenticated": True, "user_id": user.user_id, "email": user.email}

        try:
            pw_hash = await hash_password_async(body.password, semaphore=scrypt_semaphore)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            user = await auth_store.create_user(email, pw_hash)
        except DuplicateEmailError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        token, _exp = console_sessions.issue(user_id=user.user_id, email=user.email)
        _set_console_cookie(response, request, token)
        return {"authenticated": True, "user_id": user.user_id, "email": user.email}

    @app.post("/api/auth/login")
    async def auth_login(
        body: AuthCredentialsRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        ip = _client_ip(request)
        _check_rate_limit(f"auth:login:ip:{ip}", limit=config.limits.auth_rate_limit_per_ip)
        try:
            email = normalize_email(body.email)
        except ValueError:
            await verify_password_async(
                body.password, DUMMY_PASSWORD_HASH, semaphore=scrypt_semaphore
            )
            raise HTTPException(status_code=401, detail="Invalid email or password") from None
        _check_rate_limit(
            f"auth:login:email:{email}",
            limit=config.limits.auth_rate_limit_per_email,
        )
        if supabase_auth is not None:
            try:
                sb_user = await supabase_auth.login(email, body.password)
            except SupabaseInvalidCredentialsError as exc:
                raise HTTPException(status_code=401, detail=str(exc)) from exc
            except SupabaseAuthUnavailableError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except SupabaseAuthError as exc:
                raise HTTPException(status_code=401, detail="Invalid email or password") from exc
            user = await auth_store.get_user_by_id(sb_user.user_id)
            if user is None:
                try:
                    user = await auth_store.create_user(
                        sb_user.email,
                        "!supabase-auth",
                        user_id=sb_user.user_id,
                    )
                except DuplicateEmailError:
                    existing = await auth_store.get_user_by_email(sb_user.email)
                    if existing is None:
                        raise HTTPException(
                            status_code=401, detail="Invalid email or password"
                        ) from None
                    user = existing
            token, _exp = console_sessions.issue(user_id=user.user_id, email=user.email)
            _set_console_cookie(response, request, token)
            return {"authenticated": True, "user_id": user.user_id, "email": user.email}

        user = await auth_store.get_user_by_email(email)
        if user is None:
            # Dummy scrypt check prevents timing-based email enumeration.
            await verify_password_async(
                body.password, DUMMY_PASSWORD_HASH, semaphore=scrypt_semaphore
            )
            raise HTTPException(status_code=401, detail="Invalid email or password")
        valid = await verify_password_async(
            body.password, user.password_hash, semaphore=scrypt_semaphore
        )
        if not valid:
            raise HTTPException(status_code=401, detail="Invalid email or password")
        token, _exp = console_sessions.issue(user_id=user.user_id, email=user.email)
        _set_console_cookie(response, request, token)
        return {"authenticated": True, "user_id": user.user_id, "email": user.email}

    @app.post("/api/auth/logout")
    async def auth_logout(request: Request, response: Response) -> dict[str, bool]:
        raw_cookie = request.cookies.get(CONSOLE_COOKIE_NAME)
        if raw_cookie:
            claims = console_sessions.revoke_token(raw_cookie)
            if claims is not None and claims.jti:
                revoke_fn = getattr(auth_store, "revoke_console_token", None)
                if callable(revoke_fn):
                    await revoke_fn(claims.jti, datetime.fromtimestamp(claims.exp, tz=UTC))
        response.delete_cookie(
            key=CONSOLE_COOKIE_NAME,
            path="/",
            httponly=True,
            samesite="lax",
            secure=_is_secure_request(request),
        )
        return {"ok": True}

    @app.get("/api/auth/me")
    async def auth_me(request: Request) -> dict[str, Any]:
        claims = await _current_console_user(request)
        base: dict[str, Any] = {"github_oauth_enabled": True} if supabase_auth is not None else {}
        if claims is None:
            return {"authenticated": False, **base}
        return {"authenticated": True, "user_id": claims.user_id, "email": claims.email, **base}

    @app.get("/api/auth/oauth/github")
    async def auth_oauth_github(request: Request) -> Response:
        if supabase_auth is None or not secrets.supabase_url:
            raise HTTPException(status_code=404, detail="GitHub OAuth is not configured")
        proto = (
            request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip()
            or request.url.scheme
        )
        host = (
            request.headers.get("x-forwarded-host", "").split(",", 1)[0].strip()
            or request.headers.get("host", "")
            or request.url.netloc
        )
        redirect_to = f"{proto}://{host}/"
        sb_base = secrets.supabase_url.rstrip("/")
        authorize_url = (
            f"{sb_base}/auth/v1/authorize?provider=github&redirect_to={quote(redirect_to, safe='')}"
        )
        return RedirectResponse(url=authorize_url, status_code=302)

    @app.post("/api/auth/oauth/callback")
    async def auth_oauth_callback(
        body: OAuthCallbackRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        if supabase_auth is None:
            raise HTTPException(status_code=404, detail="OAuth is not configured")
        ip = _client_ip(request)
        _check_rate_limit(f"auth:oauth:ip:{ip}", limit=config.limits.auth_rate_limit_per_ip)
        try:
            sb_user = await supabase_auth.get_user(body.access_token)
        except SupabaseInvalidCredentialsError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except SupabaseAuthUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except SupabaseAuthError as exc:
            raise HTTPException(status_code=401, detail="OAuth login failed") from exc
        user = await auth_store.get_user_by_id(sb_user.user_id)
        if user is None:
            try:
                user = await auth_store.create_user(
                    sb_user.email,
                    "!supabase-oauth",
                    user_id=sb_user.user_id,
                )
            except DuplicateEmailError:
                existing = await auth_store.get_user_by_email(sb_user.email)
                if existing is None:
                    raise HTTPException(
                        status_code=409, detail="An account with this email already exists"
                    ) from None
                user = existing
        token, _exp = console_sessions.issue(user_id=user.user_id, email=user.email)
        _set_console_cookie(response, request, token)
        return {"authenticated": True, "user_id": user.user_id, "email": user.email}

    @app.get("/api/keys")
    async def user_list_keys(request: Request) -> dict[str, Any]:
        claims = await _require_console_user(request)
        return {"keys": await key_manager.list_keys_async(owner_id=claims.user_id)}

    @app.post("/api/keys", status_code=201)
    async def user_create_key(body: CreateUserKeyRequest, request: Request) -> dict[str, Any]:
        _check_rate_limit(
            f"keys:ip:{_client_ip(request)}", limit=config.limits.keys_rate_limit_per_ip
        )
        claims = await _require_console_user(request)
        _check_rate_limit(f"keys:user:{claims.user_id}", limit=config.limits.keys_rate_limit_per_ip)
        raw_key, rec = await key_manager.issue_user_key_async(
            owner_id=claims.user_id,
            name=body.resolved_name,
        )
        return {**rec.to_public_dict(), "api_key": raw_key}

    @app.post("/api/keys/{key_id}/rotate")
    async def user_rotate_key(key_id: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(
            f"keys:ip:{_client_ip(request)}", limit=config.limits.keys_rate_limit_per_ip
        )
        claims = await _require_console_user(request)
        try:
            rotated = await key_manager.rotate_key_by_id_async(key_id, owner_id=claims.user_id)
        except KeyAlreadyRevokedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if rotated is None:
            raise HTTPException(status_code=404, detail="API key not found")
        await _disconnect_ws_by_key_id(key_id)
        raw_key, rec = rotated
        return {**rec.to_public_dict(), "api_key": raw_key}

    @app.delete("/api/keys/{key_id}")
    async def user_revoke_key(key_id: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(
            f"keys:ip:{_client_ip(request)}", limit=config.limits.keys_rate_limit_per_ip
        )
        claims = await _require_console_user(request)
        revoked = await key_manager.revoke_key_by_id_async(key_id, owner_id=claims.user_id)
        if not revoked:
            raise HTTPException(status_code=404, detail="API key not found")
        await _disconnect_ws_by_key_id(key_id)
        return {"key_id": key_id, "revoked": True}

    # ── Sessions (Gate 1-5) ──────────────────────────────────────────

    @app.post("/api/sessions", status_code=201)
    async def create_session(
        body: CreateSessionRequest,
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_rate_limit(
            f"sessions:ip:{_client_ip(request)}",
            limit=config.limits.sessions_rate_limit_per_ip,
        )

        owner_id: str | None = None
        authorized = False
        allow_inprocess = True
        include_global_ws = True

        # 1. Check X-Admin-Key FIRST so DB outages never break admin session creation.
        if _is_valid_admin(secrets, x_admin_key):
            authorized = True
            owner_id = f"admin:{body.client_id}"
        else:
            # 2. Check Console user cookie (Demo Console can call demo agents + own WS agents)
            claims = await _current_console_user(request)
            if claims is not None:
                _check_rate_limit(
                    f"sessions:user:{claims.user_id}",
                    limit=config.limits.sessions_rate_limit_per_ip,
                )
                authorized = True
                owner_id = f"user:{claims.user_id}"
            else:
                # 3. Check API key
                raw_key = _extract_token(authorization, x_api_key)
                if raw_key:
                    key_rec = await key_manager.verify_raw_key_record_async(
                        raw_key, required_scope="session"
                    )
                    if key_rec is not None:
                        if key_rec.owner_id is not None:
                            # User-owned API key: per-user rate limit & private WS agents only
                            _check_rate_limit(
                                f"sessions:user:{key_rec.owner_id}",
                                limit=config.limits.sessions_rate_limit_per_ip,
                            )
                            if (
                                key_rec.agent_id != USER_KEY_AGENT_WILDCARD
                                and key_rec.agent_id != body.agent_id
                            ):
                                raise HTTPException(
                                    status_code=403,
                                    detail=(
                                        f"API key is scoped to agent '{key_rec.agent_id}', "
                                        f"not '{body.agent_id}'"
                                    ),
                                )
                            authorized = True
                            owner_id = f"user:{key_rec.owner_id}"
                            allow_inprocess = False
                            include_global_ws = False
                        else:
                            # Legacy/admin global agent-bound key
                            if (
                                key_rec.agent_id != USER_KEY_AGENT_WILDCARD
                                and key_rec.agent_id != body.agent_id
                            ):
                                raise HTTPException(
                                    status_code=403,
                                    detail=(
                                        f"API key is scoped to agent '{key_rec.agent_id}', "
                                        f"not '{body.agent_id}'"
                                    ),
                                )
                            authorized = True
                            owner_id = f"key:{key_rec.key_id}"

        if config.limits.require_api_key_for_sessions and not authorized:
            raise HTTPException(
                status_code=401,
                detail="API key (Authorization: Bearer <key>) or Console sign-in required",
            )

        try:
            created = await session_manager.create_session(
                agent_id=body.agent_id,
                client_id=body.client_id,
                owner_id=owner_id,
                agent_config=body.agent_config,
                resume_session_id=body.resume_session_id,
                voice_mode=body.voice_mode,
                allow_inprocess=allow_inprocess,
                include_global_ws=include_global_ws,
            )
        except AgentUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except SessionLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except SessionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except SessionAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return {
            "session_id": created.session_id,
            "agent_id": created.agent_id,
            "client_id": created.client_id,
            "session_token": created.session_token,
            "expires_at": created.expires_at,
            "resumed": created.resumed,
            "voice_mode": created.voice_mode,
        }

    @app.get("/api/sessions/{session_id}")
    async def get_session(
        session_id: str,
        authorization: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        token = _extract_token(authorization, x_session_token)
        try:
            session_manager.authorize(token, session_id=session_id)
        except SessionAccessError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

        rec = await session_manager.get_session(session_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return rec.model_dump(mode="json")

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(
        session_id: str,
        authorization: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        token = _extract_token(authorization, x_session_token)
        try:
            session_manager.authorize(token, session_id=session_id)
        except SessionAccessError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

        await session_manager.end_session(session_id, reason="client_deleted")
        return {"session_id": session_id, "status": "ended"}

    # ── WebRTC Signaling (/api/offer & /api/loopback/offer) ──────────

    async def _run_voice_session(
        connection: SmallWebRTCConnection,
        session_id: str,
    ) -> None:
        end_deadline_task: list[asyncio.Task[Any]] = []
        prime_s2s_task: asyncio.Task[Any] | None = None
        bundle: Any = None
        agent_session: Any = None
        end_reason = "webrtc_closed"

        try:
            rec = await session_manager.get_session(session_id)
            voice_mode = rec.voice_mode if rec is not None else config.voice.default_mode
            transport = SmallWebRTCTransport(
                webrtc_connection=connection,
                params=TransportParams(
                    audio_in_enabled=True,
                    audio_out_enabled=True,
                    audio_in_sample_rate=16000,
                    audio_out_sample_rate=24000 if voice_mode == "s2s" else config.tts.sample_rate,
                ),
            )
            agent_session = await session_manager.open_agent_channel(session_id)
            task_ref: list[Any] = []

            async def _on_policy_or_agent_end(reason: str) -> None:
                nonlocal end_reason
                end_reason = reason or end_reason
                if not task_ref:
                    return
                logger.info(f"Closing voice session {session_id} (reason={reason})")
                await task_ref[0].queue_frame(EndFrame())
                if not end_deadline_task:

                    async def _force_close_if_stuck() -> None:
                        try:
                            await asyncio.sleep(10.0)
                            if task_ref and not task_ref[0].has_finished():
                                logger.warning(
                                    f"Force-cancelling {session_id} after EndFrame grace timeout"
                                )
                                await task_ref[0].cancel()
                        except asyncio.CancelledError:
                            return

                    end_deadline_task.append(
                        asyncio.create_task(_force_close_if_stuck(), name=f"end-grace-{session_id}")
                    )

            if voice_mode == "s2s":
                bundle = build_s2s_pipeline(
                    transport=transport,
                    agent_session=agent_session,
                    store=store,
                    config=config,
                    secrets=secrets,
                    on_session_end=_on_policy_or_agent_end,
                )
            else:
                bundle = build_voice_pipeline(
                    transport=transport,
                    agent_session=agent_session,
                    store=store,
                    config=config,
                    secrets=secrets,
                    health=health,
                    on_session_end=_on_policy_or_agent_end,
                )
            task_ref.append(bundle.task)

            s2s_primed = False

            async def _prime_s2s() -> None:
                nonlocal s2s_primed
                if voice_mode == "s2s" and not s2s_primed:
                    s2s_primed = True
                    await bundle.task.queue_frame(LLMRunFrame())

            @transport.event_handler("on_client_connected")
            async def _on_connected(_transport: Any, _client: Any) -> None:
                await _prime_s2s()

            @transport.event_handler("on_client_disconnected")
            async def _on_disconnected(_transport: Any, _client: Any) -> None:
                await bundle.task.cancel()

            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(bundle.task)
            if voice_mode == "s2s":
                prime_s2s_task = asyncio.create_task(_prime_s2s(), name=f"prime-s2s-{session_id}")
            await runner.run()
        except asyncio.CancelledError:
            end_reason = "cancelled"
            raise
        except Exception as exc:
            end_reason = "pipeline_error"
            logger.exception(f"Voice session {session_id} failed: {exc}")
        finally:
            if prime_s2s_task is not None and not prime_s2s_task.done():
                prime_s2s_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await prime_s2s_task
            for t in end_deadline_task:
                if not t.done():
                    t.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await t
            if bundle is not None:
                with contextlib.suppress(Exception):
                    bundle.tracer.flush_pending()
            with contextlib.suppress(Exception):
                await connection.disconnect()
            # Ensure agent_session is closed even if setup failed before/after open_agent_channel.
            try:
                await session_manager.end_session(session_id, reason=end_reason)
            finally:
                if agent_session is not None:
                    with contextlib.suppress(Exception):
                        await agent_session.close(end_reason)

    @app.post("/api/offer")
    async def webrtc_offer(
        body: OfferPayload,
        authorization: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> Any:
        req_data = body.request_data or {}
        session_id = body.session_id or req_data.get("session_id")
        if not session_id or not isinstance(session_id, str):
            raise HTTPException(
                status_code=400,
                detail="session_id is required; create one via POST /api/sessions first",
            )
        token = _extract_token(authorization, x_session_token) or req_data.get("session_token")
        try:
            session_manager.authorize(token, session_id=session_id)
        except SessionAccessError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

        rec = await session_manager.get_session(session_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if rec.status != "active":
            raise HTTPException(status_code=410, detail="Session has already ended")

        try:
            await session_manager.begin_offer(session_id, body.pc_id)
        except SessionAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except SessionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        try:

            async def _on_connection(connection: SmallWebRTCConnection) -> None:
                session_manager.bind_peer_connection(session_id, connection.pc_id)
                task = asyncio.create_task(
                    _run_voice_session(connection, session_id),
                    name=f"voice-session-{session_id}",
                )
                session_manager.register_task(session_id, task)

            webrtc_req = SmallWebRTCRequest(
                sdp=body.sdp,
                type=body.type,
                pc_id=body.pc_id,
                restart_pc=body.restart_pc,
                request_data={"session_id": session_id},
            )
            try:
                answer = await webrtc_handler.handle_web_request(
                    request=webrtc_req,
                    webrtc_connection_callback=_on_connection,
                )
            except HTTPException:
                raise
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid WebRTC signaling offer: {exc}",
                ) from exc

            if isinstance(answer, dict) and answer.get("pc_id"):
                session_manager.bind_peer_connection(session_id, str(answer["pc_id"]))
            return answer
        finally:
            session_manager.finish_offer(session_id)

    @app.patch("/api/offer")
    async def webrtc_patch(
        body: PatchOfferPayload,
        authorization: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, str]:
        token = _extract_token(authorization, x_session_token)
        try:
            claims = session_manager.authorize_token(token)
        except SessionAccessError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

        bound_sid = session_manager.get_session_for_pc(body.pc_id)
        if bound_sid is None:
            raise HTTPException(status_code=404, detail="Peer connection not found")
        if claims is not None and claims.session_id != bound_sid:
            raise HTTPException(
                status_code=403,
                detail="Session token does not own this peer connection",
            )

        patch_req = SmallWebRTCPatchRequest(
            pc_id=body.pc_id,
            candidates=[
                IceCandidate(
                    candidate=c.candidate,
                    sdp_mid=c.sdp_mid,
                    sdp_mline_index=c.sdp_mline_index,
                )
                for c in body.candidates
            ],
        )
        try:
            await webrtc_handler.handle_patch_request(patch_req)
        except HTTPException:
            raise
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid ICE candidate payload: {exc}",
            ) from exc
        return {"status": "success"}

    async def _run_loopback_session(connection: SmallWebRTCConnection) -> None:
        pc_id = connection.pc_id
        try:
            transport = SmallWebRTCTransport(
                webrtc_connection=connection,
                params=TransportParams(
                    audio_in_enabled=True,
                    audio_out_enabled=True,
                    audio_in_sample_rate=16000,
                    audio_out_sample_rate=16000,
                ),
            )
            task = build_loopback_pipeline(transport)

            @transport.event_handler("on_client_disconnected")
            async def _on_disconnected(_transport: Any, _client: Any) -> None:
                await task.cancel()

            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(task)
            await runner.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"Loopback session {pc_id} error: {exc}")
        finally:
            with contextlib.suppress(Exception):
                await connection.disconnect()
            state.loopback_tasks.pop(pc_id, None)
            state.loopback_owners.pop(pc_id, None)

    @app.post("/api/loopback/offer")
    async def loopback_offer(
        body: OfferPayload,
        request: Request,
        x_admin_key: str | None = Header(default=None),
    ) -> Any:
        principal = await _require_console_or_admin(request, x_admin_key)

        # Prune finished loopback tasks before checking capacity
        for pid, t in list(state.loopback_tasks.items()):
            if t.done():
                state.loopback_tasks.pop(pid, None)
                state.loopback_owners.pop(pid, None)

        if body.pc_id is not None:
            owner = state.loopback_owners.get(body.pc_id)
            if owner != principal:
                raise HTTPException(
                    status_code=403,
                    detail="Loopback peer connection does not belong to caller",
                )
        elif len(state.loopback_tasks) >= config.limits.max_loopback_sessions:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Loopback capacity reached "
                    f"({config.limits.max_loopback_sessions} concurrent sessions)"
                ),
            )

        async def _on_connection(connection: SmallWebRTCConnection) -> None:
            pid = connection.pc_id
            state.loopback_owners[pid] = principal
            task = asyncio.create_task(
                _run_loopback_session(connection),
                name=f"webrtc-loopback-{pid}",
            )
            state.loopback_tasks[pid] = task

            def _cleanup(_t: asyncio.Task[Any]) -> None:
                if state.loopback_tasks.get(pid) is _t:
                    state.loopback_tasks.pop(pid, None)
                    state.loopback_owners.pop(pid, None)

            task.add_done_callback(_cleanup)

        webrtc_req = SmallWebRTCRequest(
            sdp=body.sdp,
            type=body.type,
            pc_id=body.pc_id,
            restart_pc=body.restart_pc,
        )
        try:
            answer = await loopback_handler.handle_web_request(
                request=webrtc_req,
                webrtc_connection_callback=_on_connection,
            )
        except HTTPException:
            raise
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid loopback WebRTC offer: {exc}",
            ) from exc

        if isinstance(answer, dict) and answer.get("pc_id"):
            state.loopback_owners[str(answer["pc_id"])] = principal
        return answer

    @app.patch("/api/loopback/offer")
    async def loopback_patch(
        body: PatchOfferPayload,
        request: Request,
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, str]:
        principal = await _require_console_or_admin(request, x_admin_key)
        owner = state.loopback_owners.get(body.pc_id)
        if owner is None:
            raise HTTPException(status_code=404, detail="Peer connection not found")
        if owner != principal:
            raise HTTPException(
                status_code=403,
                detail="Loopback peer connection does not belong to caller",
            )
        patch_req = SmallWebRTCPatchRequest(
            pc_id=body.pc_id,
            candidates=[
                IceCandidate(
                    candidate=c.candidate,
                    sdp_mid=c.sdp_mid,
                    sdp_mline_index=c.sdp_mline_index,
                )
                for c in body.candidates
            ],
        )
        try:
            await loopback_handler.handle_patch_request(patch_req)
        except HTTPException:
            raise
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid ICE candidate payload: {exc}",
            ) from exc
        return {"status": "success"}

    # ── Client-side Timings ──────────────────────────────────────────

    @app.post("/api/client-timings", status_code=202)
    async def record_client_timing(
        body: ClientTimingPayload,
        request: Request,
        authorization: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, str]:
        authorized = _is_valid_admin(secrets, x_admin_key)
        if not authorized:
            token = _extract_token(authorization, x_session_token)
            if token:
                with contextlib.suppress(SessionAccessError):
                    access.verify(token, expected_session_id=body.session_id)
                    authorized = True
        if not authorized and await _current_console_user(request) is not None:
            authorized = True
        if not authorized:
            raise HTTPException(
                status_code=401,
                detail="Valid X-Session-Token, Console sign-in, or X-Admin-Key required",
            )

        out = Path(config.tracing.log_dir) / "client_timings.jsonl"
        entry = {
            **body.model_dump(),
            "timestamp": datetime.now(UTC).isoformat(),
        }
        line = json.dumps(entry, allow_nan=False) + "\n"
        await asyncio.to_thread(
            _append_bounded_jsonl,
            out,
            line,
            max_bytes=config.limits.client_timings_max_bytes,
        )
        return {"status": "recorded"}

    # ── Admin Key Management (Gate 4) ────────────────────────────────

    @app.get("/api/admin/keys")
    async def admin_list_keys(x_admin_key: str | None = Header(default=None)) -> dict[str, Any]:
        _verify_admin(secrets, x_admin_key)
        return {"keys": await key_manager.list_keys_async()}

    @app.post("/api/admin/keys", status_code=201)
    async def admin_issue_key(
        body: IssueKeyRequest,
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify_admin(secrets, x_admin_key)
        raw_key, rec = await key_manager.issue_key_async(
            body.agent_id,
            label=body.label,
            scope="agent_ws",
            replace_admin_agent_keys=True,
        )
        await _disconnect_ws_agent(rec.agent_id)
        return {**rec.to_public_dict(), "api_key": raw_key}

    @app.post("/api/admin/keys/{agent_id}/rotate")
    async def admin_rotate_key(
        agent_id: str,
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify_admin(secrets, x_admin_key)
        try:
            clean_agent = validate_agent_id(agent_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        raw_key, rec = await key_manager.rotate_agent_key_async(clean_agent)
        await _disconnect_ws_agent(clean_agent)
        return {**rec.to_public_dict(), "api_key": raw_key}

    @app.delete("/api/admin/keys/{agent_id}")
    async def admin_revoke_key(
        agent_id: str,
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify_admin(secrets, x_admin_key)
        try:
            clean_agent = validate_agent_id(agent_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        revoked = await key_manager.revoke_agent_async(clean_agent, admin_only=True)
        if not revoked:
            raise HTTPException(status_code=404, detail="Agent key not found")
        await _disconnect_ws_agent(clean_agent)
        return {"agent_id": clean_agent, "revoked": True}

    # ── Inbound Agent WebSocket (Gate 4) ─────────────────────────────

    @app.websocket("/ws/agent")
    async def ws_agent_endpoint(websocket: WebSocket) -> None:
        await ws_bridge.handle_websocket(websocket)

    # ── Lightweight React Browser Client ─────────────────────────────

    candidates = (
        [web_dir]
        if web_dir is not None
        else [
            Path(__file__).resolve().parents[2] / "web",
            Path.cwd() / "web",
        ]
    )
    resolved_web_dir = next((p for p in candidates if p.exists()), None)
    if resolved_web_dir is not None:

        @app.api_route("/", methods=["GET", "HEAD"])
        async def index_page() -> FileResponse:
            return FileResponse(resolved_web_dir / "index.html")

        @app.api_route("/loopback", methods=["GET", "HEAD"])
        async def loopback_page() -> FileResponse:
            return FileResponse(resolved_web_dir / "loopback.html")

        app.mount("/static", StaticFiles(directory=resolved_web_dir), name="static")

    return app
