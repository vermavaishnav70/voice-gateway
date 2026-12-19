"""FastAPI Voice Gateway server (WebRTC signaling, WebSocket agent bridge, admin & metrics)."""

from __future__ import annotations

import asyncio
import hmac
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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
from pydantic import BaseModel, Field
from redis.asyncio import from_url as redis_from_url

from voice_gateway.agents.echo import EchoAgent
from voice_gateway.agents.faq import FAQAgent
from voice_gateway.agents.interview import InterviewPanelAgent
from voice_gateway.auth import (
    CONSOLE_COOKIE_NAME,
    AuthStore,
    ConsoleSessionClaims,
    ConsoleSessionManager,
    DuplicateEmailError,
    MemoryAuthStore,
    PostgresAuthStore,
    hash_password,
    normalize_email,
    verify_password,
)
from voice_gateway.bridge.auth import AgentKeyManager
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
    SessionLimitError,
)
from voice_gateway.session.manager import SessionManager
from voice_gateway.session.redis_store import RedisSessionStore
from voice_gateway.session.store import MemorySessionStore, SessionStore
from voice_gateway.tracing.report import load_jsonl, summarize_by_mode, summarize_records


class CreateSessionRequest(BaseModel):
    agent_id: str = Field(min_length=1, max_length=64)
    client_id: str = Field(default="browser", min_length=1, max_length=128)
    agent_config: dict[str, Any] = Field(default_factory=dict)
    resume_session_id: str | None = None
    voice_mode: Literal["cascade", "s2s"] | None = None


class OfferPayload(BaseModel):
    sdp: str
    type: str
    pc_id: str | None = None
    restart_pc: bool | None = None
    session_id: str | None = None
    request_data: dict[str, Any] | None = None


class PatchOfferPayload(BaseModel):
    pc_id: str
    candidates: list[dict[str, Any]] = Field(default_factory=list)


class ClientTimingPayload(BaseModel):
    session_id: str
    agent_id: str | None = None
    metric: str  # "e2e_ms" | "interruption_to_silence_ms"
    value_ms: float = Field(ge=0.0)
    note: str | None = None


class IssueKeyRequest(BaseModel):
    agent_id: str = Field(min_length=1, max_length=64)
    label: str = Field(default="", max_length=80)


class AuthCredentialsRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)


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
    redis_client: Any = None


def _extract_token(authorization: str | None, header_token: str | None) -> str | None:
    if header_token:
        return header_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    return None


def _verify_admin(secrets: Secrets, admin_key: str | None) -> None:
    expected = secrets.admin_api_key.get_secret_value()
    if not admin_key or not hmac.compare_digest(admin_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key")


def create_app(
    *,
    config: GatewayConfig | None = None,
    secrets: Secrets | None = None,
    store: SessionStore | None = None,
    auth_store: AuthStore | None = None,
    register_default_inprocess_agents: bool = True,
    web_dir: Path | None = None,
) -> FastAPI:
    """Create and wire the FastAPI Voice Gateway application."""
    if config is None or secrets is None:
        loaded_cfg, loaded_secrets = load_config()
        config = config or loaded_cfg
        secrets = secrets or loaded_secrets

    redis_client = None
    if store is None:
        if secrets.redis_url:
            redis_client = redis_from_url(secrets.redis_url, decode_responses=True)
            store = RedisSessionStore(
                redis_client,
                transcript_ttl_s=config.limits.transcript_ttl_s,
            )
        else:
            store = MemorySessionStore(transcript_ttl_s=config.limits.transcript_ttl_s)

    if auth_store is None:
        db_url = secrets.effective_database_url()
        auth_store = PostgresAuthStore(db_url) if db_url else MemoryAuthStore()

    console_sessions = ConsoleSessionManager(
        secrets.session_signing_secret.get_secret_value(),
        ttl_s=config.limits.console_session_ttl_s,
    )
    key_manager = AgentKeyManager(initial_keys=secrets.parsed_agent_keys(), store=auth_store)
    registry = AgentRegistry()
    if register_default_inprocess_agents:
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
        redis_client=redis_client,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await auth_store.init()
        persisted_keys = await key_manager.load_from_store()
        logger.info(
            f"Voice Gateway starting: stt={config.stt.provider}/{config.stt.model} "
            f"tts={config.tts.provider}/{config.tts.model} "
            f"bridge_mode={config.bridge.mode} "
            f"interruption={config.turn_taking.interruption_strategy} "
            f"auth_store={type(auth_store).__name__} persisted_keys={persisted_keys}"
        )
        yield
        await session_manager.shutdown()
        await webrtc_handler.close()
        await loopback_handler.close()
        await auth_store.close()
        if redis_client is not None:
            await redis_client.aclose()

    app = FastAPI(
        title="Voice Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.gateway = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Health & Metrics ─────────────────────────────────────────────

    @app.get("/api/health")
    async def get_health() -> dict[str, Any]:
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
            "interruption_strategy": config.turn_taking.interruption_strategy,
            "bridge_mode": config.bridge.mode,
            "turn_configured": bool(secrets.turn_urls_raw.strip()),
            "voice_modes": {
                "default": config.voice.default_mode,
                "available": ["cascade", *(["s2s"] if config.voice.allow_s2s else [])],
                "s2s_model": config.s2s.model if config.voice.allow_s2s else None,
            },
            "active_sessions": session_manager.active_session_count,
            "max_concurrent_sessions": config.limits.max_concurrent_sessions,
            "auth": {
                "store": "postgres" if isinstance(auth_store, PostgresAuthStore) else "memory",
                "require_api_key_for_sessions": config.limits.require_api_key_for_sessions,
            },
        }

    @app.get("/api/metrics")
    async def get_metrics() -> dict[str, Any]:
        turns_path = Path(config.tracing.log_dir) / config.tracing.turns_file
        records = load_jsonl(turns_path)
        return {
            "active_sessions": session_manager.active_session_count,
            "provider_health": health.snapshot(),
            "latency": summarize_records(records),
            "latency_by_mode": summarize_by_mode(records),
        }

    @app.get("/api/agents")
    async def list_agents() -> dict[str, Any]:
        return {"agents": bridge.list_agents()}

    @app.get("/api/ice-servers")
    async def get_ice_servers() -> dict[str, Any]:
        return {"ice_servers": secrets.ice_servers_json()}

    # ── Console Authentication & User API Keys ───────────────────────

    def _is_secure_request(request: Request) -> bool:
        proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "").lower()
        return proto == "https"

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
        user = await auth_store.get_user_by_id(claims.user_id)
        if user is None:
            return None
        return claims

    async def _require_console_user(request: Request) -> ConsoleSessionClaims:
        claims = await _current_console_user(request)
        if claims is None:
            raise HTTPException(status_code=401, detail="Sign in required")
        return claims

    @app.post("/api/auth/signup", status_code=201)
    async def auth_signup(
        body: AuthCredentialsRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        try:
            email = normalize_email(body.email)
            pw_hash = hash_password(body.password)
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
        try:
            email = normalize_email(body.email)
        except ValueError:
            raise HTTPException(status_code=401, detail="Invalid email or password") from None
        user = await auth_store.get_user_by_email(email)
        if user is None or not verify_password(body.password, user.password_hash):
            raise HTTPException(status_code=401, detail="Invalid email or password")
        token, _exp = console_sessions.issue(user_id=user.user_id, email=user.email)
        _set_console_cookie(response, request, token)
        return {"authenticated": True, "user_id": user.user_id, "email": user.email}

    @app.post("/api/auth/logout")
    async def auth_logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(key=CONSOLE_COOKIE_NAME, path="/")
        return {"ok": True}

    @app.get("/api/auth/me")
    async def auth_me(request: Request) -> dict[str, Any]:
        claims = await _current_console_user(request)
        if claims is None:
            return {"authenticated": False}
        return {"authenticated": True, "user_id": claims.user_id, "email": claims.email}

    @app.get("/api/keys")
    async def user_list_keys(request: Request) -> dict[str, Any]:
        claims = await _require_console_user(request)
        return {"keys": await key_manager.list_keys_async(owner_id=claims.user_id)}

    @app.post("/api/keys", status_code=201)
    async def user_create_key(body: IssueKeyRequest, request: Request) -> dict[str, Any]:
        claims = await _require_console_user(request)
        raw_key, rec = await key_manager.issue_key_async(
            body.agent_id,
            owner_id=claims.user_id,
            label=body.label,
        )
        return {**rec.to_public_dict(), "api_key": raw_key}

    @app.post("/api/keys/{key_id}/rotate")
    async def user_rotate_key(key_id: str, request: Request) -> dict[str, Any]:
        claims = await _require_console_user(request)
        rotated = await key_manager.rotate_key_by_id_async(key_id, owner_id=claims.user_id)
        if rotated is None:
            raise HTTPException(status_code=404, detail="API key not found")
        raw_key, rec = rotated
        return {**rec.to_public_dict(), "api_key": raw_key}

    @app.delete("/api/keys/{key_id}")
    async def user_revoke_key(key_id: str, request: Request) -> dict[str, Any]:
        claims = await _require_console_user(request)
        revoked = await key_manager.revoke_key_by_id_async(key_id, owner_id=claims.user_id)
        if not revoked:
            raise HTTPException(status_code=404, detail="API key not found")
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
        if config.limits.require_api_key_for_sessions:
            authorized = False
            # 1. Logged-in Console user (HttpOnly session cookie) or Admin key
            if await _current_console_user(request) is not None or (
                x_admin_key
                and hmac.compare_digest(x_admin_key, secrets.admin_api_key.get_secret_value())
            ):
                authorized = True
            # 3. Scoped Agent API key (Authorization: Bearer <key> or X-Api-Key: <key>)
            else:
                raw_key = _extract_token(authorization, x_api_key)
                if raw_key:
                    bound_agent = await key_manager.verify_raw_key_async(raw_key)
                    if bound_agent is not None:
                        if bound_agent != body.agent_id:
                            raise HTTPException(
                                status_code=403,
                                detail=(
                                    f"API key is scoped to agent '{bound_agent}', "
                                    f"not '{body.agent_id}'"
                                ),
                            )
                        authorized = True
            if not authorized:
                raise HTTPException(
                    status_code=401,
                    detail="API key (Authorization: Bearer <key>) or Console sign-in required",
                )

        try:
            created = await session_manager.create_session(
                agent_id=body.agent_id,
                client_id=body.client_id,
                agent_config=body.agent_config,
                resume_session_id=body.resume_session_id,
                voice_mode=body.voice_mode,
            )
        except AgentUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except SessionLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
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
        end_deadline_task: list[asyncio.Task[Any]] = []

        async def _on_policy_or_agent_end(reason: str) -> None:
            if not task_ref:
                return
            logger.info(f"Closing voice session {session_id} (reason={reason})")
            await task_ref[0].queue_frame(EndFrame())
            # Safety net: if an interruption or slow transport prevents EndFrame from
            # draining cleanly, cancel the pipeline after a short grace window so the
            # WebRTC session never hangs open after session.ended.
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
            bundle: Any = build_s2s_pipeline(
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
                # GeminiLiveLLMService drops InputAudioRawFrame until its initial
                # LLMContextFrame is received via LLMRunFrame.
                await bundle.task.queue_frame(LLMRunFrame())

        @transport.event_handler("on_client_connected")
        async def _on_connected(_transport, _client) -> None:
            await _prime_s2s()

        @transport.event_handler("on_client_disconnected")
        async def _on_disconnected(_transport, _client) -> None:
            await bundle.task.cancel()

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(bundle.task)
        if voice_mode == "s2s":
            # Also prime right after startup in case the WebRTC peer is already connected.
            asyncio.create_task(_prime_s2s(), name=f"prime-s2s-{session_id}")
        try:
            await runner.run()
        finally:
            for t in end_deadline_task:
                if not t.done():
                    t.cancel()
            bundle.tracer.flush_pending()
            await session_manager.end_session(session_id, reason="webrtc_closed")

    @app.post("/api/offer")
    async def webrtc_offer(
        body: OfferPayload,
        background_tasks: BackgroundTasks,
        authorization: str | None = Header(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> Any:
        req_data = body.request_data or {}
        session_id = body.session_id or req_data.get("session_id")
        if not session_id:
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

        async def _on_connection(connection: SmallWebRTCConnection) -> None:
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
        return await webrtc_handler.handle_web_request(
            request=webrtc_req,
            webrtc_connection_callback=_on_connection,
        )

    @app.patch("/api/offer")
    async def webrtc_patch(body: PatchOfferPayload) -> dict[str, str]:
        patch_req = SmallWebRTCPatchRequest(
            pc_id=body.pc_id,
            candidates=[IceCandidate(**c) for c in body.candidates],
        )
        await webrtc_handler.handle_patch_request(patch_req)
        return {"status": "success"}

    async def _run_loopback_session(connection: SmallWebRTCConnection) -> None:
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
        async def _on_disconnected(_transport, _client) -> None:
            await task.cancel()

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(task)
        await runner.run()

    @app.post("/api/loopback/offer")
    async def loopback_offer(body: OfferPayload) -> Any:
        async def _on_connection(connection: SmallWebRTCConnection) -> None:
            asyncio.create_task(_run_loopback_session(connection), name="webrtc-loopback")

        webrtc_req = SmallWebRTCRequest(
            sdp=body.sdp,
            type=body.type,
            pc_id=body.pc_id,
            restart_pc=body.restart_pc,
        )
        return await loopback_handler.handle_web_request(
            request=webrtc_req,
            webrtc_connection_callback=_on_connection,
        )

    @app.patch("/api/loopback/offer")
    async def loopback_patch(body: PatchOfferPayload) -> dict[str, str]:
        patch_req = SmallWebRTCPatchRequest(
            pc_id=body.pc_id,
            candidates=[IceCandidate(**c) for c in body.candidates],
        )
        await loopback_handler.handle_patch_request(patch_req)
        return {"status": "success"}

    # ── Client-side Timings ──────────────────────────────────────────

    @app.post("/api/client-timings", status_code=202)
    async def record_client_timing(body: ClientTimingPayload) -> dict[str, str]:
        out = Path(config.tracing.log_dir) / "client_timings.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            **body.model_dump(),
            "timestamp": datetime.now(UTC).isoformat(),
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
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
            replace_admin_agent_keys=True,
        )
        return {
            "agent_id": rec.agent_id,
            "key_id": rec.key_id,
            "api_key": raw_key,
            "created_at": rec.created_at.isoformat(),
        }

    @app.post("/api/admin/keys/{agent_id}/rotate")
    async def admin_rotate_key(
        agent_id: str,
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify_admin(secrets, x_admin_key)
        raw_key, rec = await key_manager.rotate_agent_key_async(agent_id)
        return {
            "agent_id": rec.agent_id,
            "key_id": rec.key_id,
            "api_key": raw_key,
            "created_at": rec.created_at.isoformat(),
        }

    @app.delete("/api/admin/keys/{agent_id}")
    async def admin_revoke_key(
        agent_id: str,
        x_admin_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify_admin(secrets, x_admin_key)
        revoked = await key_manager.revoke_agent_async(agent_id)
        if not revoked:
            raise HTTPException(status_code=404, detail="Agent key not found")
        return {"agent_id": agent_id, "revoked": True}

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

        @app.get("/")
        async def index_page() -> FileResponse:
            return FileResponse(resolved_web_dir / "index.html")

        @app.get("/loopback")
        async def loopback_page() -> FileResponse:
            return FileResponse(resolved_web_dir / "loopback.html")

        app.mount("/static", StaticFiles(directory=resolved_web_dir), name="static")

    return app
