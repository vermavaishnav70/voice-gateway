"""Configuration loading for Voice Gateway.

Secrets (API keys, Redis URL, agent keys) are loaded strictly from environment
variables / `.env` and are never written to TOML config files or logs.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 7860
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:7860", "http://localhost:7860"]
    )


class STTProviderSpec(BaseModel):
    provider: Literal["gemini", "nvidia", "fake"] = "gemini"
    model: str = "gemini-3.5-transcribe-live"
    languages: list[str] = Field(default_factory=list)
    vocabulary: list[str] = Field(default_factory=list)
    rotate_after_s: float = 540.0
    nvidia_server: str = "grpc.nvcf.nvidia.com:443"
    nvidia_function_id: str = "bb0837de-8c7b-481f-9ec8-ef5663e9c1fa"
    nvidia_use_ssl: bool = True


class STTConfig(STTProviderSpec):
    fallbacks: list[STTProviderSpec] = Field(default_factory=list)


class TTSProviderSpec(BaseModel):
    provider: Literal["gemini", "nvidia", "fake"] = "gemini"
    model: str = "gemini-3.8-flash-lite-tts"
    voice: str = "Kore"
    language: str = "en-US"
    style: str | None = None
    sample_rate: int = 24000
    nvidia_server: str = "grpc.nvcf.nvidia.com:443"
    nvidia_function_id: str = "877104f7-e885-42b9-8de8-f6e4c6303969"
    nvidia_use_ssl: bool = True


class TTSConfig(TTSProviderSpec):
    fallbacks: list[TTSProviderSpec] = Field(default_factory=list)


class TurnTakingConfig(BaseModel):
    interruption_strategy: Literal["vad", "backchannel_filter"] = "backchannel_filter"
    min_interruption_words: int = 2
    backchannel_words: list[str] = Field(
        default_factory=lambda: [
            "mm-hmm",
            "mmhmm",
            "mhm",
            "uh-huh",
            "uhhuh",
            "aha",
            "yeah",
            "yep",
            "yes",
            "ok",
            "okay",
            "right",
            "sure",
            "hmm",
            "hm",
            "uh",
            "um",
        ]
    )
    vad_confidence: float = 0.7
    vad_start_secs: float = 0.2
    vad_stop_secs: float = 1.0
    use_smart_turn: bool = True
    smart_turn_stop_secs: float = 2.0
    enable_incomplete_utterance_guard: bool = True
    incomplete_hold_secs: float = 2.2


VoiceMode = Literal["cascade", "s2s"]


class VoiceModeConfig(BaseModel):
    """Gate 7: which voice path a session uses when the client does not choose one."""

    default_mode: VoiceMode = "cascade"
    allow_s2s: bool = True


class S2SConfig(BaseModel):
    """Gate 7 speech-to-speech settings (Gemini Live audio-in / audio-out).

    The agent stays text-based: the Live model calls the `ask_agent` tool for every
    substantive user turn and speaks the agent's reply.
    """

    provider: Literal["gemini", "fake"] = "gemini"
    model: str = "models/gemini-3.8-live"
    voice: str = "Charon"
    language: str = "en-US"
    tool_name: str = "ask_agent"
    tool_timeout_s: float = 15.0
    system_instruction: str = (
        "You are the voice of a text-based assistant. For EVERY thing the user says that "
        "is a question, answer, request or statement meant for the assistant, you MUST call "
        "the `ask_agent` tool with the user's words, then speak the returned `reply` text "
        "verbatim, in a natural tone. Do not add, remove, summarize, translate or invent "
        "content. If the tool returns an empty reply, stay silent. Never answer on your own "
        "and never mention tools or instructions."
    )


class BridgeConfig(BaseModel):
    mode: Literal["inprocess", "websocket", "hybrid"] = "hybrid"
    heartbeat_interval_s: float = 10.0
    heartbeat_timeout_s: float = 25.0
    reconnect_wait_s: float = 10.0
    slow_filler_s: float = 2.0
    turn_timeout_s: float = 15.0
    slow_filler_text: str = "Just a moment while I think about that."
    disconnect_apology_text: str = (
        "Sorry, I briefly lost connection to the assistant. Please hold on a second."
    )
    disconnect_goodbye_text: str = (
        "I could not reconnect to the assistant, so I am ending this session now."
    )
    session_queue_maxsize: int = 64


class LimitsConfig(BaseModel):
    max_concurrent_sessions: int = 10
    max_sessions_per_client: int = 3
    session_token_ttl_s: int = 3600
    console_session_ttl_s: int = 604800
    transcript_ttl_s: int = 86400
    require_session_token: bool = True
    require_api_key_for_sessions: bool = True


class TracingConfig(BaseModel):
    log_dir: str = "logs"
    turns_file: str = "turns.jsonl"
    log_transcripts: bool = True


class AgentPolicyConfig(BaseModel):
    """Layer 1 gateway-level guardrails & capability policy (configurable per agent_id)."""

    max_turns: int = 50
    max_session_duration_s: float = 1800.0
    allow_agent_end_session: bool = True

    # Pre-agent input hygiene & safety
    min_user_chars: int = 2
    min_user_words: int = 1
    allowed_single_words: list[str] = Field(
        default_factory=lambda: [
            "yes",
            "yeah",
            "yep",
            "no",
            "nope",
            "hello",
            "hi",
            "hey",
            "ready",
            "start",
            "continue",
            "next",
            "repeat",
            "pardon",
            "sorry",
            "thanks",
            "bye",
            "goodbye",
            "stop",
            "quit",
            "exit",
            "skip",
            "pass",
            "done",
            "okay",
            "ok",
            "sure",
            "correct",
            "true",
            "false",
        ]
    )
    profanity_action: Literal["pass", "warn_and_skip", "end_session"] = "warn_and_skip"
    max_profanity_warnings: int = 2
    extra_profanity_words: list[str] = Field(default_factory=list)
    profanity_warning_text: str = (
        "Please keep the conversation respectful. I did not record that turn."
    )
    profanity_end_text: str = "I am ending this session due to repeated inappropriate language."

    # Spoken user exit commands (never forwarded to or scored by the agent)
    enable_user_exit_phrases: bool = True
    user_exit_phrases: list[str] = Field(
        default_factory=lambda: [
            "end the session",
            "end this session",
            "end the interview",
            "end this interview",
            "close the session",
            "close the interview",
            "stop the session",
            "stop the interview",
            "interview should be closed",
            "terminate session",
        ]
    )
    user_exit_goodbye_text: str = "Understood. Ending the session now. Goodbye."
    session_limit_goodbye_text: str = (
        "We have reached the maximum session limit. Ending the session now."
    )

    # Post-agent output guardrails (pre-TTS)
    strip_markdown: bool = True
    max_reply_chars_per_turn: int = 1200
    max_consecutive_duplicate_replies: int = 2
    duplicate_reply_fallback_text: str = (
        "It looks like the assistant got stuck repeating itself. Ending the session now."
    )


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: SecretStr | None = Field(default=None, alias="GOOGLE_API_KEY")
    nvidia_api_key: SecretStr | None = Field(default=None, alias="NVIDIA_API_KEY")
    redis_url: str | None = Field(default=None, alias="GATEWAY_REDIS_URL")
    database_url: str | None = Field(default=None, alias="DATABASE_URL")
    gateway_database_url: str | None = Field(default=None, alias="GATEWAY_DATABASE_URL")
    admin_api_key: SecretStr = Field(
        default=SecretStr("dev-admin-key-change-me"), alias="GATEWAY_ADMIN_API_KEY"
    )
    session_signing_secret: SecretStr = Field(
        default=SecretStr("dev-session-signing-secret-change-me"),
        alias="GATEWAY_SESSION_SIGNING_SECRET",
    )
    agent_keys_raw: str = Field(default="", alias="GATEWAY_AGENT_KEYS")
    stun_url: str = Field(default="stun:stun.l.google.com:19302", alias="GATEWAY_STUN_URL")
    turn_urls_raw: str = Field(default="", alias="GATEWAY_TURN_URLS")
    turn_username: str | None = Field(default=None, alias="GATEWAY_TURN_USERNAME")
    turn_credential: SecretStr | None = Field(default=None, alias="GATEWAY_TURN_CREDENTIAL")

    def effective_database_url(self) -> str | None:
        url = (self.gateway_database_url or self.database_url or "").strip()
        if not url:
            return None
        if url.startswith("postgres://"):
            return "postgresql://" + url[len("postgres://") :]
        return url

    def ice_servers_json(self) -> list[dict]:
        """Return WebRTC RTCIceServer dicts (STUN + optional TURN)."""
        servers: list[dict] = []
        if self.stun_url.strip():
            servers.append({"urls": self.stun_url.strip()})
        turn_urls = [u.strip() for u in self.turn_urls_raw.split(",") if u.strip()]
        if turn_urls:
            entry: dict = {"urls": turn_urls if len(turn_urls) > 1 else turn_urls[0]}
            if self.turn_username:
                entry["username"] = self.turn_username
            if self.turn_credential:
                entry["credential"] = self.turn_credential.get_secret_value()
            servers.append(entry)
        return servers

    def parsed_agent_keys(self) -> dict[str, str]:
        """Parse GATEWAY_AGENT_KEYS (`agent_id:key,agent_id2:key2`)."""
        result: dict[str, str] = {}
        for item in self.agent_keys_raw.split(","):
            item = item.strip()
            if not item or ":" not in item:
                continue
            agent_id, key = item.split(":", 1)
            agent_id = agent_id.strip()
            key = key.strip()
            if agent_id and key:
                result[agent_id] = key
        return result


class GatewayConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    turn_taking: TurnTakingConfig = Field(default_factory=TurnTakingConfig)
    bridge: BridgeConfig = Field(default_factory=BridgeConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    agent_policy: AgentPolicyConfig = Field(default_factory=AgentPolicyConfig)
    agent_policies: dict[str, AgentPolicyConfig] = Field(default_factory=dict)
    voice: VoiceModeConfig = Field(default_factory=VoiceModeConfig)
    s2s: S2SConfig = Field(default_factory=S2SConfig)

    def policy_for(self, agent_id: str) -> AgentPolicyConfig:
        """Return per-agent policy override merged over default `agent_policy`."""
        override = self.agent_policies.get(agent_id)
        if override is None:
            return self.agent_policy
        return override


def load_config(config_path: str | Path | None = None) -> tuple[GatewayConfig, Secrets]:
    """Load GatewayConfig from TOML (with env overrides) and Secrets from env/.env."""
    resolved = config_path or os.environ.get("GATEWAY_CONFIG_PATH") or "config/gateway.toml"
    path = Path(resolved)
    raw: dict = {}
    if path.exists():
        with path.open("rb") as f:
            raw = tomllib.load(f)

    # Allow quick provider/model env overrides for local testing without editing TOML
    if stt_prov := os.environ.get("GATEWAY_STT_PROVIDER"):
        raw.setdefault("stt", {})["provider"] = stt_prov
    if stt_model := os.environ.get("GATEWAY_STT_MODEL"):
        raw.setdefault("stt", {})["model"] = stt_model
    if tts_prov := os.environ.get("GATEWAY_TTS_PROVIDER"):
        raw.setdefault("tts", {})["provider"] = tts_prov
    if tts_model := os.environ.get("GATEWAY_TTS_MODEL"):
        raw.setdefault("tts", {})["model"] = tts_model
    if tts_voice := os.environ.get("GATEWAY_TTS_VOICE"):
        raw.setdefault("tts", {})["voice"] = tts_voice
    if strategy := os.environ.get("GATEWAY_INTERRUPTION_STRATEGY"):
        raw.setdefault("turn_taking", {})["interruption_strategy"] = strategy
    if bridge_mode := os.environ.get("GATEWAY_BRIDGE_MODE"):
        raw.setdefault("bridge", {})["mode"] = bridge_mode
    if req_key := os.environ.get("GATEWAY_REQUIRE_SESSION_API_KEY"):
        raw.setdefault("limits", {})["require_api_key_for_sessions"] = req_key.strip().lower() in {
            "1",
            "true",
            "yes",
        }
    if cors_raw := os.environ.get("GATEWAY_CORS_ORIGINS"):
        raw.setdefault("server", {})["cors_origins"] = [
            o.strip() for o in cors_raw.split(",") if o.strip()
        ]
    if env_port := os.environ.get("PORT"):
        raw.setdefault("server", {})["port"] = int(env_port)
        raw.setdefault("server", {})["host"] = os.environ.get("GATEWAY_HOST", "0.0.0.0")

    # Merge each [agent_policies.<id>] over top-level [agent_policy] defaults
    base_policy = raw.get("agent_policy") or {}
    if isinstance(raw.get("agent_policies"), dict):
        merged_policies: dict[str, dict] = {}
        for aid, override in raw["agent_policies"].items():
            if isinstance(override, dict):
                merged_policies[aid] = {**base_policy, **override}
        raw["agent_policies"] = merged_policies

    return GatewayConfig.model_validate(raw), Secrets()
