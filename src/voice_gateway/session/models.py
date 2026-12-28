"""Session state and transcript models (text only; raw audio is never stored)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    return datetime.now(UTC)


class TranscriptEntry(BaseModel):
    role: Literal["user", "assistant"]
    text: str
    turn_id: str
    interrupted: bool = False
    timestamp: datetime = Field(default_factory=_utc_now)


class SessionRecord(BaseModel):
    session_id: str
    agent_id: str
    client_id: str = "anonymous"
    owner_id: str | None = None
    allow_inprocess_fallback: bool = True
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)
    status: Literal["active", "ended"] = "active"
    end_reason: str | None = None
    transcript: list[TranscriptEntry] = Field(default_factory=list)
    agent_checkpoint: dict[str, Any] | None = None
    agent_config: dict[str, Any] = Field(default_factory=dict)
    voice_mode: Literal["cascade", "s2s"] = "cascade"
