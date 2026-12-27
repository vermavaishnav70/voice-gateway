"""Provider failover wrapper, error classification, and cross-session circuit breaker (Gate 5)."""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar

from loguru import logger
from pipecat.pipeline.service_switcher import (
    ServiceSwitcher,
    ServiceSwitcherStrategyFailover,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.utils.errors import ErrorCategory

T = TypeVar("T")

_INSTANCE_SUFFIX_RE = re.compile(r"#\d+$")

_AUTH_RE = re.compile(
    r"\b(?:unauthenticated|401|unauthorized|api_key_invalid|invalid api key)\b", re.I
)
_AUTHZ_RE = re.compile(r"\b(?:permission_denied|403|forbidden)\b", re.I)
_INVALID_REQ_RE = re.compile(
    r"\b(?:invalid_argument|unimplemented|failed_precondition|400|404)\b", re.I
)
_RATE_LIMIT_RE = re.compile(
    r"\b(?:resource_exhausted|429|rate[ _-]?limit|too many requests|quota exceeded|quota)\b", re.I
)
_TIMEOUT_RE = re.compile(r"\b(?:deadline_exceeded|timed out|timeout|504|gateway timeout)\b", re.I)
_SERVER_OR_CONN_RE = re.compile(
    r"\b(?:unavailable|internal|data_loss|aborted|500|502|503|"
    r"service unavailable|bad gateway|internal server error|"
    r"connection reset|connection refused|broken pipe|transport closed|stream removed)\b",
    re.I,
)


def canonical_provider_name(name: str) -> str:
    """Normalize per-instance processor names (e.g. `NvidiaTTSService#3` -> `NvidiaTTSService`)."""
    return _INSTANCE_SUFFIX_RE.sub("", name)


def _extract_status_code(exc: BaseException | None) -> int | None:
    if exc is None:
        return None
    for attr in ("status_code", "http_status", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and 100 <= status <= 599:
            return status
    return None


def _extract_grpc_status_name(exc: BaseException | None) -> str:
    if exc is None:
        return ""
    code_attr = getattr(exc, "code", None)
    if callable(code_attr):
        try:
            code_obj = code_attr()
            name = getattr(code_obj, "name", None)
            if isinstance(name, str):
                return name.upper()
        except Exception:
            return ""
    return ""


def classify_provider_error(
    exc: BaseException | None = None,
    error_msg: str = "",
) -> tuple[ErrorCategory, bool, bool]:
    """Classify a provider exception/message for immediate failover decisions.

    Returns ``(category, should_failover, is_timeout)``.
    Any auth/authz (`401`/`403`/`UNAUTHENTICATED`), rate-limit (`429`/`RESOURCE_EXHAUSTED`),
    server (`5xx`/`UNAVAILABLE`/`INTERNAL`), or timeout (`DEADLINE_EXCEEDED`/`TimeoutError`)
    sets ``should_failover=True`` so `ServiceSwitcherStrategyFailover` switches immediately.
    """
    if isinstance(exc, TimeoutError):
        return ErrorCategory.CONNECTIVITY, True, True

    grpc_name = _extract_grpc_status_name(exc)
    if grpc_name == "UNAUTHENTICATED":
        return ErrorCategory.AUTHENTICATION, True, False
    if grpc_name == "PERMISSION_DENIED":
        return ErrorCategory.AUTHORIZATION, True, False
    if grpc_name in {"INVALID_ARGUMENT", "UNIMPLEMENTED", "NOT_FOUND", "FAILED_PRECONDITION"}:
        return ErrorCategory.INVALID_REQUEST, True, False
    if grpc_name == "RESOURCE_EXHAUSTED":
        return ErrorCategory.RATE_LIMIT, True, False
    if grpc_name == "DEADLINE_EXCEEDED":
        return ErrorCategory.CONNECTIVITY, True, True
    if grpc_name in {"UNAVAILABLE", "INTERNAL", "DATA_LOSS", "ABORTED", "UNKNOWN"}:
        return ErrorCategory.SERVER, True, False

    http_code = _extract_status_code(exc)
    if http_code == 401:
        return ErrorCategory.AUTHENTICATION, True, False
    if http_code == 403:
        return ErrorCategory.AUTHORIZATION, True, False
    if http_code == 429:
        return ErrorCategory.RATE_LIMIT, True, False
    if http_code == 504:
        return ErrorCategory.CONNECTIVITY, True, True
    if http_code is not None and 500 <= http_code <= 599:
        return ErrorCategory.SERVER, True, False
    if http_code in {400, 404}:
        return ErrorCategory.INVALID_REQUEST, True, False

    combined = f"{error_msg} {exc or ''}".strip()
    if not combined:
        return ErrorCategory.UNKNOWN, False, False

    if _AUTH_RE.search(combined):
        return ErrorCategory.AUTHENTICATION, True, False
    if _AUTHZ_RE.search(combined):
        return ErrorCategory.AUTHORIZATION, True, False
    if _RATE_LIMIT_RE.search(combined):
        return ErrorCategory.RATE_LIMIT, True, False
    if _TIMEOUT_RE.search(combined):
        return ErrorCategory.CONNECTIVITY, True, True
    if _SERVER_OR_CONN_RE.search(combined):
        return ErrorCategory.SERVER, True, False
    if _INVALID_REQ_RE.search(combined):
        return ErrorCategory.INVALID_REQUEST, True, False

    return ErrorCategory.UNKNOWN, False, False


@dataclass
class ProviderStats:
    errors: int = 0
    timeouts: int = 0
    failovers: int = 0
    consecutive_failures: int = 0
    circuit_opened_at: float | None = None
    half_open_probe_in_flight: bool = False
    last_error_at: str | None = None


class ProviderHealthRegistry:
    """Tracks per-provider error/timeout/failover metrics and cross-session circuit breakers."""

    def __init__(
        self,
        *,
        cooldown_s: float = 60.0,
        failure_threshold: int = 2,
        max_failover_events: int = 500,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._cooldown_s = max(0.0, cooldown_s)
        self._failure_threshold = max(1, failure_threshold)
        self._clock = clock or time.monotonic
        self._stats: dict[str, ProviderStats] = {}
        self.failover_events: deque[dict[str, Any]] = deque(maxlen=max(1, max_failover_events))

    def _entry(self, provider: str) -> ProviderStats:
        return self._stats.setdefault(canonical_provider_name(provider), ProviderStats())

    def record_error(
        self,
        provider: str,
        *,
        is_timeout: bool = False,
        trip_circuit: bool = False,
    ) -> None:
        st = self._entry(provider)
        st.errors += 1
        if is_timeout:
            st.timeouts += 1
        st.consecutive_failures += 1
        st.last_error_at = datetime.now(UTC).isoformat()
        if (
            trip_circuit
            or st.half_open_probe_in_flight
            or st.consecutive_failures >= self._failure_threshold
        ):
            st.circuit_opened_at = self._clock()
            st.half_open_probe_in_flight = False

    def record_failover(self, kind: str, from_service: str, to_service: str) -> None:
        st = self._entry(from_service)
        st.failovers += 1
        st.consecutive_failures += 1
        st.circuit_opened_at = self._clock()
        st.half_open_probe_in_flight = False
        st.last_error_at = datetime.now(UTC).isoformat()
        self.failover_events.append(
            {
                "kind": kind,
                "from": from_service,
                "to": to_service,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )

    def record_success(self, provider: str) -> None:
        st = self._entry(provider)
        st.consecutive_failures = 0
        st.circuit_opened_at = None
        st.half_open_probe_in_flight = False

    def circuit_state(self, provider: str) -> Literal["closed", "open", "half_open"]:
        st = self._stats.get(canonical_provider_name(provider))
        if st is None or st.circuit_opened_at is None:
            return "closed"
        if self._cooldown_s > 0 and (self._clock() - st.circuit_opened_at) < self._cooldown_s:
            return "open"
        return "half_open"

    def is_cooling_down(self, provider: str) -> bool:
        key = canonical_provider_name(provider)
        state = self.circuit_state(key)
        if state == "open":
            return True
        if state == "half_open":
            st = self._stats.get(key)
            return bool(st and st.half_open_probe_in_flight)
        return False

    def order_for_session(
        self,
        items: list[T],
        *,
        key: Callable[[T], str],
    ) -> list[T]:
        """Order providers `[healthy_or_probe..., cooling_down...]` for a new session.

        When a circuit's cooldown has elapsed (`half_open`), a single session claims the
        probe slot so recovery is tested without stampeding all concurrent calls.
        """
        healthy: list[T] = []
        cooling: list[T] = []
        for item in items:
            name = canonical_provider_name(key(item))
            state = self.circuit_state(name)
            if state == "closed":
                healthy.append(item)
            elif state == "half_open":
                st = self._stats.get(name)
                if st is not None and not st.half_open_probe_in_flight:
                    st.half_open_probe_in_flight = True
                    logger.info(f"Circuit breaker half-open probe granted for provider {name}")
                    healthy.append(item)
                else:
                    cooling.append(item)
            else:
                cooling.append(item)
        return [*healthy, *cooling]

    def snapshot(self) -> dict[str, Any]:
        return {
            "providers": {
                name: {
                    "errors": s.errors,
                    "timeouts": s.timeouts,
                    "failovers": s.failovers,
                    "circuit_state": self.circuit_state(name),
                    "cooling_down": self.is_cooling_down(name),
                    "last_error_at": s.last_error_at,
                }
                for name, s in self._stats.items()
            },
            "failover_events": list(self.failover_events),
        }


def build_failover_switcher(
    services: list[FrameProcessor],
    *,
    kind: str,
    health: ProviderHealthRegistry | None = None,
) -> FrameProcessor:
    """Wrap 2+ services in Pipecat's `ServiceSwitcherStrategyFailover`.

    If only 1 service is provided, returns it directly without switcher overhead.
    When `health` is provided, services are ordered `[healthy..., cooling_down...]`
    so new sessions avoid providers whose circuit breaker is currently open.
    """
    if not services:
        raise ValueError(f"build_failover_switcher({kind}) requires at least one service")
    if len(services) == 1:
        return services[0]

    ordered = (
        health.order_for_session(services, key=lambda s: s.name)
        if health is not None
        else list(services)
    )

    switcher: ServiceSwitcher[ServiceSwitcherStrategyFailover] = ServiceSwitcher(
        services=ordered,
        strategy_type=ServiceSwitcherStrategyFailover,
    )
    previous_active = [ordered[0].name]

    @switcher.strategy.event_handler("on_service_switched")
    async def _on_switched(_strategy, new_service: FrameProcessor) -> None:
        old_name = previous_active[0]
        previous_active[0] = new_service.name
        logger.warning(f"Provider failover ({kind}): {old_name} -> {new_service.name}")
        if health is not None:
            health.record_failover(kind, old_name, new_service.name)

    return switcher
