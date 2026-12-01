"""Provider failover wrapper and per-provider error/timeout metrics (Gate 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loguru import logger
from pipecat.pipeline.service_switcher import (
    ServiceSwitcher,
    ServiceSwitcherStrategyFailover,
)
from pipecat.processors.frame_processor import FrameProcessor


@dataclass
class ProviderStats:
    errors: int = 0
    timeouts: int = 0
    failovers: int = 0


class ProviderHealthRegistry:
    """Tracks error, timeout, and failover counts per provider service name."""

    def __init__(self) -> None:
        self._stats: dict[str, ProviderStats] = {}
        self.failover_events: list[dict[str, Any]] = []

    def record_error(self, provider: str, *, is_timeout: bool = False) -> None:
        st = self._stats.setdefault(provider, ProviderStats())
        st.errors += 1
        if is_timeout:
            st.timeouts += 1

    def record_failover(self, kind: str, from_service: str, to_service: str) -> None:
        st = self._stats.setdefault(from_service, ProviderStats())
        st.failovers += 1
        self.failover_events.append({"kind": kind, "from": from_service, "to": to_service})

    def snapshot(self) -> dict[str, Any]:
        return {
            "providers": {
                name: {
                    "errors": s.errors,
                    "timeouts": s.timeouts,
                    "failovers": s.failovers,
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
    """
    if not services:
        raise ValueError(f"build_failover_switcher({kind}) requires at least one service")
    if len(services) == 1:
        return services[0]

    switcher: ServiceSwitcher[ServiceSwitcherStrategyFailover] = ServiceSwitcher(
        services=services,
        strategy_type=ServiceSwitcherStrategyFailover,
    )
    previous_active = [services[0].name]

    @switcher.strategy.event_handler("on_service_switched")
    async def _on_switched(_strategy, new_service: FrameProcessor) -> None:
        old_name = previous_active[0]
        previous_active[0] = new_service.name
        logger.warning(f"Provider failover ({kind}): {old_name} -> {new_service.name}")
        if health is not None:
            health.record_failover(kind, old_name, new_service.name)

    return switcher
