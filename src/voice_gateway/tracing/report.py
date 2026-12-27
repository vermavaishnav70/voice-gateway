"""Percentile latency reporting (p50, p95, p99, n) from JSONL turn traces."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from loguru import logger

STAGES = [
    ("first_partial_ms", "First partial"),
    ("endpointing_ms", "Endpointing (VAD stop -> turn end)"),
    ("stt_final_ms", "Final transcript"),
    ("agent_first_ms", "Agent first chunk"),
    ("tts_first_audio_ms", "TTS first audio"),
    ("to_playback_ms", "To playback"),
    ("gateway_overhead_ms", "Gateway (excl. agent)"),
    ("total_e2e_ms", "Total E2E (server)"),
    ("interruption_to_silence_ms", "Interrupt -> silence"),
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        raise ValueError("Cannot compute percentile of empty list")
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 2)
    return round(ordered[f] * (c - k) + ordered[c] * (k - f), 2)


def summarize_records(records: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for key, _label in STAGES:
        vals = [float(r[key]) for r in records if r.get(key) is not None]
        if not vals:
            continue
        summary[key] = {
            "n": len(vals),
            "p50": percentile(vals, 50),
            "p95": percentile(vals, 95),
            "p99": percentile(vals, 99),
            "mean": round(sum(vals) / len(vals), 2),
        }
    return summary


def summarize_by_mode(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Split turn records by `voice_mode` (older records without the field are cascade)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(str(r.get("voice_mode") or "cascade"), []).append(r)
    return {mode: summarize_records(rows) for mode, rows in groups.items()}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for lineno, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning(f"Skipping malformed JSONL line {lineno} in {path}: {exc}")
                    continue
                if not isinstance(parsed, dict):
                    logger.warning(
                        f"Skipping non-object JSONL line {lineno} in {path}: "
                        f"{type(parsed).__name__}"
                    )
                    continue
                rows.append(parsed)
    except OSError as exc:
        logger.warning(f"Failed reading JSONL file {path}: {exc}")
    return rows


def format_report(summary: dict[str, dict[str, float | int]]) -> str:
    if not summary:
        return "No turn timing records found."
    header = f"{'Stage':<36} {'n':>5} {'p50 ms':>9} {'p95 ms':>9} {'p99 ms':>9} {'mean ms':>9}"
    lines = [header, "-" * len(header)]
    for key, label in STAGES:
        if key not in summary:
            continue
        s = summary[key]
        lines.append(
            f"{label:<36} {s['n']:>5} {s['p50']:>9.2f} {s['p95']:>9.2f} "
            f"{s['p99']:>9.2f} {s['mean']:>9.2f}"
        )
    return "\n".join(lines)
