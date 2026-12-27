"""Print p50/p95/p99 per-stage latency table from logs/turns.jsonl & client_timings.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from voice_gateway.tracing.report import (
    format_report,
    percentile,
    summarize_by_mode,
    summarize_records,
)


def _load_jsonl_resilient(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"WARNING: skipping corrupt JSONL line {line_no} in {path}: {exc}",
                    file=sys.stderr,
                )
                continue
            if not isinstance(parsed, dict):
                print(
                    f"WARNING: skipping non-object JSONL line {line_no} in {path} "
                    f"(got {type(parsed).__name__})",
                    file=sys.stderr,
                )
                continue
            rows.append(parsed)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice Gateway latency report")
    parser.add_argument("--turns", type=Path, default=Path("logs/turns.jsonl"))
    parser.add_argument("--client", type=Path, default=Path("logs/client_timings.jsonl"))
    args = parser.parse_args()

    turns = _load_jsonl_resilient(args.turns)
    print("=== Server-side per-stage latency (all modes) ===")
    print(format_report(summarize_records(turns)))

    by_mode = summarize_by_mode(turns)
    if by_mode:
        for mode in sorted(by_mode):
            print(f"\n=== Server-side latency [{mode}] ===")
            print(format_report(by_mode[mode]))

    client_rows = _load_jsonl_resilient(args.client)
    if client_rows:
        print("\n=== Client-side WebAudio latency ===")
        for metric in ("e2e_ms", "interruption_to_silence_ms"):
            vals: list[float] = []
            for row in client_rows:
                if row.get("metric") != metric:
                    continue
                raw_val = row.get("value_ms")
                if raw_val is None:
                    print(
                        f"WARNING: skipping client timing row missing 'value_ms' "
                        f"for metric '{metric}'",
                        file=sys.stderr,
                    )
                    continue
                try:
                    vals.append(float(raw_val))
                except (TypeError, ValueError):
                    print(
                        f"WARNING: skipping invalid 'value_ms' ({raw_val!r}) for metric '{metric}'",
                        file=sys.stderr,
                    )
            if not vals:
                continue
            print(
                f"{metric:<30} n={len(vals):>4} "
                f"p50={percentile(vals, 50):>7.2f}ms "
                f"p95={percentile(vals, 95):>7.2f}ms "
                f"p99={percentile(vals, 99):>7.2f}ms"
            )


if __name__ == "__main__":
    main()
