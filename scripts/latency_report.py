"""Print p50/p95/p99 per-stage latency table from logs/turns.jsonl & client_timings.jsonl."""

from __future__ import annotations

import argparse
from pathlib import Path

from voice_gateway.tracing.report import (
    format_report,
    load_jsonl,
    percentile,
    summarize_records,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice Gateway latency report")
    parser.add_argument("--turns", type=Path, default=Path("logs/turns.jsonl"))
    parser.add_argument("--client", type=Path, default=Path("logs/client_timings.jsonl"))
    args = parser.parse_args()

    turns = load_jsonl(args.turns)
    print("=== Server-side per-stage latency ===")
    print(format_report(summarize_records(turns)))

    client_rows = load_jsonl(args.client)
    if client_rows:
        print("\n=== Client-side WebAudio latency ===")
        for metric in ("e2e_ms", "interruption_to_silence_ms"):
            vals = [float(r["value_ms"]) for r in client_rows if r.get("metric") == metric]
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
