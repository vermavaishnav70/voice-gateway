"""Gate 1+ Transcription WER & technical-term accuracy evaluation harness.

Reads a local gitignored JSONL manifest (`evals/data/manifest.jsonl`) where each line is:
  {
    "audio_path": "evals/data/clip01.wav",
    "reference": "We use Pipecat over WebRTC with Redis checkpoints.",
    "terms": ["Pipecat", "WebRTC", "Redis"]
  }

Targets from PLAN.md (do NOT weaken):
  - WER < 15%
  - Technical terms accuracy > 90%
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from google import genai
from google.genai import types

from voice_gateway.config import load_config

TARGET_MAX_WER = 0.15
TARGET_MIN_TERM_ACCURACY = 0.90

_PUNCT_RE = re.compile(r"[^\w\s]+")


def normalize_text(text: str) -> list[str]:
    return [w for w in _PUNCT_RE.sub(" ", text.lower()).split() if w]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Standard Levenshtein word error rate."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1] / len(ref)


def compute_term_accuracy(terms: list[str], hypothesis: str) -> tuple[int, int]:
    if not terms:
        return 0, 0
    norm_hyp = " " + " ".join(normalize_text(hypothesis)) + " "
    hits = 0
    for term in terms:
        norm_term = " ".join(normalize_text(term))
        if norm_term and f" {norm_term} " in norm_hyp:
            hits += 1
    return hits, len(terms)


async def transcribe_file_gemini(
    audio_path: Path,
    *,
    api_key: str,
    model: str = "gemini-3.5-transcribe",
    vocabulary: list[str] | None = None,
) -> str:
    """Transcribe a recorded audio clip using Gemini Transcribe (unary)."""
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    raw_bytes = audio_path.read_bytes()
    suffix = audio_path.suffix.lower()
    mime = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
    }.get(suffix, "audio/wav")

    prompt = "Transcribe the speech verbatim."
    if vocabulary:
        prompt += " Domain terms: " + ", ".join(vocabulary[:100])

    resp = await client.aio.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=raw_bytes, mime_type=mime),
            prompt,
        ],
    )
    return (resp.text or "").strip()


async def run_eval(manifest_path: Path, model: str) -> int:
    if not manifest_path.exists():
        print(
            f"Manifest not found at {manifest_path}.\n"
            "Add your consented local audio clips under evals/data/ (gitignored) "
            "and create evals/data/manifest.jsonl."
        )
        return 2

    cfg, secrets = load_config()
    if not secrets.google_api_key:
        print("GOOGLE_API_KEY is required to run real transcription evals.")
        return 2

    api_key = secrets.google_api_key.get_secret_value()
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    if not rows:
        print("Manifest is empty.")
        return 2

    wers: list[float] = []
    term_hits = 0
    term_total = 0

    for idx, row in enumerate(rows, start=1):
        clip = Path(row["audio_path"])
        ref = row["reference"]
        terms = row.get("terms", [])
        hyp = await transcribe_file_gemini(
            clip, api_key=api_key, model=model, vocabulary=cfg.stt.vocabulary
        )
        w = compute_wer(ref, hyp)
        h, t = compute_term_accuracy(terms, hyp)
        wers.append(w)
        term_hits += h
        term_total += t
        print(f"[{idx}/{len(rows)}] WER={w:.1%} terms={h}/{t} file={clip.name}")

    avg_wer = sum(wers) / len(wers)
    term_acc = (term_hits / term_total) if term_total else 1.0
    print(f"\nOverall WER: {avg_wer:.2%} (target < {TARGET_MAX_WER:.0%})")
    print(f"Term accuracy: {term_acc:.2%} (target > {TARGET_MIN_TERM_ACCURACY:.0%})")

    passed = avg_wer < TARGET_MAX_WER and term_acc > TARGET_MIN_TERM_ACCURACY
    return 0 if passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WER transcription evaluation")
    parser.add_argument("--manifest", type=Path, default=Path("evals/data/manifest.jsonl"))
    parser.add_argument("--model", default="gemini-3.5-transcribe")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_eval(args.manifest, args.model)))


if __name__ == "__main__":
    main()
