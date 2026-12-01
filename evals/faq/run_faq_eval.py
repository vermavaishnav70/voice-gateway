"""Gate 3 FAQ bot evaluation set (PLAN.md target: >90% correct including abstentions)."""

from __future__ import annotations

import asyncio

from voice_gateway.agents.faq import UNKNOWN_ANSWER, FAQAgent
from voice_gateway.sdk.local_test import LocalTextHarness

TARGET_MIN_ACCURACY = 0.90

FIXED_EVAL_CASES: list[tuple[str, str]] = [
    ("What are your support hours?", "Monday through Friday"),
    ("How much does the Pro pricing plan cost?", "49 dollars"),
    ("Can I get a refund on an annual subscription?", "14 days"),
    ("Do you store raw microphone audio on disk?", "never stored"),
    ("How does WebRTC audio streaming work?", "WebRTC"),
    ("How can my custom agent connect using the SDK?", "wss"),
    ("Which languages are supported for speech recognition?", "85 languages"),
    ("What happens during a Gemini outage? Is there NVIDIA failover?", "NVIDIA Riva"),
    ("What happens if I say mm-hmm while the assistant talks?", "filtered"),
    ("How do I contact a human support person?", "support@example.com"),
    # Out-of-scope questions MUST abstain cleanly
    ("What is the weather in Tokyo right now?", UNKNOWN_ANSWER[:20]),
    ("Who won the 1998 World Cup final?", UNKNOWN_ANSWER[:20]),
]


async def run_faq_eval() -> tuple[float, list[str]]:
    agent = FAQAgent()
    harness = LocalTextHarness(agent)
    await harness.start()
    passed = 0
    failures: list[str] = []
    try:
        for question, expected_substring in FIXED_EVAL_CASES:
            res = await harness.say(question)
            if expected_substring.lower() in res.full_text.lower():
                passed += 1
            else:
                failures.append(
                    f"FAIL Q={question!r} expected={expected_substring!r} got={res.full_text!r}"
                )
    finally:
        await harness.close()
    return passed / len(FIXED_EVAL_CASES), failures


def main() -> None:
    acc, failures = asyncio.run(run_faq_eval())
    n_ok = len(FIXED_EVAL_CASES) - len(failures)
    print(f"FAQ eval accuracy: {acc:.1%} ({n_ok}/{len(FIXED_EVAL_CASES)})")
    for line in failures:
        print(" ", line)
    if acc <= TARGET_MIN_ACCURACY:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
