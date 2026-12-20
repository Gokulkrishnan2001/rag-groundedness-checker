"""Deterministic groundedness checker: splits an AI answer into claims and verifies each."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import report
import rules


def check(reference_text: str, answer_text: str) -> dict[str, Any]:
    """Evaluate every claim in answer_text against reference_text only."""
    ref_sentences = rules.split_sentences(reference_text)
    all_ref_words = rules.content_words(reference_text)
    claims = rules.split_sentences(answer_text)

    claim_results: list[dict[str, Any]] = []
    for claim in claims:
        claim_words = rules.content_words(claim)
        matched_sent, matched_words, sim = rules.find_best_match(claim_words, ref_sentences)
        overlap = len(claim_words & matched_words)

        findings = [
            f
            for f in (
                rules.check_numbers(claim, reference_text),
                rules.check_direction(claim, matched_sent),
                rules.check_fee_polarity(claim, reference_text),
                rules.check_negation(claim, matched_sent, overlap),
                rules.check_grounding(claim_words, matched_words, all_ref_words),
            )
            if f is not None
        ]

        flags = [flag for flag, _ in findings]
        verdict = "UNSUPPORTED" if flags else "SUPPORTED"
        reason = (
            " ".join(msg for _, msg in findings)
            if flags
            else f'Supported by policy: "{matched_sent}"'
        )
        claim_results.append(
            {
                "claim": claim,
                "verdict": verdict,
                "similarity": round(sim, 4),
                "flags": flags,
                "reason": reason,
            }
        )

    total = len(claim_results)
    supported = sum(1 for c in claim_results if c["verdict"] == "SUPPORTED")
    if total == 0 or supported == 0:
        overall = "UNSUPPORTED"
    elif supported == total:
        overall = "SUPPORTED"
    else:
        overall = "PARTIAL"

    return {
        "overall": overall,
        "groundedness_score": round(supported / total, 4) if total else 0.0,
        "policy_similarity": round(sum(c["similarity"] for c in claim_results) / total, 4) if total else 0.0,
        "supported_count": supported,
        "unsupported_count": total - supported,
        "claims": claim_results,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and print a tabular groundedness report."""
    parser = argparse.ArgumentParser(description="Check if an AI answer is grounded in a policy.")
    parser.add_argument("--policy", type=Path, default=Path("data/policy.txt"))
    parser.add_argument("--cases", type=Path, default=Path("data/ai_response.json"))
    parser.add_argument("--answer", type=str, default=None, help="Check a single answer string.")
    args = parser.parse_args(argv)

    reference_text = args.policy.read_text(encoding="utf-8")
    if args.answer is not None:
        results = [("cli_answer", check(reference_text, args.answer))]
    else:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
        results = [(case["id"], check(reference_text, case["answer"])) for case in cases]

    print(report.format_dashboard(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
