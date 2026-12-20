"""Clean ASCII table and bar-chart formatter for CLI output."""

from __future__ import annotations

import textwrap
from collections import Counter
from typing import Any

COL_WIDTHS = [2, 11, 4, 42, 46]
WIDTH = 118


def bar(ratio: float, width: int = 20) -> str:
    """Render a pure-ASCII horizontal bar for a 0.0-1.0 value."""
    filled = int(round(max(0.0, min(1.0, ratio)) * width))
    return f"[{'#' * filled}{'-' * (width - filled)}]"


def format_table(headers: list[str], rows: list[list[str]], widths: list[int]) -> str:
    """Render a wrapped ASCII table."""
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def draw_row(values: list[str]) -> list[str]:
        cols = [textwrap.wrap(v, width=w) or [""] for v, w in zip(values, widths)]
        height = max(len(c) for c in cols)
        return [
            "|" + "|".join(f" {(c[i] if i < len(c) else ''):<{w}} " for c, w in zip(cols, widths)) + "|"
            for i in range(height)
        ]

    lines = [border, *draw_row(headers), border]
    for row in rows:
        lines.extend(draw_row(row))
        lines.append(border)
    return "\n".join(lines)


def format_dashboard(case_results: list[tuple[str, dict[str, Any]]]) -> str:
    """Format all evaluated cases as tables plus ASCII comparison charts."""
    line = "=" * WIDTH
    parts = [line, "RAG GROUNDEDNESS CHECKER REPORT", line]

    for case_id, res in case_results:
        g_pct = int(round(res["groundedness_score"] * 100))
        s_pct = int(round(res["policy_similarity"] * 100))
        parts.append(
            f"CASE: {case_id} | Overall: [{res['overall']}] | "
            f"Groundedness: {g_pct}% ({res['supported_count']}/{len(res['claims'])}) | "
            f"Policy Similarity: {s_pct}%"
        )
        rows = [
            [
                str(i),
                c["verdict"],
                f"{int(round(c['similarity'] * 100)):>3}%",
                c["claim"],
                (f"[{', '.join(c['flags'])}] " if c["flags"] else "") + c["reason"],
            ]
            for i, c in enumerate(res["claims"], start=1)
        ]
        parts.append(format_table(["#", "Verdict", "Sim", "Claim", "Flags & Reason"], rows, COL_WIDTHS))
        parts.append("")

    # Groundedness vs. Policy Similarity ASCII chart
    parts.append("GROUNDEDNESS vs. POLICY SIMILARITY")
    pad = max((len(cid) for cid, _ in case_results), default=10)
    for cid, res in case_results:
        g, s = res["groundedness_score"], res["policy_similarity"]
        note = "  <-- High similarity, 0% grounded!" if (s >= 0.60 and g == 0.0) else ""
        parts.append(f"  {cid:<{pad}}  Grounded   {bar(g)} {int(round(g * 100)):>3}%{note}")
        parts.append(f"  {'':<{pad}}  Similarity {bar(s)} {int(round(s * 100)):>3}%")

    # Failure flags summary
    flags = Counter(f for _, res in case_results for c in res["claims"] for f in c["flags"])
    if flags:
        parts.append("")
        parts.append("FAILURE FLAGS BREAKDOWN")
        top = max(flags.values())
        fpad = max(len(f) for f in flags)
        for flag, count in sorted(flags.items()):
            parts.append(f"  {flag:<{fpad}}  {bar(count / top, width=16)} {count}")

    parts.append(line)
    return "\n".join(parts)
