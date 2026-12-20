# Grounded or Not — Deterministic RAG Groundedness Checker

A small, readable Python checker that splits an AI support answer into claims, verifies each claim against a reference policy without paid APIs or LLMs, and prints a clean tabular CLI report with ASCII charts.

## Project Structure

```text
rag-groundedness-checker/
├── checker.py          # Public check(reference, answer) API + CLI entry point
├── rules.py            # Tokenization, similarity, and 5 deterministic checks
├── report.py           # ASCII table and bar-chart formatter
├── test_checker.py     # End-to-end and per-rule tests
└── data/
    ├── policy.txt      # Reference return policy
    └── ai_response.json# 3 hand-written cases (supported, unsupported, partial)
```

## Run in One Command

```bash
python checker.py
```

Or check any single answer directly:

```bash
python checker.py --answer "You can return products within 14 days of purchase."
```

## Run Tests

```bash
python -m unittest -v test_checker.py
```

## How It Works

`check(reference_text, answer_text)` only reads the policy and answer (never `expected_*` test fields):

1. **Split & Match**: Splits both texts into sentences and finds the closest policy sentence for each claim using Dice/F1 word overlap (**Policy Similarity**).
2. **Deterministic Rules**: Runs 5 focused checks on each claim:
   - `NUMBER_MISMATCH`: Flags numbers/units not present in the policy (e.g., `2 business days`).
   - `DIRECTION_FLIP`: Catches reversed time windows (`after 14 days` vs. `within 14 days`).
   - `FEE_POLARITY`: Catches cost flips (`for free` when the policy requires a fee).
   - `NEGATION_FLIP`: Catches dropped or inverted negations (`not eligible` -> `eligible`).
   - `UNGROUNDED_FACTS`: Flags claims introducing substantial terms absent from the policy (e.g., `bank account`).
3. **Overall Verdict**: `SUPPORTED` (all claims pass), `UNSUPPORTED` (none pass), or `PARTIAL` (mixed). The CLI also compares **Groundedness %** against **Policy Similarity %** to show why naive word overlap alone misses polarity-flipped hallucinations (`case_unsupported` has ~86% similarity but 0% groundedness).
