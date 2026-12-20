"""Tests for the deterministic groundedness checker."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import checker

DATA_DIR = Path(__file__).parent / "data"


class TestGroundednessChecker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = (DATA_DIR / "policy.txt").read_text(encoding="utf-8")
        cls.cases = json.loads((DATA_DIR / "ai_response.json").read_text(encoding="utf-8"))["cases"]

    def test_dataset_cases(self) -> None:
        """Verify overall and per-claim verdicts match the 3 hand-written cases."""
        for case in self.cases:
            with self.subTest(case_id=case["id"]):
                res = checker.check(self.policy, case["answer"])
                self.assertEqual(res["overall"], case["expected_overall"])
                self.assertEqual(len(res["claims"]), len(case["expected_claims"]))
                for actual, expected in zip(res["claims"], case["expected_claims"]):
                    self.assertEqual(actual["verdict"], expected["verdict"])

    def test_catches_each_failure_mode(self) -> None:
        """Spot-check individual deterministic flags."""
        checks = [
            ("You can return products after 14 days of purchase.", "DIRECTION_FLIP"),
            ("You can return products within 14 days for free.", "FEE_POLARITY"),
            ("Opened electronics are eligible for a full refund.", "NEGATION_FLIP"),
            ("Refunds arrive in 2 business days.", "NUMBER_MISMATCH"),
            ("You also get a complimentary loyalty voucher.", "UNGROUNDED_FACTS"),
        ]
        for answer, expected_flag in checks:
            with self.subTest(flag=expected_flag):
                res = checker.check(self.policy, answer)
                self.assertEqual(res["overall"], "UNSUPPORTED")
                self.assertIn(expected_flag, res["claims"][0]["flags"])

    def test_empty_answer(self) -> None:
        res = checker.check(self.policy, "   ")
        self.assertEqual(res["overall"], "UNSUPPORTED")
        self.assertEqual(res["claims"], [])


if __name__ == "__main__":
    unittest.main()
