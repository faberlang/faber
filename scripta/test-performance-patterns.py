#!/usr/bin/env python3
"""Regression checks for the Schelling performance evidence in PATTERNS.md."""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path


PATTERNS_PATH = Path(
    os.environ.get(
        "PATTERNS_DOC",
        str(Path(__file__).resolve().parent.parent / "corpus" / "bench-gpu" / "PATTERNS.md"),
    )
)
PATTERNS = PATTERNS_PATH.read_text()


def section(start: str, end: str) -> str:
    start_at = PATTERNS.index(start)
    end_at = PATTERNS.index(end, start_at)
    return PATTERNS[start_at:end_at]


class PerformancePatternsTest(unittest.TestCase):
    def assert_evidence_present(self, evidence: str, haystack: str) -> None:
        self.assertTrue(
            evidence in haystack,
            f"missing retained evidence: {evidence!r}",
        )

    def test_evidence_ledger_entries_15_through_37_are_retained(self) -> None:
        ledger = section(
            "## 5. Open compiler-side opportunities",
            "## 6. Evidence gaps",
        )
        numbered_entries = {
            int(match.group(1))
            for match in re.finditer(r"(?m)^[ \t]*(\d+)\. \*\*", ledger)
        }
        self.assertTrue(set(range(15, 38)).issubset(numbered_entries))
        retained_topics = (
            "Borrow recursive optional class reads",
            "proven direct list access in LLVM",
            "indirect C comparators",
            "C arena retention",
            "Propagate index bounds",
            "Lower only arithmetic identities",
            "Remove allocation and shared coordination",
            "Integer maps need integer mixing",
            "Do not clone immutable text",
            "native remainder fast path",
            "typed cell accessor",
            "Feed pure list reads",
            "Safe integers do not require BigInt",
            "Batch CPU worker results",
            "Select range direction once",
            "Native range counters",
            "Checked native arithmetic",
            "Confirm the element type and projection",
            "Native overflow checks",
            "Exact floor division",
            "Checked typed cells",
            "Separate current-base resolution",
            "Measure a native-arithmetic change",
        )
        for topic in retained_topics:
            with self.subTest(topic=topic):
                self.assert_evidence_present(topic, ledger)

    def test_schelling_launch_cost_receipt_is_retained_and_qualified(self) -> None:
        self.assert_evidence_present(
            "### A15. Per-visit kernel sequences are launch-bound", PATTERNS
        )
        launch_record = section(
            "### A15. Per-visit kernel sequences", "## Scalability:"
        )
        for evidence in (
            "419 s",
            "302 s",
            "363 s",
            "9,234,809",
            "coordinate-adjacency",
        ):
            with self.subTest(evidence=evidence):
                self.assert_evidence_present(evidence, launch_record)

    def test_schelling_sequential_dynamics_record_matches_current_gap(self) -> None:
        ledger = section(
            "## 5. Open compiler-side opportunities",
            "## 6. Evidence gaps",
        )
        self.assert_evidence_present("Schelling sequential dynamics", ledger)
        for evidence in (
            "conditional launch",
            "scatter",
            "coordinate adjacency",
            "reduce via argmin",
            "2^24",
        ):
            with self.subTest(evidence=evidence):
                self.assert_evidence_present(evidence, ledger)


if __name__ == "__main__":
    unittest.main()
