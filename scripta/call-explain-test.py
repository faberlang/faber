#!/usr/bin/env python3
"""Regression check for the call reference's route-resolution guidance."""

from pathlib import Path
import unittest


class CallExplainTest(unittest.TestCase):
    def test_common_mistake_distinguishes_checked_and_runtime_routes(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "corpus/reference/keyword/ad/sermo-conversio.fab").read_text()
        mistakes = source.split(r"\subsection*{Common Mistakes}", 1)[1].split(
            r"\end{itemize}", 1
        )[0]
        route_item = next(item for item in mistakes.split(r"\item") if "misspelled route" in item)
        checked, runtime = route_item.split("Reserved built-in prefixes", 1)
        for expected in ("faber check", "E1934", "[routes]", "@owner/pkg:"):
            self.assertIn(expected, checked)
        for expected in ("runtime:", "faber:", "run time", "fail when called"):
            self.assertIn(expected, " ".join(runtime.split()))


if __name__ == "__main__":
    unittest.main()
