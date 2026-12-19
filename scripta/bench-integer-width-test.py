#!/usr/bin/env python3
"""Unit tests for the timing driver; no compiler or timing thresholds required."""

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("integer_width", Path(__file__).with_name("bench-integer-width.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class DriverTests(unittest.TestCase):
    def test_summary_excludes_warmup(self):
        self.assertEqual(bench.summarize([100, 2, 4, 3]), {
            "samples_ms": [100, 2, 4, 3], "median_ms": 3, "spread_ms": 2,
        })

    def test_interleaving_rotates_without_losing_cases(self):
        self.assertEqual(bench.round_order(["a", "b", "c"], 1), ["b", "c", "a"])
        self.assertEqual(bench.round_order(["a", "b", "c"], 3), ["a", "b", "c"])

    def test_output_is_checked(self):
        bench.check_output("1000006\n", "1000006")
        with self.assertRaises(ValueError):
            bench.check_output("1000007\n", "1000006")

    def test_fixtures_exist(self):
        for name in bench.EXPECTED:
            self.assertTrue((bench.FIXTURES / f"{name}.fab").is_file())


if __name__ == "__main__":
    unittest.main()
