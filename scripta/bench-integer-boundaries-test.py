#!/usr/bin/env python3
"""Deterministic checks for the opt-in integer boundary driver."""

import importlib.util
import itertools
import json
import statistics
import subprocess
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "integer_boundaries", Path(__file__).with_name("bench-integer-boundaries.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BoundaryTests(unittest.TestCase):
    def test_widths_and_high_limbs(self):
        self.assertEqual(bench.WIDTHS, (63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513))
        for width in bench.WIDTHS:
            a, b = bench.operands(width, "high")
            self.assertEqual(a.bit_length(), width)
            self.assertEqual(b.bit_length(), width - 1)
            self.assertLess(a + b, 1 << width)
            self.assertLess(bench.operands(width, "small")[0].bit_length(), width)

    def test_arithmetic_oracles(self):
        self.assertEqual([bench.evaluate(op, 43, 7) for op in bench.OPERATIONS],
                         [50, 301, 6, 1, 50])
        self.assertEqual([bench.evaluate(op, 7, 43) for op in bench.OPERATIONS],
                         [50, 301, 0, 7, 50])
        for width in bench.WIDTHS:
            for operation in bench.OPERATIONS:
                bounds = bench.widths_for(width, operation, "fixed")
                a, b = bench.operands(width, "high")
                self.assertLessEqual(bench.evaluate(operation, a, b).bit_length(),
                                     bounds["return_bits"])
                self.assertIsNone(bench.widths_for(width, operation, "inf")["operand_bits"])

    def test_generated_kernel_and_timing_boundaries(self):
        for operation in bench.OPERATIONS:
            source = bench.source_for(129, operation, "high", "fixed", 101)
            self.assertIn("fn compute(unsigned[129] a, unsigned[129] b)", source)
            self.assertLess(source.index("let unsigned[129] a ←"), source.index("time.monotonic()"))
            self.assertLess(source.index("time.monotonic()"), source.index("compute(a, b)"))
            self.assertLess(source.index("compute(b, a)"), source.index("let int elapsed"))
            self.assertLess(source.index("let int elapsed"), source.index("console.out"))
        self.assertIn("let unsigned[129] checked ← a + b", bench.source_for(
            129, "store", "small", "fixed", 101))
        self.assertIn("fn compute(inf a, inf b) → inf", bench.source_for(
            129, "multiply", "small", "inf", 101))

    def test_output_and_trap_validation(self):
        expected = bench.expected_values(63, "divide", "small", 3)
        self.assertEqual(expected, (6, 0))
        self.assertEqual(bench.parse_output("6\n0\n123\n", expected), 123)
        for output in ("6\n0\n-1", "7\n0\n1", "6\n1"):
            with self.assertRaises(ValueError):
                bench.parse_output(output, expected)
        process = subprocess.CompletedProcess([], 70, "", "9223372036854775808 checked integer overflow")
        self.assertTrue(bench.check_store_trap(process, 63))
        self.assertFalse(bench.check_store_trap(process, 64))
        self.assertIn("9223372036854775807", bench.store_overflow_source(63))

    def test_hir_width_reader(self):
        hir = '''      types
      (sized-numeric int u64)
      (sized-numeric int (unsigned-bits 65))
    )
          "compute"
          (expression 3 (span 1 8) 1 (binary add
            (expression 4 (span 1 2) 0 (path a))
            (expression 5 (span 7 8) 0 (path b))))
'''
        self.assertEqual(bench.hir_widths(hir), {"result": 65, "operands": [64, 64]})
        self.assertEqual(bench.hir_widths("unrecognized")["status"], "unavailable")

    def test_pinned_baseline_matrix(self):
        path = Path(__file__).resolve().parents[1] / "corpus/bench/integer-width/baseline-boundaries-1.40.0.json"
        baseline = json.loads(path.read_text())
        expected_cases = {f"w{w}-{op}-{inp}-{rep}" for w, op, inp, rep in itertools.product(
            bench.WIDTHS, bench.OPERATIONS, bench.INPUTS, bench.REPRESENTATIONS)}
        self.assertEqual({row["case"] for row in baseline["results"]}, expected_cases)
        self.assertEqual(len(baseline["results"]), len(expected_cases))
        for row in baseline["results"]:
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["jit"]["status"], "ok")
            self.assertIn("result", row["hir_widths"])
            self.assertEqual(len(row["samples_ns"]), baseline["measured_runs"] + 1)
            measured = row["samples_ns"][1:]
            self.assertEqual(row["median_ns"], statistics.median(measured))
            self.assertEqual(row["spread_ns"], max(measured) - min(measured))
        self.assertEqual(set(baseline["store_overflow_checks"]), set(map(str, bench.WIDTHS)))


if __name__ == "__main__":
    unittest.main()
