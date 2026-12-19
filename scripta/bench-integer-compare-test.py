#!/usr/bin/env python3
"""Check paired benchmark ordering without running a compiler."""

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("integer_compare", Path(__file__).with_name("bench-integer-compare.py"))
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


class CompareTests(unittest.TestCase):
    def test_each_round_visits_both_compilers_for_every_fixture(self):
        names = ["a", "b", "c"]
        for index in range(6):
            order = compare.order(names, index)
            self.assertEqual(len(order), 6)
            self.assertEqual(set(order), {(name, label) for name in names for label in ("before", "after")})
        self.assertEqual(compare.order(names, 0)[0], ("a", "before"))
        self.assertEqual(compare.order(names, 1)[0], ("b", "after"))


if __name__ == "__main__":
    unittest.main()
