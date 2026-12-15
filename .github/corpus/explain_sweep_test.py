#!/usr/bin/env python3
"""Behavior tests for the faber explain sweep (a stand-in faber prints the list and the entries)."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SWEEP = Path(__file__).with_name("explain-sweep")

LIST = """KEYWORDS
  non est                  logic       Bitwise or and est-negation operators.
  modulus<u16>             arithmetic  Unsigned 16-bit modular-word arithmetic.

OPERATORS
  saturating<W, 0 ‥ ROWS>  arithmetic  A static size ends a ranged policy's range.
"""


def fake_faber(directory, list_text, failing=()):
    """A shell script standing in for faber: `explain --list` prints list_text, `explain <term>`
    (always after `--`) prints a line, or fails for a term in failing."""
    (directory / "list.txt").write_text(list_text)
    (directory / "failing.txt").write_text("".join(f"{t}\n" for t in failing))
    script = directory / "faber"
    script.write_text(f"""#!/bin/sh
[ "$1" = explain ] || exit 2
case "$2" in
  --list) [ "$3" = --json ] && exit 2; cat '{directory}/list.txt';;
  --) grep -qxF -- "$3" '{directory}/failing.txt' && {{ echo "error: no entry" >&2; exit 1; }}
      echo "entry for $3";;
  *) exit 2;;
esac
""")
    script.chmod(0o755)
    return script


class ExplainSweepTest(unittest.TestCase):
    def sweep(self, list_text, failing=()):
        with tempfile.TemporaryDirectory() as tmp:
            faber = fake_faber(Path(tmp), list_text, failing)
            env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"}
            return subprocess.run([str(SWEEP), str(faber)], capture_output=True, text=True, env=env)

    def test_terms_with_spaces_and_symbols_are_read_whole(self):
        result = self.sweep(LIST)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("3 terms", result.stdout)

    def test_every_failing_term_is_named(self):
        result = self.sweep(LIST, failing=("non est", "saturating<W, 0 ‥ ROWS>"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("'non est' failed", result.stdout)
        self.assertIn("'saturating<W, 0 ‥ ROWS>' failed", result.stdout)
        self.assertNotIn("modulus", result.stdout.split("failed.")[1])

    def test_a_row_of_another_shape_fails_the_sweep(self):
        result = self.sweep(LIST + "  lonely-term\n")
        self.assertEqual(result.returncode, 1)
        self.assertIn("unreadable list line", result.stdout)

    def test_a_failing_list_fails_the_sweep(self):
        result = self.sweep("")
        self.assertEqual(result.returncode, 1)
        self.assertIn("explain --list failed", result.stdout)


if __name__ == "__main__":
    unittest.main()
