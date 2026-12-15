#!/usr/bin/env python3
"""Fixture test for the matrix freshness gate (run by check-static-gates).

Pins two properties: stage 1 really executes `render-matrices.py --check`,
and that check fails on drift or a missing matrix rather than skipping.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTA = Path(__file__).resolve().parent
RENDERER = SCRIPTA / "render-matrices.py"
STATIC_GATES = SCRIPTA / "check-static-gates"
MATRICES = ("EBNF_MATRIX.md", "CONVERSIO_MATRIX.md")


def render(out: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "MATRICES_OUT": str(out)}
    return subprocess.run(
        [sys.executable, str(RENDERER), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


class MatrixFreshnessGate(unittest.TestCase):
    def rendered_out(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        result = render(out)
        self.assertEqual(result.returncode, 0, result.stderr)
        return out

    def test_stage_one_executes_the_check(self):
        commands = [
            line.strip().removeprefix("gate ")  # check-static-gates runs each gate as `gate <command>`
            for line in STATIC_GATES.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        ]
        self.assertIn("python3 scripta/render-matrices.py --check", commands)

    def test_fresh_render_passes(self):
        result = render(self.rendered_out(), "--check")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("matrices fresh", result.stdout)

    def test_drifted_cell_fails_naming_the_file(self):
        for name in MATRICES:
            with self.subTest(matrix=name):
                out = self.rendered_out()
                path = out / name
                text = path.read_text(encoding="utf-8")
                self.assertIn("✓", text)
                path.write_text(text.replace("✓", "✕", 1), encoding="utf-8")
                result = render(out, "--check")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(f"{path} is stale", result.stderr)

    def test_missing_matrix_fails(self):
        for name in MATRICES:
            with self.subTest(matrix=name):
                out = self.rendered_out()
                (out / name).unlink()
                result = render(out, "--check")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(f"{out / name} missing", result.stderr)


if __name__ == "__main__":
    unittest.main()
