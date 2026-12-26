#!/usr/bin/env python3
"""Tests for corpus-legs exit-status propagation."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


class CorpusLegsTest(unittest.TestCase):
    def run_wrapper(self, failing_targets: set[str]) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="corpus-legs-test-") as temporary:
            root = Path(temporary)
            script = root / "scripta" / "corpus-legs"
            script.parent.mkdir()
            shutil.copy2(ROOT / "scripta" / "corpus-legs", script)

            faber = root / "target" / "debug" / "faber-full"
            faber.parent.mkdir(parents=True)
            failures = " ".join(sorted(failing_targets))
            faber.write_text(
                "#!/bin/sh\n"
                f"case \" {failures} \" in *\" $4 \"*) exit 9 ;; esac\n"
                "exit 0\n",
                encoding="utf-8",
            )
            faber.chmod(0o755)
            return subprocess.run(
                ["bash", str(script), "--out", str(root / "legs"), "wasm", "sexp"],
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, "TMPDIR": temporary},
            )

    def test_wrapper_fails_if_any_leg_fails(self) -> None:
        result = self.run_wrapper({"wasm"})

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("wasm rc=9", result.stdout)
        self.assertIn("sexp rc=0", result.stdout)

    def test_wrapper_succeeds_when_every_leg_succeeds(self) -> None:
        result = self.run_wrapper(set())

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("wasm rc=0", result.stdout)
        self.assertIn("sexp rc=0", result.stdout)


if __name__ == "__main__":
    unittest.main()
