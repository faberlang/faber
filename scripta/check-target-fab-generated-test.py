#!/usr/bin/env python3
"""Exercise the native radix-target generation gate without a compiler installation."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TargetFabGeneratedTest(unittest.TestCase):
    def test_gate_checks_generation_library_mode_and_fixed_point(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripta").mkdir()
            (root / "native" / "radix-target").mkdir(parents=True)
            (root / "native" / "radix-target" / "faber.toml").write_text(
                '[build]\nkind = "lib"\n', encoding="utf-8"
            )
            for name in ("check-target-fab-generated", "generate-native"):
                dst = root / "scripta" / name
                shutil.copy(ROOT / "scripta" / name, dst)
                dst.chmod(0o755)

            bindir = root / "bin"
            bindir.mkdir()
            faber = bindir / "faber"
            faber.write_text(
                """#!/bin/sh
[ "$1" = "emit" ] && [ "$2" = "--target" ] && [ "$3" = "rust" ] && [ "$4" = "--library" ] || exit 9
[ "${FAIL_EMIT:-0}" = 0 ] || exit 7
if [ -n "${COUNTER_FILE:-}" ]; then
  count=0
  [ ! -f "$COUNTER_FILE" ] || count="$(cat "$COUNTER_FILE")"
  count=$((count + 1))
  printf '%s' "$count" > "$COUNTER_FILE"
  if [ "$count" -eq 2 ] && [ "${DRIFT_SECOND:-0}" = "1" ]; then
    printf 'pub fn drifted() {}\\n'
    exit 0
  fi
fi
printf '%s\\n' "${EMITTED:-pub fn ok() {}}"
""",
                encoding="utf-8",
            )
            faber.chmod(0o755)

            def run(**extra: str) -> subprocess.CompletedProcess[str]:
                env = {
                    **os.environ,
                    "PATH": f"{bindir}:{os.environ['PATH']}",
                    "BASH_ENV": "/dev/null",
                    **extra,
                }
                env.pop("FABER_STAGE0", None)
                return subprocess.run(
                    [str(root / "scripta/check-target-fab-generated")],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )

            ok = run()
            self.assertEqual(ok.returncode, 0, ok.stderr)

            has_main = run(EMITTED="fn main() {}")
            self.assertNotEqual(has_main.returncode, 0)
            self.assertIn("fn main() {", has_main.stderr)

            counter = root / "calls"
            drifted = run(COUNTER_FILE=str(counter), DRIFT_SECOND="1")
            self.assertNotEqual(drifted.returncode, 0)
            self.assertIn("drifted", drifted.stdout)

            failed = run(FAIL_EMIT="1")
            self.assertNotEqual(failed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
