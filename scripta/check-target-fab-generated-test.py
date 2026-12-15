#!/usr/bin/env python3
"""Exercise the target policy regeneration gate without a compiler installation."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class TargetFabGeneratedTest(unittest.TestCase):
    def test_gate_checks_emission_formatting_and_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripta").mkdir()
            source = Path(__file__).with_name("check-target-fab-generated")
            shutil.copy(source, root / "scripta/check-target-fab-generated")
            generated = root / "crates/radix-target-fab/src/lib.rs"
            generated.parent.mkdir(parents=True)
            generated.write_text("formatted\n")
            bindir = root / "bin"
            bindir.mkdir()
            faber = bindir / "faber"
            faber.write_text('''#!/bin/sh
[ "$*" = "emit --target rust crates/radix-target-fab/fab" ] || exit 9
[ "${FAIL_EMIT:-0}" = 0 ] || exit 7
printf '%s\\n' "${EMITTED:-unformatted}"
''')
            rustfmt = bindir / "rustfmt"
            rustfmt.write_text('''#!/bin/sh
[ "$1" = --edition ] && [ "$2" = 2024 ] || exit 9
[ "${FAIL_FORMAT:-0}" = 0 ] || exit 8
if grep -q '^unformatted$' "$3"; then printf 'formatted\\n' > "$3"; fi
''')
            faber.chmod(0o755)
            rustfmt.chmod(0o755)

            def run(**extra):
                env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "BASH_ENV": "/dev/null", **extra}
                return subprocess.run([root / "scripta/check-target-fab-generated"],
                                      env=env, capture_output=True, text=True)

            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            drift = run(EMITTED="different")
            self.assertNotEqual(drift.returncode, 0)
            self.assertIn("generated Rust is stale", drift.stderr)
            generated.write_text("changed checked-in Rust\n")
            self.assertNotEqual(run().returncode, 0)
            self.assertNotEqual(run(FAIL_EMIT="1").returncode, 0)
            self.assertNotEqual(run(FAIL_FORMAT="1").returncode, 0)


if __name__ == "__main__":
    unittest.main()
