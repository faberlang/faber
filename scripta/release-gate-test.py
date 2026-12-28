#!/usr/bin/env python3
"""Regression tests for release-gate proof wiring."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "release-gate"


class ReleaseGateProofWiring(unittest.TestCase):
    def test_public_export_is_built_and_tested_as_a_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Cargo.toml").touch()
            (root / "crates").mkdir()
            scripts = root / "scripta"
            export = scripts / "export-public"
            export.mkdir(parents=True)
            shutil.copy2(SCRIPT, scripts / "release-gate")

            call_log = root / "calls.log"
            check_build = export / "check-build"
            check_build.write_text(
                '#!/usr/bin/env bash\nprintf "check-build %s\\n" "$*" >> "$CALL_LOG"\n',
                encoding="utf-8",
            )
            check_build.chmod(0o755)

            bin_dir = root / "bin"
            bin_dir.mkdir()
            cargo = bin_dir / "cargo"
            cargo.write_text(
                '#!/usr/bin/env bash\nprintf "cargo %s\\n" "$*" >> "$CALL_LOG"\n',
                encoding="utf-8",
            )
            cargo.chmod(0o755)

            env = os.environ.copy()
            # Non-interactive bash must not run ambient startup hooks that replace PATH.
            env.pop("BASH_ENV", None)
            env["CALL_LOG"] = str(call_log)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
            result = subprocess.run(
                ["bash", str(scripts / "release-gate")],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = call_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                calls,
                [
                    "check-build --test-workspace",
                    "cargo test -p radix-hygiene --test workspace_budgets",
                    "cargo test --workspace --no-fail-fast",
                ],
            )
            self.assertIn("public export build and workspace tests", result.stdout)


if __name__ == "__main__":
    unittest.main()
