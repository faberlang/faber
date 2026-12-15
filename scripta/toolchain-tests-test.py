#!/usr/bin/env python3
"""Fixture tests for the toolchain test runner."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class ToolchainTests(unittest.TestCase):
    def test_runner_filters_host_rows_and_detects_stale_names(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "scripta").mkdir()
        runner = root / "scripta/toolchain-tests"
        shutil.copy2(Path(__file__).resolve().parent / "toolchain-tests", runner)
        (root / "scripta/toolchain-tests.list").write_text(
            "demo\t--lib\tcommon\n"
            "demo\t--lib\tmac_only\tmacos\n"
            "other\t--lib\tonly_mac_group\tmacos\n"
        )
        bin_dir = root / "bin"
        bin_dir.mkdir()
        uname = bin_dir / "uname"
        uname.write_text('#!/bin/sh\necho "$TEST_HOST"\n')
        uname.chmod(0o755)
        cargo = bin_dir / "cargo"
        cargo.write_text(
            '#!/bin/bash\n'
            'names=0; exact=0\n'
            'for arg in "$@"; do\n'
            '  if [[ "$exact" == 1 ]]; then\n'
            '    echo "RUN:$arg"; [[ "$arg" == "${MISSING:-}" ]] || ((names+=1))\n'
            '  elif [[ "$arg" == --exact ]]; then exact=1; fi\n'
            'done\n'
            'echo "test result: ok. $names passed; 0 failed"\n'
        )
        cargo.chmod(0o755)

        def invoke(host, missing="", *args):
            env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                   "TEST_HOST": host, "MISSING": missing}
            env.pop("BASH_ENV", None)
            return subprocess.run([str(runner), *args], env=env,
                                  text=True, capture_output=True, check=False)

        linux = invoke("Linux")
        self.assertEqual(linux.returncode, 0, linux.stdout + linux.stderr)
        self.assertIn("RUN:common", linux.stderr)
        self.assertNotIn("RUN:mac_only", linux.stderr)
        self.assertNotIn("only_mac_group", linux.stdout)
        mac = invoke("Darwin")
        self.assertEqual(mac.returncode, 0, mac.stdout + mac.stderr)
        self.assertIn("RUN:mac_only", mac.stderr)
        self.assertIn("RUN:only_mac_group", mac.stderr)
        stale_mac = invoke("Darwin", "mac_only")
        self.assertEqual(stale_mac.returncode, 1)
        self.assertIn("STALE", stale_mac.stdout)
        stale_linux = invoke("Linux", "common")
        self.assertEqual(stale_linux.returncode, 1)
        self.assertIn("STALE", stale_linux.stdout)
        listing = invoke("Linux", "", "--list")
        self.assertEqual(listing.returncode, 0)
        self.assertNotIn("other", listing.stdout)
        (root / "scripta/toolchain-tests.list").write_text(
            "demo\t--lib\tcommon\tmacoss\n")
        invalid = invoke("Linux", "", "--list")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("invalid toolchain test row", invalid.stderr)


if __name__ == "__main__":
    unittest.main()
