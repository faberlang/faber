#!/usr/bin/env python3
"""Regression coverage for migration fixture scratch-directory cleanup."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("test-migrate-binding-words.py")


def run_case(tmpdir: Path, *, force_failure: bool = False) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["TMPDIR"] = str(tmpdir)
    env.pop("MIGTEST_FORCE_FAILURE", None)
    if force_failure:
        env["MIGTEST_FORCE_FAILURE"] = "1"
    return subprocess.run(
        [sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True
    )


def test_scratch_trees_removed_on_success_and_failure() -> None:
    with tempfile.TemporaryDirectory(prefix="migtest-regression-") as tmp:
        root = Path(tmp)
        success = run_case(root)
        assert success.returncode == 0, success.stdout + success.stderr
        assert not list(root.glob("migtest-*"))

        failure = run_case(root, force_failure=True)
        assert failure.returncode != 0, failure.stdout + failure.stderr
        assert "forced failure for cleanup regression test" in failure.stderr
        assert not list(root.glob("migtest-*"))


if __name__ == "__main__":
    test_scratch_trees_removed_on_success_and_failure()
    print("ok  test_scratch_trees_removed_on_success_and_failure")
