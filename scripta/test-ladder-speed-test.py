#!/usr/bin/env python3
"""Bounded fixtures for the test-ladder timing and Stage 1 fmt runner."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent.parent
SCRIPT = (ROOT / "scripta/test").read_text()


def function(name: str) -> str:
    match = re.search(
        rf"(?ms)^{re.escape(name)}\(\) \{{\n.*?^\}}\n",
        SCRIPT,
    )
    if not match:
        raise AssertionError(f"could not find {name} in scripta/test")
    return match.group(0)


def run_shell(source: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/bash", "-c", source],
        text=True,
        capture_output=True,
        env={**os.environ, **(env or {})},
        check=False,
    )


def stage_timing_exit_status() -> None:
    harness = "\n".join(
        [
            "set -euo pipefail",
            function("run_timed"),
            "fake_stage() { return 73; }",
            'run_timed "stage 1" fake_stage',
        ]
    )
    result = run_shell(harness)
    assert result.returncode == 73, (result.returncode, result.stdout, result.stderr)
    assert result.stdout.count("timing: stage 1") == 1, result.stdout
    assert "s" in result.stdout.splitlines()[0], result.stdout
    assert "cargo" not in result.stdout + result.stderr


def formatter_green_and_red() -> None:
    with tempfile.TemporaryDirectory(prefix="radix-fmt-fixture-") as temp:
        root = Path(temp)
        bindir = root / "bin"
        bindir.mkdir()
        (bindir / "cargo").write_text(
            "#!/bin/sh\n"
            "printf '%s\\n' \"$*\" >>\"$CALL_LOG\"\n"
            "if [ \"$1\" = metadata ]; then\n"
            "  printf '%s\\n' '{\"packages\":[{\"name\":\"alpha\"},{\"name\":\"beta\"},{\"name\":\"gamma\"}]}'\n"
            "  exit 0\n"
            "fi\n"
            "if [ \"$1\" = fmt ] && [ \"$2\" = -p ] && [ \"$4\" = -p ]; then exit \"${BATCH_RC:-0}\"; fi\n"
            "if [ \"$1\" = fmt ] && [ \"$2\" = -p ]; then\n"
            "  if [ \"$3\" = beta ] && [ \"${BATCH_RC:-0}\" != 0 ]; then\n"
            "    printf '%s\\n' \"$3/src/lib.rs\"\n"
            "    exit 1\n"
            "  fi\n"
            "  exit 0\n"
            "fi\n"
            "if [ \"$1\" = fmt ]; then exit \"${BATCH_RC:-0}\"; fi\n"
            "exit 91\n"
        )
        (bindir / "cargo").chmod(0o755)

        project = root / "workspace"
        scripts = project / "scripta"
        scripts.mkdir(parents=True)
        (project / "Cargo.toml").write_text("[workspace]\nmembers = []\n")
        check_format = scripts / "check-format"
        shutil.copy2(ROOT / "scripta/check-format", check_format)

        log = root / "cargo.log"
        green = subprocess.run(
            [str(check_format)],
            text=True,
            capture_output=True,
            env={
                **os.environ,
                "PATH": f"{bindir}:{os.environ['PATH']}",
                "CALL_LOG": str(log),
            },
            check=False,
        )
        assert green.returncode == 0, (green.stdout, green.stderr)
        assert green.stdout.count(" ok\n") == 3, green.stdout
        assert "all 3 workspace members checked" in green.stdout, green.stdout
        calls = log.read_text().splitlines()
        fmt_calls = [line for line in calls if line.startswith("fmt ")]
        assert len(fmt_calls) == 1, calls
        assert fmt_calls[0] == "fmt -p alpha -p beta -p gamma -- --check", fmt_calls
        assert "--all" not in fmt_calls[0]

        log.write_text("")
        red = subprocess.run(
            [str(check_format)],
            text=True,
            capture_output=True,
            env={
                **os.environ,
                "PATH": f"{bindir}:{os.environ['PATH']}",
                "CALL_LOG": str(log),
                "BATCH_RC": "1",
            },
            check=False,
        )
        assert red.returncode == 1, (red.returncode, red.stdout, red.stderr)
        assert red.stdout.count(" ok\n") == 2, red.stdout
        assert "FAIL" in red.stdout, red.stdout
        assert "alpha" in red.stdout and "beta" in red.stdout and "gamma" in red.stdout
        calls = log.read_text().splitlines()
        fmt_calls = [line for line in calls if line.startswith("fmt ")]
        assert len(fmt_calls) == 4, calls
        assert fmt_calls[0] == "fmt -p alpha -p beta -p gamma -- --check", fmt_calls
        assert fmt_calls[1:] == [
            "fmt -p alpha -- --check -l",
            "fmt -p beta -- --check -l",
            "fmt -p gamma -- --check -l",
        ], fmt_calls


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        required=True,
        choices=("stage-timing-exit-status", "formatter-green-and-red"),
    )
    case = parser.parse_args().case
    if case == "stage-timing-exit-status":
        stage_timing_exit_status()
    else:
        formatter_green_and_red()
    print(f"{case}: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
