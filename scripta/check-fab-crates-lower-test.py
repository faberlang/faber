#!/usr/bin/env python3
"""Fixture tests for scripta/check-fab-crates-lower using a stub faber binary."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "scripta" / "check-fab-crates-lower"


def make_stub_faber(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)


def make_fab_crate(root: Path, name: str, *, with_manifest: bool = True) -> None:
    wrapper_dir = root / "crates" / f"{name}-fab"
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    native_dir = root / "native" / name
    native_dir.mkdir(parents=True, exist_ok=True)
    if with_manifest:
        (native_dir / "faber.toml").write_text(
            '[package]\nname = "demo"\nversion = "0.1.0"\n[build]\nkind = "lib"\n',
            encoding="utf-8",
        )


class CheckFabCratesLowerTest(unittest.TestCase):
    def test_all_crates_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fab_crate(root, "alpha")
            make_fab_crate(root, "beta")
            stub = root / "bin" / "faber"
            make_stub_faber(
                stub,
                """\
if [ "$1" != "check" ] || [ "$2" != "--lower" ] || [ -z "$3" ]; then
  echo "unexpected args: $*" >&2
  exit 9
fi
printf 'ok: %s\\n' "$3"
""",
            )
            res = subprocess.run(
                [sys.executable, str(CHECKER), "--faber", str(stub), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("ok    native/alpha", res.stdout)
            self.assertIn("ok    native/beta", res.stdout)
            self.assertIn("2 native crate(s) lowered cleanly", res.stdout)

    def test_reports_lowering_failure_and_continues_other_crates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fab_crate(root, "alpha")
            make_fab_crate(root, "beta")
            stub = root / "bin" / "faber"
            make_stub_faber(
                stub,
                """\
case "$3" in
  */native/alpha)
    echo "MIR lowering rejected alpha" >&2
    exit 1
    ;;
  *)
    printf 'ok: %s\\n' "$3"
    ;;
esac
""",
            )
            res = subprocess.run(
                [sys.executable, str(CHECKER), "--faber", str(stub), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("FAIL  native/alpha", res.stderr)
            self.assertIn("MIR lowering rejected alpha", res.stderr)
            self.assertIn("ok    native/beta", res.stdout)

    def test_missing_faber_binary_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fab_crate(root, "alpha")
            res = subprocess.run(
                [
                    sys.executable,
                    str(CHECKER),
                    "--faber",
                    str(root / "missing-faber"),
                    "--root",
                    str(root),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("not a file", res.stderr)

    def test_missing_faber_toml_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fab_crate(root, "broken", with_manifest=False)
            stub = root / "bin" / "faber"
            make_stub_faber(stub, "exit 0\n")
            res = subprocess.run(
                [sys.executable, str(CHECKER), "--faber", str(stub), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("missing native/broken/faber.toml", res.stderr)


if __name__ == "__main__":
    unittest.main()
