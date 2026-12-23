#!/usr/bin/env python3
"""Fixture tests for scripta/regen-fab-crates using a stub faber binary."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGEN = ROOT / "scripta" / "regen-fab-crates"


def make_exec(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)


def make_fixture(root: Path) -> Path:
    for name in ("alpha", "beta"):
        (root / "crates" / f"{name}-fab").mkdir(parents=True, exist_ok=True)
        native_dir = root / "native" / name
        native_dir.mkdir(parents=True, exist_ok=True)
        (native_dir / "faber.toml").write_text('[build]\nkind = "lib"\n', encoding="utf-8")

    faber = root / "bin" / "faber"
    make_exec(
        faber,
        """\
if [ "$1" = "check" ] && [ "$2" = "--lower" ]; then
  [ "${FAIL_CHECK:-0}" = "0" ] || { echo "lower failed" >&2; exit 1; }
  exit 0
fi
if [ "$1" = "emit" ] && [ "$2" = "--target" ] && [ "$3" = "rust" ] && [ "$4" = "--library" ]; then
  [ "${FAIL_EMIT:-0}" = "0" ] || { echo "emit failed" >&2; exit 1; }
  case "$5" in
    */native/alpha) printf '%s\\n' "${ALPHA_OUT:-pub fn alpha() {}}" ;;
    */native/beta)  printf '%s\\n' "${BETA_OUT:-pub fn beta() {}}" ;;
    *) exit 9 ;;
  esac
  exit 0
fi
exit 9
""",
    )
    return faber


class RegenFabCratesTest(unittest.TestCase):
    def run_regen(
        self,
        root: Path,
        faber: Path,
        out_dir: Path,
        *extra_args: str,
        env_overrides: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, **(env_overrides or {})}
        return subprocess.run(
            [
                sys.executable,
                str(REGEN),
                "--faber",
                str(faber),
                "--out",
                str(out_dir),
                "--root",
                str(root),
                *extra_args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_write_and_check_via_generate_native(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            faber = make_fixture(root)
            out_dir = root / "out"

            gen = self.run_regen(root, faber, out_dir)
            self.assertEqual(gen.returncode, 0, gen.stderr)
            self.assertEqual((out_dir / "alpha.rs").read_text(encoding="utf-8"), "pub fn alpha() {}\n")
            self.assertEqual((out_dir / "beta.rs").read_text(encoding="utf-8"), "pub fn beta() {}\n")
            # Zero checked-in .rs files written under crates/*-fab or native/.
            self.assertEqual(list((root / "crates").rglob("*.rs")), [])
            self.assertEqual(list((root / "native").rglob("*.rs")), [])

            ok = self.run_regen(root, faber, out_dir, "--check")
            self.assertEqual(ok.returncode, 0, ok.stderr)

            stale = self.run_regen(
                root,
                faber,
                out_dir,
                "--check",
                env_overrides={"ALPHA_OUT": "pub fn drifted() {}"},
            )
            self.assertEqual(stale.returncode, 1)
            self.assertIn("drifted", stale.stdout)
            self.assertEqual((out_dir / "alpha.rs").read_text(encoding="utf-8"), "pub fn alpha() {}\n")

    def test_accepts_fab_suffix_and_preserves_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            faber = make_fixture(root)
            out_dir = root / "out"
            alpha_rs = out_dir / "alpha.rs"
            beta_rs = out_dir / "beta.rs"
            out_dir.mkdir(parents=True, exist_ok=True)
            alpha_rs.write_text("stale\n", encoding="utf-8")
            beta_rs.write_text("stale\n", encoding="utf-8")

            updated = self.run_regen(root, faber, out_dir, "alpha-fab")
            self.assertEqual(updated.returncode, 0, updated.stderr)
            self.assertEqual(alpha_rs.read_text(encoding="utf-8"), "pub fn alpha() {}\n")
            self.assertEqual(beta_rs.read_text(encoding="utf-8"), "stale\n")

            failed = self.run_regen(
                root,
                faber,
                out_dir,
                "alpha",
                env_overrides={"FAIL_EMIT": "1"},
            )
            self.assertEqual(failed.returncode, 1)
            self.assertEqual(alpha_rs.read_text(encoding="utf-8"), "pub fn alpha() {}\n")

    def test_unknown_crate_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            faber = make_fixture(root)
            res = self.run_regen(root, faber, root / "out", "no-such-fab")
            self.assertEqual(res.returncode, 2)
            self.assertIn("unknown native crate", res.stderr)


if __name__ == "__main__":
    unittest.main()
