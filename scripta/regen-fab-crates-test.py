#!/usr/bin/env python3
"""Fixture tests for scripta/regen-fab-crates using stub faber and rustfmt binaries."""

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


def make_fixture(root: Path) -> tuple[Path, Path]:
    for name, body in (
        ("alpha-fab", "// Generated library package crate root\npub fn alpha() {}\n"),
        ("beta-fab", "// Generated library package crate root\npub fn beta() {}\n"),
    ):
        fab_dir = root / "crates" / name / "fab"
        fab_dir.mkdir(parents=True, exist_ok=True)
        (fab_dir / "faber.toml").write_text('[build]\nkind = "lib"\n', encoding="utf-8")
        lib_rs = root / "crates" / name / "src" / "lib.rs"
        lib_rs.parent.mkdir(parents=True, exist_ok=True)
        lib_rs.write_text(body, encoding="utf-8")

    faber = root / "bin" / "faber"
    make_exec(
        faber,
        """\
if [ "$1" = "check" ] && [ "$2" = "--lower" ]; then
  [ "${FAIL_CHECK:-0}" = "0" ] || { echo "lower failed" >&2; exit 1; }
  exit 0
fi
if [ "$1" = "emit" ] && [ "$2" = "--target" ] && [ "$3" = "rust" ]; then
  [ "${FAIL_EMIT:-0}" = "0" ] || { echo "emit failed" >&2; exit 1; }
  case "$4" in
    */alpha-fab/fab) printf '%s\\n' "${ALPHA_OUT:-UNFORMATTED_ALPHA}" ;;
    */beta-fab/fab)  printf '%s\\n' "${BETA_OUT:-UNFORMATTED_BETA}" ;;
    *) exit 9 ;;
  esac
  exit 0
fi
exit 9
""",
    )

    rustfmt = root / "bin" / "rustfmt"
    make_exec(
        rustfmt,
        """\
[ "$1" = "--edition" ] && [ "$2" = "2024" ] || exit 9
[ "${FAIL_FMT:-0}" = "0" ] || { echo "fmt failed" >&2; exit 1; }
if grep -q '^UNFORMATTED_ALPHA$' "$3"; then
  printf '// Generated library package crate root\\npub fn alpha() {}\\n' > "$3"
elif grep -q '^UNFORMATTED_BETA$' "$3"; then
  printf '// Generated library package crate root\\npub fn beta() {}\\n' > "$3"
fi
""",
    )
    return faber, rustfmt


class RegenFabCratesTest(unittest.TestCase):
    def run_regen(
        self, root: Path, faber: Path, rustfmt: Path, *extra_args: str, env_overrides: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, **(env_overrides or {})}
        return subprocess.run(
            [
                sys.executable,
                str(REGEN),
                "--faber",
                str(faber),
                "--rustfmt",
                str(rustfmt),
                "--root",
                str(root),
                *extra_args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_check_passes_when_fresh_and_fails_when_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            faber, rustfmt = make_fixture(root)

            ok = self.run_regen(root, faber, rustfmt, "--check")
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("ok    crates/alpha-fab/src/lib.rs", ok.stdout)
            self.assertIn("ok    crates/beta-fab/src/lib.rs", ok.stdout)

            stale = self.run_regen(
                root,
                faber,
                rustfmt,
                "--check",
                env_overrides={"ALPHA_OUT": "pub fn drifted() {}"},
            )
            self.assertEqual(stale.returncode, 1)
            self.assertIn("generated Rust is stale", stale.stderr)
            self.assertIn("+pub fn drifted() {}", stale.stderr)
            # --check must not modify checked-in source.
            self.assertIn(
                "pub fn alpha()",
                (root / "crates" / "alpha-fab" / "src" / "lib.rs").read_text(encoding="utf-8"),
            )

    def test_write_mode_updates_selected_crate_and_preserves_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            faber, rustfmt = make_fixture(root)
            alpha_lib = root / "crates" / "alpha-fab" / "src" / "lib.rs"
            beta_lib = root / "crates" / "beta-fab" / "src" / "lib.rs"
            alpha_lib.write_text("stale\n", encoding="utf-8")
            beta_lib.write_text("stale\n", encoding="utf-8")

            updated = self.run_regen(root, faber, rustfmt, "alpha-fab")
            self.assertEqual(updated.returncode, 0, updated.stderr)
            self.assertIn("updated   crates/alpha-fab/src/lib.rs", updated.stdout)
            self.assertIn("pub fn alpha()", alpha_lib.read_text(encoding="utf-8"))
            self.assertEqual(beta_lib.read_text(encoding="utf-8"), "stale\n")

            failed = self.run_regen(
                root,
                faber,
                rustfmt,
                "alpha-fab",
                env_overrides={"FAIL_EMIT": "1"},
            )
            self.assertEqual(failed.returncode, 1)
            # Existing lib.rs must not be clobbered on failed emit.
            self.assertIn("pub fn alpha()", alpha_lib.read_text(encoding="utf-8"))

    def test_unknown_crate_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            faber, rustfmt = make_fixture(root)
            res = self.run_regen(root, faber, rustfmt, "no-such-fab")
            self.assertEqual(res.returncode, 2)
            self.assertIn("unknown *-fab crate", res.stderr)


if __name__ == "__main__":
    unittest.main()
