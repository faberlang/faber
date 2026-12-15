#!/usr/bin/env python3
"""Fixture tests for radix/scripta/regen-lock.

Proves D4 of component-release-streamline Stage 3: --check verifies lock
freshness without writing (and without invoking cargo); regen runs the cargo
update step through a mocked invocation (never a real workspace lock update,
never a test suite). The stale-lock negative covers F2.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("regen-lock")


def load_module():
    loader = importlib.machinery.SourceFileLoader("radix_regen_lock", str(SCRIPT))
    spec = importlib.util.spec_from_loader("radix_regen_lock", loader)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    loader.exec_module(module)
    return module


def write_crate(root: Path, rel: str, name: str, version: str) -> None:
    toml = root / rel / "Cargo.toml"
    toml.parent.mkdir(parents=True, exist_ok=True)
    toml.write_text(
        f'[package]\nname = "{name}"\nversion = "{version}"\nedition = "2021"\n',
        encoding="utf-8",
    )


def write_lock(root: Path, versions: dict[str, str]) -> None:
    parts = ["version = 4", ""]
    for name, version in sorted(versions.items()):
        parts += ["[[package]]", f'name = "{name}"', f'version = "{version}"', ""]
    (root / "Cargo.lock").write_text("\n".join(parts), encoding="utf-8")


def build_fixture(root: Path, *, stale: bool = False) -> None:
    (root / "Cargo.toml").write_text(
        '[workspace]\nmembers = [\n'
        '    "crates/radix-hygiene",\n'
        '    "crates/radix-a",\n'
        '    "crates/radix-b",\n'
        ']\nresolver = "2"\n',
        encoding="utf-8",
    )
    write_crate(root, "crates/radix-a", "radix-a", "0.79.0")
    write_crate(root, "crates/radix-b", "radix-b", "0.79.0")
    write_crate(root, "crates/radix-hygiene", "radix-hygiene", "0.1.0")
    if stale:
        write_lock(root, {"radix-a": "0.78.0", "radix-b": "0.79.0",
                          "radix-hygiene": "0.1.0"})
    else:
        write_lock(root, {"radix-a": "0.79.0", "radix-b": "0.79.0",
                          "radix-hygiene": "0.1.0"})


class RegenLockTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.module = load_module()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_script(self, *argv: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), *argv],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_check_passes_on_fresh_lock(self) -> None:
        build_fixture(self.root)
        res = self.run_script("--check")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("fresh", res.stdout)

    def test_check_fails_on_stale_lock_naming_crate(self) -> None:
        build_fixture(self.root, stale=True)
        res = self.run_script("--check")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("radix-a", res.stderr)
        self.assertIn("0.78.0", res.stderr)

    def test_check_fails_on_missing_lock_entry(self) -> None:
        build_fixture(self.root)
        write_lock(self.root, {"radix-b": "0.79.0", "radix-hygiene": "0.1.0"})
        res = self.run_script("--check")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("radix-a", res.stderr)

    def test_check_fails_when_lock_missing(self) -> None:
        build_fixture(self.root)
        (self.root / "Cargo.lock").unlink()
        res = self.run_script("--check")
        self.assertNotEqual(res.returncode, 0)

    def test_check_never_writes(self) -> None:
        build_fixture(self.root, stale=True)
        before = (self.root / "Cargo.lock").read_text(encoding="utf-8")
        self.run_script("--check")
        after = (self.root / "Cargo.lock").read_text(encoding="utf-8")
        self.assertEqual(before, after)

    def test_regen_runs_cargo_offline_and_verifies(self) -> None:
        build_fixture(self.root, stale=True)
        calls: list[list[str]] = []

        def fake_cargo(argv: list[str], **kwargs) -> object:
            calls.append(argv)
            # simulate cargo update fixing the stale member entry
            write_lock(self.root, {"radix-a": "0.79.0", "radix-b": "0.79.0",
                                   "radix-hygiene": "0.1.0"})
            return subprocess.CompletedProcess(argv, 0, "", "")

        self.module.subprocess_run = fake_cargo
        code, message = self.module.regen(self.root, "cargo", offline=True)
        self.assertEqual(code, 0, message)
        self.assertEqual(calls, [["cargo", "update", "--offline"]])
        self.assertIn("fresh", message)

    def test_regen_reports_stale_after_update(self) -> None:
        build_fixture(self.root, stale=True)

        def fake_cargo(argv: list[str], **kwargs) -> object:
            return subprocess.CompletedProcess(argv, 0, "", "")

        self.module.subprocess_run = fake_cargo
        code, message = self.module.regen(self.root, "cargo", offline=True)
        self.assertEqual(code, 1)
        self.assertIn("radix-a", message)

    def test_regen_reports_cargo_failure(self) -> None:
        build_fixture(self.root, stale=True)

        def fake_cargo(argv: list[str], **kwargs) -> object:
            return subprocess.CompletedProcess(argv, 1, "", "index error")

        self.module.subprocess_run = fake_cargo
        code, message = self.module.regen(self.root, "cargo", offline=True)
        self.assertEqual(code, 1)
        self.assertIn("cargo update failed", message)

    def test_online_omits_offline_flag(self) -> None:
        build_fixture(self.root)
        calls: list[list[str]] = []

        def fake_cargo(argv: list[str], **kwargs) -> object:
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 0, "", "")

        self.module.subprocess_run = fake_cargo
        code, _ = self.module.regen(self.root, "cargo", offline=False)
        self.assertEqual(code, 0)
        self.assertEqual(calls, [["cargo", "update"]])

    def test_usage_error_on_non_workspace_root(self) -> None:
        res = self.run_script("--check", "--root", str(self.tmp.name))
        self.assertEqual(res.returncode, 2)


if __name__ == "__main__":
    unittest.main()
