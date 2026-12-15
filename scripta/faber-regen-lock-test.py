#!/usr/bin/env python3
"""Fixture tests for the Cargo.lock freshness check in faber-regen-lock.

Covers both freshness legs: the cargo-free member-version comparison and
the `cargo metadata --locked` resolution leg whose absence let the 1.18
cycle's stale `runtime/llvm` lock pass a version-only check.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("faber-regen-lock")


def load_module():
    loader = importlib.machinery.SourceFileLoader(
        "faber_regen_lock", str(SCRIPT)
    )
    spec = importlib.util.spec_from_loader("faber_regen_lock", loader)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def write_workspace(root: Path, member_version: str, lock_version: str | None) -> None:
    (root / "member").mkdir(parents=True)
    (root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["member"]\n', encoding="utf-8"
    )
    (root / "member" / "Cargo.toml").write_text(
        f'[package]\nname = "member"\nversion = "{member_version}"\n',
        encoding="utf-8",
    )
    if lock_version is not None:
        (root / "Cargo.lock").write_text(
            "version = 3\n\n[[package]]\n"
            f'name = "member"\nversion = "{lock_version}"\n',
            encoding="utf-8",
        )


class CompletedStub:
    """Minimal CompletedProcess stand-in for the mocked cargo runs."""

    def __init__(self, returncode: int, stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = ""
        self.stderr = stderr


class FaberRegenLockTest(unittest.TestCase):
    def issues(self, member_version: str, lock_version: str | None) -> list[str]:
        module = load_module()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_workspace(root, member_version, lock_version)
            return module.check_fresh(root)

    def test_matching_lock_is_fresh(self) -> None:
        self.assertEqual(self.issues("1.2.3", "1.2.3"), [])

    def test_version_drift_is_stale(self) -> None:
        issues = self.issues("1.2.4", "1.2.3")
        self.assertEqual(len(issues), 1)
        self.assertIn("lock stale: member lock=1.2.3 manifest=1.2.4", issues[0])

    def test_missing_lock_is_reported(self) -> None:
        issues = self.issues("1.2.3", None)
        self.assertEqual(len(issues), 1)
        self.assertIn("no Cargo.lock", issues[0])

    # -- resolution leg (cargo metadata --locked) --------------------------

    def workspace(self, member_version: str = "1.2.3") -> Path:
        module = load_module()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        write_workspace(root, member_version, member_version)
        return module, root

    def test_resolve_locked_passes_when_cargo_resolves(self) -> None:
        module, root = self.workspace()
        module.subprocess_run = lambda *a, **k: CompletedStub(0)
        ok, detail = module.resolve_locked(root, "cargo")
        self.assertTrue(ok)
        self.assertEqual(detail, "")

    def test_resolve_locked_reports_the_cargo_refusal(self) -> None:
        module, root = self.workspace()
        refusal = (
            "error: cannot update the lock file /x/Cargo.lock because "
            "--locked was passed to prevent this"
        )
        module.subprocess_run = lambda *a, **k: CompletedStub(101, refusal)
        ok, detail = module.resolve_locked(root, "cargo")
        self.assertFalse(ok)
        self.assertIn("cannot update the lock file", detail)

    def test_check_fails_when_versions_match_but_resolution_refuses(self) -> None:
        # The 1.18 rusqlite shape: every member version matches, the lock
        # still cannot resolve. --check must fail.
        import sys

        module, root = self.workspace()
        original_run = module.subprocess_run
        module.subprocess_run = lambda *a, **k: CompletedStub(
            101,
            "error: cannot update the lock file ... --locked was passed",
        )
        try:
            code = module.main(["--check", "--root", str(root)])
        finally:
            module.subprocess_run = original_run
        self.assertEqual(code, 1)

    def test_check_passes_when_both_legs_pass(self) -> None:
        module, root = self.workspace()
        original_run = module.subprocess_run
        module.subprocess_run = lambda *a, **k: CompletedStub(0)
        try:
            code = module.main(["--check", "--root", str(root)])
        finally:
            module.subprocess_run = original_run
        self.assertEqual(code, 0)

    def test_regen_fails_when_post_update_resolution_refuses(self) -> None:
        module, root = self.workspace()
        original_run = module.subprocess_run

        def fake_run(cmd, **kwargs):
            if "update" in cmd:
                return CompletedStub(0)
            return CompletedStub(101, "error: cannot update the lock file")

        module.subprocess_run = fake_run
        try:
            code, message = module.regen(root, "cargo", offline=True)
        finally:
            module.subprocess_run = original_run
        self.assertEqual(code, 1)
        self.assertIn("does not resolve under --locked", message)


if __name__ == "__main__":
    unittest.main()
