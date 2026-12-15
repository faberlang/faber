#!/usr/bin/env python3
"""Fixture tests for scripta/check-lock-resolution (run by check-static-gates).

Builds small real git repos with real (cargo-generated) lockfiles and proves:
  - a resolving tracked lock passes;
  - a stale lock (dependency edge removed, the 1.18 rusqlite failure shape)
    fails by name with exit 1;
  - an orphaned lock with no Cargo.toml beside it fails;
  - a tree with no tracked lock at all fails (fail-closed, not vacuous).
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-lock-resolution"


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(GATE), "--root", str(root)],
        capture_output=True, text=True, check=False,
    )


def git_env() -> dict[str, str]:
    return {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}


class CheckLockResolution(unittest.TestCase):
    def repo(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "nested").mkdir()
        (root / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["nested"]\nresolver = "2"\n', encoding="utf-8"
        )
        (root / "nested" / "src").mkdir()
        (root / "nested" / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
        (root / "nested" / "Cargo.toml").write_text(
            '[package]\nname = "nested"\nversion = "0.1.0"\nedition = "2021"\n\n'
            "[dependencies]\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=git_env())
        # Real resolution: cargo writes the root lockfile from the manifests.
        res = subprocess.run(
            ["cargo", "generate-lockfile", "--offline"],
            cwd=root, check=False, capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        # A second, nested standalone workspace with its own tracked lock.
        nested = root / "runtime" / "rust"
        nested.mkdir(parents=True)
        (nested / "src").mkdir()
        (nested / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
        (nested / "Cargo.toml").write_text(
            '[package]\nname = "runtime-rust"\nversion = "0.1.0"\nedition = "2021"\n\n'
            "[workspace]\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["cargo", "generate-lockfile", "--offline"],
            cwd=nested, check=False, capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        subprocess.run(["git", "add", "-A"], cwd=root, check=True, env=git_env())
        return root

    def test_resolving_locks_pass(self):
        root = self.repo()
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("2 tracked Cargo.lock root(s) resolve under --locked", result.stdout)

    def test_relative_root_resolves_against_the_caller_not_the_child(self):
        # A relative --root must resolve once, against the caller's cwd.
        # Resolved twice (parent cwd for the gate, child cwd for cargo) the
        # manifest path doubles up and cargo misses a perfectly valid root.
        root = self.repo()
        result = subprocess.run(
            [sys.executable, str(GATE), "--root", root.name],
            cwd=os.path.dirname(str(root)),
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("resolve under --locked", result.stdout)

    def test_stale_root_lock_from_new_dependency_fails_by_name(self):
        # The 1.18 failure shape: member versions still match, but a manifest
        # gained a dependency the lock does not carry.
        root = self.repo()
        (root / "nested" / "Cargo.toml").write_text(
            '[package]\nname = "nested"\nversion = "0.1.0"\nedition = "2021"\n\n'
            "[dependencies]\nanyhow = \"1\"\n",
            encoding="utf-8",
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Cargo.lock", result.stderr)
        self.assertIn("cannot update the lock file", result.stderr)
        self.assertIn("FAIL", result.stderr)

    def test_stale_nested_lock_fails_by_name(self):
        root = self.repo()
        nested = root / "runtime" / "rust"
        (nested / "Cargo.toml").write_text(
            '[package]\nname = "runtime-rust"\nversion = "0.1.0"\nedition = "2021"\n\n'
            "[workspace]\n\n[dependencies]\nanyhow = \"1\"\n",
            encoding="utf-8",
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("runtime/rust/Cargo.lock", result.stderr)
        self.assertIn("cannot update the lock file", result.stderr)
        self.assertIn("FAIL", result.stderr)

    def test_renamed_member_stales_the_root_lock(self):
        root = self.repo()
        (root / "nested" / "Cargo.toml").write_text(
            '[package]\nname = "other"\nversion = "0.1.0"\nedition = "2021"\n\n'
            "[dependencies]\n",
            encoding="utf-8",
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Cargo.lock", result.stderr)

    def test_orphaned_lock_without_manifest_fails(self):
        root = self.repo()
        (root / "runtime" / "rust" / "Cargo.toml").unlink()
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("no Cargo.toml beside the tracked lock", result.stderr)
        self.assertIn("runtime/rust/Cargo.lock", result.stderr)

    def test_tree_with_no_tracked_lock_fails(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "Cargo.toml").write_text(
            '[workspace]\nmembers = []\n', encoding="utf-8"
        )
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=git_env())
        result = run(root)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("no tracked Cargo.lock", result.stderr)


if __name__ == "__main__":
    unittest.main()
