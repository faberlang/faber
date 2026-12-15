#!/usr/bin/env python3
"""Fixture tests for radix/scripta/bump-version.

Proves D3 of component-release-streamline Stage 3: the script bumps every
release-aligned crate in one pass with crates/radix-hygiene excluded;
--check verifies alignment without writing.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("bump-version")


def load_module():
    loader = importlib.machinery.SourceFileLoader("radix_bump_version", str(SCRIPT))
    spec = importlib.util.spec_from_loader("radix_bump_version", loader)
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
        f'[package]\nname = "{name}"\nversion = "{version}"\nedition = "2021"\n\n'
        f'[dependencies]\nradix = {{ path = "../radix", version = "{version}" }}\n',
        encoding="utf-8",
    )


def build_fixture(root: Path) -> None:
    """A radix-shaped workspace: aligned crates a/b/c + radix-hygiene."""
    (root / "Cargo.toml").write_text(
        '[workspace]\nmembers = [\n'
        '    "crates/radix-hygiene",\n'
        '    "crates/radix-a",\n'
        '    "crates/radix-b",\n'
        '    "crates/radix-c",\n'
        ']\nresolver = "2"\n',
        encoding="utf-8",
    )
    write_crate(root, "crates/radix-a", "radix-a", "0.79.0")
    write_crate(root, "crates/radix-b", "radix-b", "0.79.0")
    write_crate(root, "crates/radix-c", "radix-c", "0.79.0")
    write_crate(root, "crates/radix-hygiene", "radix-hygiene", "0.1.0")


class BumpVersionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        build_fixture(self.root)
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

    def read_version(self, rel: str) -> str:
        return self.module.read_package(self.root / rel / "Cargo.toml")[1]

    def test_check_aligned_before_bump(self) -> None:
        res = self.run_script("--check")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_check_target_mismatch_fails(self) -> None:
        res = self.run_script("--check", "0.80.0")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("0.79.0", res.stderr)

    def test_bump_updates_all_aligned_and_keeps_exclusion(self) -> None:
        res = self.run_script("0.80.0")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        for name in ("radix-a", "radix-b", "radix-c"):
            self.assertEqual(self.read_version(f"crates/{name}"), "0.80.0")
        # exclusion stays at 0.1.0
        self.assertEqual(self.read_version("crates/radix-hygiene"), "0.1.0")
        # dependency version references are NOT rewritten (only [package])
        dep_line = (self.root / "crates/radix-a/Cargo.toml").read_text(encoding="utf-8")
        self.assertIn('version = "0.79.0" }', dep_line)

    def test_check_after_bump(self) -> None:
        self.assertEqual(self.run_script("0.80.0").returncode, 0)
        res = self.run_script("--check", "0.80.0")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        # old-target check now fails
        self.assertNotEqual(self.run_script("--check", "0.79.0").returncode, 0)

    def test_check_detects_stray_misaligned_crate(self) -> None:
        write_crate(self.root, "crates/radix-b", "radix-b", "0.78.0")
        res = self.run_script("--check")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("radix-b", res.stderr)

    def test_check_detects_aligned_exclusion(self) -> None:
        write_crate(self.root, "crates/radix-hygiene", "radix-hygiene", "0.79.0")
        res = self.run_script("--check")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("radix-hygiene", res.stderr)

    def test_bump_requires_semver(self) -> None:
        res = self.run_script("not-a-version")
        self.assertEqual(res.returncode, 2)

    def test_bump_requires_version_argument(self) -> None:
        res = self.run_script()
        self.assertEqual(res.returncode, 2)

    def test_check_dry_run_does_not_write(self) -> None:
        before = (self.root / "crates/radix-a/Cargo.toml").read_text(encoding="utf-8")
        self.assertEqual(self.run_script("--check").returncode, 0)
        after = (self.root / "crates/radix-a/Cargo.toml").read_text(encoding="utf-8")
        self.assertEqual(before, after)

    def test_bump_accepts_prerelease_version(self) -> None:
        res = self.run_script("0.80.0-rc.1")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertEqual(self.read_version("crates/radix-a"), "0.80.0-rc.1")


if __name__ == "__main__":
    unittest.main()
