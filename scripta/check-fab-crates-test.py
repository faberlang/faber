#!/usr/bin/env python3
"""Fixture tests for scripta/check-fab-crates."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "scripta" / "check-fab-crates"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_valid_fixture(root: Path) -> None:
    """Create a minimal repository matching every check-fab-crates invariant."""
    write_text(
        root / "crates" / "faber-rt-core" / "Cargo.toml",
        """\
[package]
name = "faber-rt-core"
version = "0.1.0"
edition = "2024"

[dependencies]
""",
    )
    write_text(root / "crates" / "faber-rt-core" / "src" / "lib.rs", "pub struct Trap;\n")

    write_text(
        root / "crates" / "sample-fab" / "Cargo.toml",
        """\
[package]
name = "sample-fab"
version = "0.1.0"
edition = "2024"

[dependencies]
faber = { package = "faber-rt-core", path = "../faber-rt-core" }
""",
    )
    write_text(
        root / "crates" / "sample-fab" / "fab" / "faber.toml",
        """\
[package]
name = "sample_core"
version = "0.1.0"

[build]
kind = "lib"
targets = ["rust"]
""",
    )
    write_text(
        root / "crates" / "sample-fab" / "fab" / "src" / "leaf.fab",
        """\
// Comment mentioning: import rs "serde" serde
/* Block comment mentioning:
import rust "std" s
*/
@ public
function greeting() -> text {
    return "import python \\"math\\" m"
}
""",
    )
    write_text(
        root / "crates" / "sample-fab" / "fab" / "src" / "main_unit.fab",
        """\
import from "./leaf" let { greeting }

@ public
function hello() -> text {
    return greeting()
}
""",
    )
    write_text(
        root / "crates" / "sample-fab" / "src" / "lib.rs",
        """\
// Generated library package crate root — no paths.entry file.
// Package units live in nested modules below.
pub mod leaf {}
""",
    )

    write_text(
        root / "crates" / "sample-host" / "Cargo.toml",
        """\
[package]
name = "sample-host"
version = "0.1.0"
edition = "2024"

[dependencies]
sample-fab = { path = "../sample-fab" }
""",
    )
    write_text(root / "crates" / "sample-host" / "src" / "lib.rs", "")

    write_text(
        root / "scripta" / "export-public" / "manifest_rewrite.py",
        """\
PUBLIC_CRATES = frozenset({
    "faber-rt-core",
    "sample-fab",
    "sample-host",
})
""",
    )
    write_text(
        root / "scripta" / "export-public" / "paths.txt",
        """\
crates/faber-rt-core/
crates/sample-fab/
crates/sample-host/
""",
    )


def run_checker(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECKER), "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


class CheckFabCratesTest(unittest.TestCase):
    def test_valid_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            res = run_checker(root)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("1 *-fab crate(s) verified", res.stdout)

    def test_fab_crate_may_depend_on_another_fab_crate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "crates" / "upper-fab" / "Cargo.toml",
                """\
[package]
name = "upper-fab"
version = "0.1.0"
edition = "2024"

[dependencies]
faber = { package = "faber-rt-core", path = "../faber-rt-core" }
sample-fab = { path = "../sample-fab" }
""",
            )
            write_text(
                root / "crates" / "upper-fab" / "fab" / "faber.toml",
                '[package]\nname = "upper"\nversion = "0.1.0"\n[build]\nkind = "lib"\n',
            )
            write_text(
                root / "crates" / "upper-fab" / "fab" / "src" / "lib.fab",
                "@ public\nfunction ok() -> bool { return true }\n",
            )
            write_text(
                root / "crates" / "upper-fab" / "src" / "lib.rs",
                "// Generated library package crate root\npub mod lib {}\n",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("2 *-fab crate(s) verified", res.stdout)

    def test_rejects_rt_core_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "crates" / "faber-rt-core" / "Cargo.toml",
                """\
[package]
name = "faber-rt-core"
version = "0.1.0"
edition = "2024"

[dependencies]
serde = "1"
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("crates/faber-rt-core/Cargo.toml", res.stderr)
            self.assertIn("serde", res.stderr)

    def test_rejects_fab_crate_dep_on_non_fab_workspace_crate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "crates" / "sample-fab" / "Cargo.toml",
                """\
[package]
name = "sample-fab"
version = "0.1.0"
edition = "2024"

[dependencies]
faber = { package = "faber-rt-core", path = "../faber-rt-core" }
sample-host = { path = "../sample-host" }
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("neither faber-rt-core nor a crates/*-fab crate", res.stderr)

    def test_rejects_fab_crate_external_version_and_build_deps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "crates" / "sample-fab" / "Cargo.toml",
                """\
[package]
name = "sample-fab"
version = "0.1.0"
edition = "2024"

[dependencies]
faber = { package = "faber-rt-core", path = "../faber-rt-core" }
serde = "1"

[build-dependencies]
cc = "1"
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("serde", res.stderr)
            self.assertIn("build-dependencies", res.stderr)

    def test_rejects_target_native_imports_en_and_la(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "crates" / "sample-fab" / "fab" / "src" / "bad.fab",
                """\
import rs "std::collections" col
importa python "math" m
importa python «math» m
import python `math` m
importa ex "./leaf" sit { greeting }
import from «./leaf» let { greeting }
importa ex `./leaf` sit { greeting }
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("target-native import `rs`", res.stderr)
            self.assertIn("bad.fab:2: target-native import `python`", res.stderr)
            self.assertIn("bad.fab:3: target-native import `python`", res.stderr)
            self.assertIn("bad.fab:4: target-native import `python`", res.stderr)
            self.assertNotIn("`ex`", res.stderr)
            self.assertNotIn("`from`", res.stderr)

    def test_rejects_missing_generated_header_and_wrong_build_kind(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "crates" / "sample-fab" / "src" / "lib.rs",
                "// Handwritten Rust pretending to be generated\npub fn nope() {}\n",
            )
            write_text(
                root / "crates" / "sample-fab" / "fab" / "faber.toml",
                '[package]\nname = "sample_core"\nversion = "0.1.0"\n[build]\nkind = "bin"\n',
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("first non-empty line must start with", res.stderr)
            self.assertIn("[build].kind must be 'lib'", res.stderr)

    def test_rejects_public_export_missing_crate_or_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "scripta" / "export-public" / "manifest_rewrite.py",
                """\
PUBLIC_CRATES = frozenset({
    "faber-rt-core",
    "sample-host",
})
""",
            )
            write_text(
                root / "scripta" / "export-public" / "paths.txt",
                """\
crates/faber-rt-core/
crates/sample-host/
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("missing from PUBLIC_CRATES", res.stderr)
            self.assertIn("not kept by paths.txt", res.stderr)


if __name__ == "__main__":
    unittest.main()
