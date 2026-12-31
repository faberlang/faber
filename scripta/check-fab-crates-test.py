#!/usr/bin/env python3
"""Fixture tests for scripta/check-fab-crates."""

from __future__ import annotations

import os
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


def rt_dep_path(root: Path, crate_name: str) -> str:
    rt_dir = root / "emitters-rs" / "rust" / "runtime" / "rust"
    crate_dir = root / "crates" / f"{crate_name}-fab"
    return Path(os.path.relpath(rt_dir, crate_dir)).as_posix()


def write_wrapper_crate(root: Path, name: str, *, extra_deps: str = "") -> None:
    """Create a valid `crates/<name>-fab` wrapper paired with `native/<name>`."""
    rt_path = rt_dep_path(root, name)
    write_text(
        root / "crates" / f"{name}-fab" / "Cargo.toml",
        f"""\
[package]
name = "{name}-fab"
version = "0.1.0"
edition = "2024"

[dependencies]
faber = {{ package = "faber-rt-rust", path = "{rt_path}", default-features = false }}
{extra_deps}""",
    )
    write_text(
        root / "crates" / f"{name}-fab" / "build.rs",
        "fn main() {}\n",
    )
    write_text(
        root / "crates" / f"{name}-fab" / "src" / "lib.rs",
        'include!(concat!(env!("OUT_DIR"), "/generated.rs"));\n',
    )
    write_text(
        root / "native" / name / "faber.toml",
        f"""\
[package]
name = "{name}_core"
version = "0.1.0"

[build]
kind = "lib"
targets = ["rust"]
""",
    )
    write_text(
        root / "native" / name / "src" / "lib.fab",
        """\
@ public
function ok() -> bool {
    return true
}
""",
    )


def build_valid_fixture(root: Path) -> None:
    """Create a minimal repository matching every check-fab-crates invariant."""
    write_text(
        root / "emitters-rs" / "rust" / "runtime" / "rust" / "Cargo.toml",
        """\
[package]
name = "faber-rt-rust"
version = "0.1.0"
edition = "2024"

[features]
default = ["leaf"]
leaf = []
""",
    )
    write_text(
        root / "emitters-rs" / "rust" / "runtime" / "rust" / "src" / "lib.rs",
        "pub trait FaberZero {}\n",
    )

    write_wrapper_crate(root, "sample")
    write_text(
        root / "native" / "sample" / "src" / "leaf.fab",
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
        root / "native" / "sample" / "src" / "main_unit.fab",
        """\
import from "./leaf" let { greeting }

@ public
function hello() -> text {
    return greeting()
}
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
    "sample-fab",
    "sample-host",
})
""",
    )
    write_text(
        root / "scripta" / "export-public" / "paths.txt",
        """\
crates/sample-fab/
crates/sample-host/
native/sample/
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
            write_wrapper_crate(
                root,
                "upper",
                extra_deps='sample-fab = { path = "../sample-fab" }\n',
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("2 *-fab crate(s) verified", res.stdout)

    def test_rejects_retired_faber_rt_core(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "crates" / "faber-rt-core" / "Cargo.toml",
                '[package]\nname = "faber-rt-core"\nversion = "0.1.0"\n',
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("crates/faber-rt-core: retired crate must not exist", res.stderr)

    def test_rejects_legacy_fab_dir_inside_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "crates" / "sample-fab" / "fab" / "faber.toml",
                '[build]\nkind = "lib"\n',
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("legacy Faber source directory must move to native/sample/", res.stderr)

    def test_rejects_faber_rt_rust_default_features_or_leaf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            rt_path = rt_dep_path(root, "sample")
            write_text(
                root / "crates" / "sample-fab" / "Cargo.toml",
                f"""\
[package]
name = "sample-fab"
version = "0.1.0"
edition = "2024"

[dependencies]
faber = {{ package = "faber-rt-rust", path = "{rt_path}", features = ["leaf"] }}
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("default-features = false", res.stderr)
            self.assertIn("'leaf' feature", res.stderr)

    def test_rejects_fab_crate_dep_on_non_fab_workspace_crate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            rt_path = rt_dep_path(root, "sample")
            write_text(
                root / "crates" / "sample-fab" / "Cargo.toml",
                f"""\
[package]
name = "sample-fab"
version = "0.1.0"
edition = "2024"

[dependencies]
faber = {{ package = "faber-rt-rust", path = "{rt_path}", default-features = false }}
sample-host = {{ path = "../sample-host" }}
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("neither faber-rt-rust nor a crates/*-fab crate", res.stderr)

    def test_rejects_fab_crate_external_version_and_build_deps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            rt_path = rt_dep_path(root, "sample")
            write_text(
                root / "crates" / "sample-fab" / "Cargo.toml",
                f"""\
[package]
name = "sample-fab"
version = "0.1.0"
edition = "2024"

[dependencies]
faber = {{ package = "faber-rt-rust", path = "{rt_path}", default-features = false }}
serde = "1"

[build-dependencies]
cc = "1"
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("serde", res.stderr)
            self.assertIn("build-dependencies", res.stderr)

    def test_rejects_checked_in_generated_rust_and_missing_build_rs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            (root / "crates" / "sample-fab" / "build.rs").unlink()
            write_text(
                root / "crates" / "sample-fab" / "src" / "lib.rs",
                "// Generated library package crate root\npub fn stale() {}\n",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("build.rs: missing Stage-0 wrapper build script", res.stderr)
            self.assertIn("checked-in generated Rust header", res.stderr)
            self.assertIn("OUT_DIR/generated.rs", res.stderr)

    def test_rejects_checked_in_rs_under_native(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "native" / "sample" / "src" / "leak.rs",
                "pub fn nope() {}\n",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("native/sample/src/leak.rs: checked-in .rs file is forbidden", res.stderr)

    def test_rejects_target_native_imports_en_and_la(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "native" / "sample" / "src" / "bad.fab",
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

    def test_rejects_wrong_build_kind(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "native" / "sample" / "faber.toml",
                '[package]\nname = "sample_core"\nversion = "0.1.0"\n[build]\nkind = "bin"\n',
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("[build].kind must be 'lib'", res.stderr)

    def test_rejects_public_export_missing_crate_or_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            write_text(
                root / "scripta" / "export-public" / "manifest_rewrite.py",
                """\
PUBLIC_CRATES = frozenset({
    "sample-host",
})
""",
            )
            write_text(
                root / "scripta" / "export-public" / "paths.txt",
                """\
crates/sample-host/
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 1)
            self.assertIn("missing from PUBLIC_CRATES", res.stderr)
            self.assertIn("crates/sample-fab/build.rs", res.stderr)
            self.assertIn("native/sample/faber.toml", res.stderr)

    def test_accepts_faber_rt_rust_base_runtime_dep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_valid_fixture(root)
            rt_base = root / "emitters-rs" / "rust" / "runtime" / "rust-base"
            write_text(
                rt_base / "Cargo.toml",
                '[package]\nname = "faber-rt-rust-base"\nversion = "0.1.0"\nedition = "2024"\n',
            )
            rt_base_path = rt_dep_path(root, "sample").replace("runtime/rust", "runtime/rust-base")
            write_text(
                root / "crates" / "sample-fab" / "Cargo.toml",
                f"""\
[package]
name = "sample-fab"
version = "0.1.0"
edition = "2024"

[dependencies]
faber = {{ package = "faber-rt-rust-base", path = "{rt_base_path}" }}
""",
            )
            res = run_checker(root)
            self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
