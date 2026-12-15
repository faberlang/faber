#!/usr/bin/env python3
"""Verify the pre-commit hook rejects fmt drift and accepts clean Rust.

Untracked .rs files are work-in-progress: drift confined to them must not
block a commit of other content, while staging the file brings it back under
the gate.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DIRTY_LIB = "pub fn answer()->i32{42}\n"
CLEAN_LIB = "pub fn answer() -> i32 {\n    42\n}\n"
DIRTY_BIN = "fn main()->u8{7}\n"
UNTRACKED_NOTE = "drift only in untracked files"
DRIFT_MESSAGE = "workspace member(s) above have fmt drift"


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def make_fixture(parent: Path, name: str, rust_source: str) -> Path:
    root = parent / name
    (root / ".githooks").mkdir(parents=True)
    (root / "scripta").mkdir()
    (root / "crates" / "fmt-fixture" / "src").mkdir(parents=True)
    shutil.copy2(ROOT / ".githooks" / "pre-commit", root / ".githooks" / "pre-commit")
    shutil.copy2(ROOT / "scripta" / "check-format", root / "scripta" / "check-format")
    (root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/fmt-fixture"]\nresolver = "2"\n',
        encoding="utf-8",
    )
    (root / "crates" / "fmt-fixture" / "Cargo.toml").write_text(
        '[package]\nname = "fmt-fixture"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    (root / "crates" / "fmt-fixture" / "src" / "lib.rs").write_text(
        rust_source, encoding="utf-8"
    )

    git(root, "init", "-q")
    git(root, "config", "core.hooksPath", ".githooks")
    git(root, "config", "user.name", "Formatting Gate Test")
    git(root, "config", "user.email", "fmt-gate@example.invalid")
    git(root, "config", "commit.gpgsign", "false")
    git(root, "add", "-A")
    return root


def write_untracked_bin(root: Path) -> None:
    bin_dir = root / "crates" / "fmt-fixture" / "src" / "bin"
    bin_dir.mkdir()
    (bin_dir / "wip.rs").write_text(DIRTY_BIN, encoding="utf-8")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pre-commit-fmt-") as tmp:
        parent = Path(tmp)

        dirty = make_fixture(parent, "dirty", DIRTY_LIB)
        rejected = git(dirty, "commit", "-m", "check formatting", check=False)
        if rejected.returncode == 0:
            raise AssertionError("pre-commit hook accepted deliberately misformatted Rust")
        if DRIFT_MESSAGE not in rejected.stdout:
            raise AssertionError(f"commit failed for an unexpected reason:\n{rejected.stdout}")
        print("ok: misformatted Rust blocked the commit")

        clean = make_fixture(parent, "clean", CLEAN_LIB)
        accepted = git(clean, "commit", "-m", "check formatting", check=False)
        if accepted.returncode != 0:
            raise AssertionError(f"pre-commit hook rejected formatted Rust:\n{accepted.stdout}")
        print("ok: formatted Rust committed successfully")

        untracked = make_fixture(parent, "untracked", CLEAN_LIB)
        write_untracked_bin(untracked)
        accepted = git(untracked, "commit", "-m", "check formatting", check=False)
        if accepted.returncode != 0:
            raise AssertionError(
                "pre-commit hook let an untracked file block an unrelated commit:"
                f"\n{accepted.stdout}"
            )
        if UNTRACKED_NOTE not in accepted.stdout:
            raise AssertionError(
                f"commit passed without reporting the untracked drift:\n{accepted.stdout}"
            )
        print("ok: unformatted untracked Rust did not block the commit")

        staged = make_fixture(parent, "staged", CLEAN_LIB)
        write_untracked_bin(staged)
        git(staged, "add", "crates/fmt-fixture/src/bin/wip.rs")
        rejected = git(staged, "commit", "-m", "check formatting", check=False)
        if rejected.returncode == 0:
            raise AssertionError("pre-commit hook accepted staged misformatted Rust")
        if DRIFT_MESSAGE not in rejected.stdout:
            raise AssertionError(f"commit failed for an unexpected reason:\n{rejected.stdout}")
        print("ok: staging the unformatted file brought it back under the gate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
