#!/usr/bin/env python3
"""Regression tests for workspace rulings and crate-local lint debt."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

CHECK = Path(__file__).resolve().parent / "check-workspace-lint-allows"


def run(
    contents: str,
    baseline: str = "",
    *,
    manifest: str = "crates/example/Cargo.toml",
) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        target = root / manifest
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")
        baseline_path = root / "scripta/check-workspace-lint-allows-baseline.txt"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(baseline, encoding="utf-8")
        return subprocess.run(
            ["python3", str(CHECK), "--root", str(root), manifest],
            text=True,
            capture_output=True,
        )


def test_untracked_manifest_is_not_scanned() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "Cargo.toml").write_text(
            '[package]\nname = "fixture"\n', encoding="utf-8"
        )
        baseline = root / "scripta/check-workspace-lint-allows-baseline.txt"
        baseline.parent.mkdir(parents=True, exist_ok=True)
        baseline.write_text("", encoding="utf-8")
        hidden = root / "vendor/hidden/Cargo.toml"
        hidden.parent.mkdir(parents=True)
        hidden.write_text(
            '[workspace.lints.clippy]\nfoo = "allow"\n', encoding="utf-8"
        )
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "add",
                "Cargo.toml",
                str(baseline.relative_to(root)),
            ],
            check=True,
        )
        result = subprocess.run(
            ["python3", str(CHECK), "--root", str(root)],
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr

        baseline.write_text("vendor/removed/Cargo.toml stale_lint\\n", encoding="utf-8")
        stale = subprocess.run(
            ["python3", str(CHECK), "--root", str(root)],
            text=True,
            capture_output=True,
        )
        assert stale.returncode != 0 and "stale" in stale.stderr, stale.stderr


def main() -> int:
    workspace_missing = run(
        '[workspace.lints.clippy]\nfoo = "allow"\n', manifest="Cargo.toml"
    )
    assert workspace_missing.returncode != 0, "undocumented workspace allow unexpectedly passed"
    assert "foo" in workspace_missing.stderr and "Cargo.toml" in workspace_missing.stderr, workspace_missing.stderr

    workspace_cited = run(
        '[workspace.lints.clippy]\n# Operator ruling 2026-11-02: approved.\nfoo = "allow"\n',
        manifest="Cargo.toml",
    )
    assert workspace_cited.returncode == 0, workspace_cited.stderr

    baseline_pass = run(
        '[lints.clippy]\nfoo = "allow"\n',
        "crates/example/Cargo.toml foo\n",
    )
    assert baseline_pass.returncode == 0, baseline_pass.stderr

    missing_debt = run('[lints.clippy]\nfoo = "allow"\n')
    assert missing_debt.returncode != 0, "unbaselined crate-local allow unexpectedly passed"
    assert "foo" in missing_debt.stderr and "crates/example/Cargo.toml" in missing_debt.stderr, missing_debt.stderr

    stale = run('[lints.clippy]\n', "crates/example/Cargo.toml foo\n")
    assert stale.returncode != 0, "stale baseline entry unexpectedly passed"
    assert "stale" in stale.stderr and "foo" in stale.stderr, stale.stderr

    workspace_lint_cited = run(
        '[lints.clippy]\n# Operator ruling 2026-10-30: accepted.\n'
        'implicit_hasher = "allow"\n',
    )
    assert workspace_lint_cited.returncode == 0, workspace_lint_cited.stderr

    test_untracked_manifest_is_not_scanned()
    print(
        "check-workspace-lint-allows: workspace missing/cited ruling, baseline pass, "
        "unbaselined local allow, stale baseline, cited workspace-lint override, "
        "and tracked-manifest scope cases passed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
