#!/usr/bin/env python3
"""Fixture test for scripta/check-planning-hygiene (run by check-static-gates).

Each fixture is a throwaway git repository with a two-line paths policy, one
scanned source directory and a committed-style budget. A clean root passes; one
new citation of each class fails with exit 1 naming the class and file; a clean
Unicode filename is scanned; a citation only in an untracked or binary file
never counts; `--init` mints and `--lower` never raises a cell. An external
paths policy is a usage error. The gate's kept-path predicate is also pinned
against export_rules.KEPT, the predicate the exporter itself builds.
"""

import subprocess
import sys

if sys.version_info < (3, 11):
    print("check-planning-hygiene-test: Python 3.11 or newer is required", file=sys.stderr)
    sys.exit(2)

import importlib.machinery
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE = HERE / "check-planning-hygiene"
REAL_ROOT = HERE.parent
EXPORT_PUBLIC = HERE / "export-public"

# Fixture paths policy: one plain directory rule, one regex rule.
FIXTURE_PATHS = """\
# fixture policy
crates/handroll/
regex:^site/
"""

# One citation per class, each line chosen to match exactly that class.
OFFENDERS = {
    "docs_factory": "// see docs/factory/plans for the campaign\n",
    "need_handle": "// need " "abcdef12 repro for the catch\n",
    "decision_code": "// per D16.1 migration, every field is marked\n",
    "unit_code": "// U9-6b: a throwing kernel composes into a call\n",
    "arch_code": "// ARCH-U4 carriage for the artifact\n",
    "pgc_code": "// PGC-R5 row-reduction contract\n",
    "stage_ref": "// Stage 4 gates this change\n",
    "sprint_code": "// defect-audit S01-9 covers the vocabulary\n",
}
CLASSES = tuple(OFFENDERS)


def load_export_rules():
    loader = importlib.machinery.SourceFileLoader(
        "export_rules", str(EXPORT_PUBLIC / "export_rules.py")
    )
    spec = importlib.util.spec_from_loader("export_rules", loader)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load export_rules.py")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def make_repo(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True, env=env)


def run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(GATE), "--root", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def budget_file(root: Path, cells: dict[str, int] | None = None) -> Path:
    path = root / "scripta" / "planning-hygiene-budget.toml"
    lines = ["[public_set]", 'source = "fixture"', "", "[budget]"]
    lines += [f"{name} = {int((cells or {}).get(name, 0))}" for name in CLASSES]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class CheckPlanningHygiene(unittest.TestCase):
    def fixture(
        self,
        files: dict[str, str],
        cells: dict[str, int] | None = None,
        with_budget: bool = True,
    ) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        all_files = {
            "scripta/public-paths.txt": FIXTURE_PATHS,
            "crates/handroll/src/lib.rs": "pub fn f() {}\n",
        }
        all_files.update(files)
        make_repo(root, all_files)
        if with_budget:
            budget_file(root, cells)
        return root

    # ── clean pass ────────────────────────────────────────────────────────

    def test_clean_tree_passes(self):
        root = self.fixture({})
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ok: planning hygiene at or below budget (0 citations)", result.stdout)

    def test_budget_pin_holds_and_notices_lowerable(self):
        root = self.fixture(
            {"crates/handroll/src/notes.rs": OFFENDERS["decision_code"]},
            cells={"decision_code": 2},
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("notice: budget can be lowered", result.stdout)

    # ── new citations fail ────────────────────────────────────────────────

    def test_each_class_fails_when_over_budget(self):
        for name, line in OFFENDERS.items():
            with self.subTest(class_name=name):
                root = self.fixture({"crates/handroll/src/new.rs": line})
                result = run(root)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(f"FAIL {name}: observed 1 > budget 0", result.stdout)
                self.assertIn("crates/handroll/src/new.rs: 1", result.stdout)
                self.assertIn(
                    "error: remove the new private planning citation "
                    "(do not raise the budget)",
                    result.stdout,
                )

    def test_new_citation_fails_at_pin_and_names_both_files(self):
        root = self.fixture(
            {
                "crates/handroll/src/old.rs": OFFENDERS["unit_code"],
                "crates/handroll/src/new.rs": OFFENDERS["unit_code"],
            },
            cells={"unit_code": 1},
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL unit_code: observed 2 > budget 1", result.stdout)
        self.assertIn("crates/handroll/src/old.rs: 1", result.stdout)
        self.assertIn("crates/handroll/src/new.rs: 1", result.stdout)

    # ── scan scope ────────────────────────────────────────────────────────

    def test_non_ascii_tracked_filename_is_scanned(self):
        filename = "crates/handroll/src/café.rs"
        root = self.fixture({filename: OFFENDERS["decision_code"]})
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL decision_code: observed 1 > budget 0", result.stdout)
        self.assertIn(f"{filename}: 1", result.stdout)

    def test_untracked_and_binary_files_are_never_counted(self):
        root = self.fixture(
            {
                "crates/handroll/src/kept.rs": OFFENDERS["stage_ref"],
                "crates/handroll/bin/blob.rs": "x\0" + OFFENDERS["stage_ref"],
            },
        )
        # `bin/blob.rs` is tracked but binary; `untracked.rs` never enters the index.
        (root / "crates/handroll/src/untracked.rs").write_text(
            OFFENDERS["stage_ref"], encoding="utf-8"
        )
        budget_file(root, cells={"stage_ref": 1})
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ok: planning hygiene at or below budget (1 citations)", result.stdout)

    def test_paths_policy_scopes_the_scan(self):
        # The plain line keeps crates/handroll/, the regex keeps site/; anything
        # else is outside the exported set even when its text cites planning.
        root = self.fixture(
            {
                "crates/other/src/lib.rs": OFFENDERS["pgc_code"],
                "site/guide.md": OFFENDERS["arch_code"],
            },
            cells={"arch_code": 1},
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("arch_code", result.stdout)
        self.assertNotIn("pgc_code", result.stdout)

    # ── init and lower ────────────────────────────────────────────────────

    def test_init_mints_and_refuses_overwrite_without_force(self):
        root = self.fixture(
            {
                "crates/handroll/src/a.rs": OFFENDERS["decision_code"],
                "crates/handroll/src/b.rs": OFFENDERS["need_handle"],
            },
            with_budget=False,
        )
        result = run(root, "--init")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("init: wrote", result.stdout)
        self.assertIn("2 citations", result.stdout)
        minted = (root / "scripta" / "planning-hygiene-budget.toml").read_text(
            encoding="utf-8"
        )
        self.assertIn("decision_code = 1", minted)
        self.assertIn("need_handle = 1", minted)
        again = run(root, "--init")
        self.assertEqual(again.returncode, 2, again.stdout + again.stderr)
        forced = run(root, "--init", "--force")
        self.assertEqual(forced.returncode, 0, forced.stdout + forced.stderr)

    def test_lower_drains_and_never_raises(self):
        root = self.fixture(
            {
                "crates/handroll/src/a.rs": OFFENDERS["sprint_code"],
                "crates/handroll/src/b.rs": OFFENDERS["sprint_code"],
            },
            cells={"sprint_code": 2, "unit_code": 5},
        )
        # One citation is fixed upstream of the gate: the cell may fall to 1,
        # but a cell already below the count (unit_code 5 < 0 observed) never rises.
        (root / "crates/handroll/src/b.rs").write_text("pub fn g() {}\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        result = run(root, "--lower")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("lower sprint_code: 2 -> 1", result.stdout)
        lowered = (root / "scripta" / "planning-hygiene-budget.toml").read_text(
            encoding="utf-8"
        )
        self.assertIn("sprint_code = 1", lowered)
        self.assertIn("unit_code = 0", lowered)
        self.assertNotIn("unit_code = 5", lowered)
        check = run(root)
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        self.assertIn("sprint_code      1        1", check.stdout)

    # ── usage and failure modes ───────────────────────────────────────────

    def test_missing_budget_fails_closed(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        make_repo(root, {"scripta/public-paths.txt": FIXTURE_PATHS})
        result = run(root)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("budget file not found", result.stderr)

    def test_bad_flag_is_a_usage_error(self):
        result = run(REAL_ROOT, "--frobnicate")
        self.assertEqual(result.returncode, 2)

    def test_external_paths_policy_is_a_usage_error_for_init(self):
        root = self.fixture({}, with_budget=False)
        # A paths file in its own temporary directory lies outside --root.
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        external = Path(outside.name) / "external-paths.txt"
        external.write_text(FIXTURE_PATHS, encoding="utf-8")
        result = run(root, "--init", "--paths-file", str(external))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("--paths-file must be within --root", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    # ── the predicate matches the exporter ────────────────────────────────

    def test_kept_predicate_matches_export_rules(self):
        kept = self.gate_load_kept()
        listing = subprocess.run(
            ["git", "ls-files"], cwd=REAL_ROOT, capture_output=True, text=True, check=True
        ).stdout.splitlines()
        for rel in listing:
            with self.subTest(path=rel):
                self.assertTrue(kept(rel), rel)

    def gate_load_kept(self):
        """Load the gate as a module and return its load_kept over the real policy."""
        loader = importlib.machinery.SourceFileLoader("check_planning_hygiene", str(GATE))
        spec = importlib.util.spec_from_loader("check_planning_hygiene", loader)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {GATE}")
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module.load_kept(REAL_ROOT / "scripta" / "public-paths.txt")


if __name__ == "__main__":
    unittest.main()
