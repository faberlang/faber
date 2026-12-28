#!/usr/bin/env python3
"""Fixture test for scripta/check-unwired-tests (run by check-static-gates)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-unwired-tests"

CFG_PATH_WIRING = "#[cfg(test)]\n#[path = \"foo_test.rs\"]\nmod tests;\n"


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(GATE), "--root", str(root)], capture_output=True, text=True, check=False
    )


class CheckUnwiredTests(unittest.TestCase):
    def repo(self, files: dict[str, str], add: bool = True) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
        if add:
            subprocess.run(["git", "add", "-A"], cwd=root, check=True, env=env)
        return root

    def test_companion_path_wiring_passes(self):
        root = self.repo(
            {
                "crates/demo/src/lib.rs": "pub fn ok() {}\n\n" + CFG_PATH_WIRING,
                "crates/demo/src/foo_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ok:", result.stdout)

    def test_plain_mod_in_lib_rs_passes(self):
        root = self.repo(
            {
                "crates/demo/src/lib.rs": "#[cfg(test)]\nmod foo_test;\n",
                "crates/demo/src/foo_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        self.assertEqual(run(root).returncode, 0)

    def test_path_attr_with_dot_dot_segments_passes(self):
        root = self.repo(
            {
                "crates/demo/src/expr/mod.rs": (
                    "#[path = \"../expr_test.rs\"]\nmod expr_tests;\n"
                ),
                "crates/demo/src/expr_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        self.assertEqual(run(root).returncode, 0)

    def test_nested_module_directory_parent_file_passes(self):
        root = self.repo(
            {
                "crates/demo/src/foo.rs": "#[cfg(test)]\nmod bar_test;\n",
                "crates/demo/src/foo/bar_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        self.assertEqual(run(root).returncode, 0)

    def test_mod_rs_declarer_passes(self):
        root = self.repo(
            {
                "crates/demo/src/foo/mod.rs": "#[cfg(test)]\nmod bar_test;\n",
                "crates/demo/src/foo/bar_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        self.assertEqual(run(root).returncode, 0)

    def test_unwired_test_file_fails_and_is_named(self):
        root = self.repo(
            {
                "crates/demo/src/lib.rs": "pub fn ok() {}\n",
                "crates/demo/src/foo_test.rs": "#[test]\nfn t() {}\n",
                "crates/demo/src/nested/deep_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("crates/demo/src/foo_test.rs", result.stdout)
        self.assertIn("crates/demo/src/nested/deep_test.rs", result.stdout)
        self.assertIn("2 unwired test file(s)", result.stderr)

    def test_emitter_tests_require_wiring(self):
        root = self.repo(
            {
                "emitters-rs/demo/src/lib.rs": "mod wired_test;\n",
                "emitters-rs/demo/src/wired_test.rs": "#[test] fn t() {}\n",
                "emitters-rs/demo/src/nested/orphan_test.rs": "#[test] fn t() {}\n",
                "emitters-rs/demo/reference-tests/archive_test.rs": "#[test] fn t() {}\n",
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("emitters-rs/demo/src/nested/orphan_test.rs", result.stdout)
        self.assertNotIn("offender: emitters-rs/demo/src/wired_test.rs", result.stdout)
        self.assertNotIn("archive_test.rs", result.stdout)
        self.assertIn("1 unwired test file(s)", result.stderr)

    def test_comment_only_mention_is_not_wiring(self):
        root = self.repo(
            {
                "crates/demo/src/lib.rs": "// mod foo_test;\n",
                "crates/demo/src/foo_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("crates/demo/src/foo_test.rs", result.stdout)

    def test_out_of_scope_unwired_file_is_not_flagged(self):
        root = self.repo(
            {
                "crates/demo/tests/no_decl_test.rs": "#[test]\nfn t() {}\n",
                "native/norma/src/orphan_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("0 tracked *_test.rs", result.stdout)

    def test_mod_named_after_declarer_not_required_for_path_attr(self):
        # The repo convention renames the mod (mod tests;); the path attr is
        # what wires the file, not the stem match.
        root = self.repo(
            {
                "crates/demo/src/kernel_admission.rs": (
                    "#[cfg(test)]\n#[path = \"kernel_admission_test.rs\"]\nmod tests;\n"
                ),
                "crates/demo/src/kernel_admission_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        self.assertEqual(run(root).returncode, 0)

    def test_untracked_test_file_is_not_flagged(self):
        root = self.repo(
            {"crates/demo/src/lib.rs": "pub fn ok() {}\n"}, add=True
        )
        (root / "crates/demo/src/foo_test.rs").write_text("#[test]\nfn t() {}\n")
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("0 tracked *_test.rs", result.stdout)

    def test_tracked_but_deleted_test_file_is_not_flagged(self):
        root = self.repo(
            {
                "crates/demo/src/lib.rs": "pub fn ok() {}\n",
                "crates/demo/src/foo_test.rs": "#[test]\nfn t() {}\n",
            }
        )
        (root / "crates/demo/src/foo_test.rs").unlink()
        self.assertEqual(run(root).returncode, 0)

    def test_self_reference_does_not_wire_itself(self):
        root = self.repo(
            {
                "crates/demo/src/lib.rs": "pub fn ok() {}\n",
                "crates/demo/src/foo_test.rs": (
                    "#[path = \"foo_test.rs\"]\nmod self_ref;\n#[test]\nfn t() {}\n"
                ),
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("crates/demo/src/foo_test.rs", result.stdout)

    def test_not_a_git_repo_is_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "x_test.rs").write_text("x\n", encoding="utf-8")
            self.assertEqual(run(Path(tmp)).returncode, 2)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
