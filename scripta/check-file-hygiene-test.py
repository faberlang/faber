#!/usr/bin/env python3
"""Fixture test for scripta/check-file-hygiene (run by check-static-gates)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-file-hygiene"
ALLOW = "scripta/check-file-hygiene.allow"
PROD_RED = 2000
TEST_RED = 4000


def run(root: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(GATE), "--root", str(root), *extra],
        capture_output=True,
        text=True,
        check=False,
    )


def lines_of(n: int) -> str:
    return "// line\n" * n


class CheckFileHygiene(unittest.TestCase):
    def repo(self, files: dict[str, int | str], add: bool = True) -> Path:
        """Create a git repo; an int value generates that many lines of Rust."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for rel, content in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            text = lines_of(content) if isinstance(content, int) else content
            path.write_text(text, encoding="utf-8")
        env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
        }
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
        if add:
            subprocess.run(["git", "add", "-A"], cwd=root, check=True, env=env)
        return root

    def test_green_yellow_orange_prod_and_2x_test_pass(self):
        root = self.repo(
            {
                "crates/a/src/green.rs": 499,
                "crates/a/src/yellow.rs": 999,
                "crates/a/src/orange.rs": PROD_RED - 1,
                "crates/a/src/green_test.rs": 999,
                "crates/a/src/yellow_test.rs": 1999,
                "crates/a/src/orange_test.rs": TEST_RED - 1,
                "crates/a/tests/integration.rs": TEST_RED - 1,
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("prod G/Y/O/R=1/1/1/0", result.stdout)
        self.assertIn("test G/Y/O/R=1/1/2/0", result.stdout)
        self.assertIn("ok: no new or grown red Rust files", result.stdout)

    def test_new_red_prod_file_fails(self):
        root = self.repo({"crates/a/src/big.rs": PROD_RED})
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("crates/a/src/big.rs", result.stdout)
        self.assertIn("new red file (threshold 2000)", result.stdout)
        self.assertIn("1 file-hygiene offender(s)", result.stderr)

    def test_new_red_test_file_uses_2x_threshold(self):
        root = self.repo({"crates/a/src/big_test.rs": TEST_RED})
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("crates/a/src/big_test.rs", result.stdout)
        self.assertIn("new red file (threshold 4000)", result.stdout)

    def test_fixtures_are_skipped(self):
        root = self.repo({"fixtures/generated.rs": PROD_RED + 500})
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_allowlisted_red_file_within_ceiling_or_shrunk_passes(self):
        root = self.repo(
            {
                "crates/a/src/frozen.rs": PROD_RED + 10,
                "crates/a/src/shrunk.rs": PROD_RED + 5,
                "crates/a/tests/big.rs": TEST_RED + 10,
                ALLOW: (
                    "# header\n\n"
                    f"{PROD_RED + 10} crates/a/src/frozen.rs\n"
                    f"{PROD_RED + 100} crates/a/src/shrunk.rs\n"
                    f"{TEST_RED + 10} crates/a/tests/big.rs\n"
                ),
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_allowlisted_red_file_that_grew_fails(self):
        root = self.repo(
            {
                "crates/a/src/frozen.rs": PROD_RED + 11,
                ALLOW: f"{PROD_RED + 10} crates/a/src/frozen.rs\n",
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("crates/a/src/frozen.rs", result.stdout)
        self.assertIn("grew past its red ceiling of 2010", result.stdout)

    def test_stale_entry_untracked_or_now_orange_fails(self):
        root = self.repo(
            {
                "crates/a/src/now_orange.rs": PROD_RED - 1,
                ALLOW: (
                    f"{PROD_RED + 5} crates/a/src/now_orange.rs\n"
                    f"{PROD_RED} crates/a/src/gone.rs\n"
                ),
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("crates/a/src/now_orange.rs", result.stdout)
        self.assertIn("under the red threshold (2000)", result.stdout)
        self.assertIn("crates/a/src/gone.rs", result.stdout)
        self.assertIn("path is not tracked", result.stdout)

    def test_tracked_but_deleted_file_is_skipped(self):
        root = self.repo(
            {
                "crates/a/src/removed.rs": PROD_RED + 1,
                "crates/a/src/listed.rs": PROD_RED + 1,
                ALLOW: f"{PROD_RED + 1} crates/a/src/listed.rs\n",
            }
        )
        (root / "crates/a/src/removed.rs").unlink()
        (root / "crates/a/src/listed.rs").unlink()
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_lower_tightens_and_drops_resolved_entries(self):
        root = self.repo(
            {
                "crates/a/src/small.rs": 100,
                "crates/a/src/shrunk.rs": PROD_RED + 10,
                "crates/a/src/now_orange.rs": PROD_RED - 1,
                "crates/a/src/big_test.rs": TEST_RED + 20,
                ALLOW: (
                    f"{PROD_RED + 100} crates/a/src/shrunk.rs\n"
                    f"{PROD_RED + 50} crates/a/src/now_orange.rs\n"
                    f"{TEST_RED + 50} crates/a/src/big_test.rs\n"
                ),
            }
        )
        lower_res = run(root, "--lower", "--by-crate")
        self.assertEqual(lower_res.returncode, 0, lower_res.stdout + lower_res.stderr)
        self.assertIn("Production .rs (1x):", lower_res.stdout)
        self.assertIn("Test .rs (2x):", lower_res.stdout)
        self.assertIn("crates/a", lower_res.stdout)
        allow_text = (root / ALLOW).read_text(encoding="utf-8")
        self.assertIn(f"{PROD_RED + 10} crates/a/src/shrunk.rs", allow_text)
        self.assertIn(f"{TEST_RED + 20} crates/a/src/big_test.rs", allow_text)
        self.assertNotIn("now_orange.rs", allow_text)
        check_res = run(root)
        self.assertEqual(check_res.returncode, 0, check_res.stdout + check_res.stderr)

    def test_lower_refuses_new_or_grown_red_files(self):
        original = f"{PROD_RED + 10} crates/a/src/frozen.rs\n"
        root = self.repo(
            {
                "crates/a/src/frozen.rs": PROD_RED + 20,
                "crates/a/src/unlisted.rs": PROD_RED + 5,
                ALLOW: original,
            }
        )
        res = run(root, "--lower")
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("refusing to raise ceilings", res.stderr)
        self.assertEqual((root / ALLOW).read_text(encoding="utf-8"), original)

    def test_malformed_allowlist_exits_2(self):
        root = self.repo({"crates/a/src/ok.rs": 10, ALLOW: "not-a-number crates/a/src/ok.rs\n"})
        result = run(root)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
