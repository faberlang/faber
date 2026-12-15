#!/usr/bin/env python3
"""Fixture test for scripta/check-tracked-file-size (run by check-static-gates)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-tracked-file-size"
ALLOW = "scripta/check-tracked-file-size.allow"
THRESHOLD = 262144


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(GATE), "--root", str(root)], capture_output=True, text=True, check=False
    )


class CheckTrackedFileSize(unittest.TestCase):
    def repo(self, files: dict[str, int | str], add: bool = True) -> Path:
        """Create a git repo; an int value is a file of that many bytes."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for rel, content in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, int):
                path.write_bytes(b"x" * content)
            else:
                path.write_text(content, encoding="utf-8")
        env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
        if add:
            subprocess.run(["git", "add", "-A"], cwd=root, check=True, env=env)
        return root

    def test_clean_tree_passes(self):
        root = self.repo({"README.md": "small\n", "data/just-under.bin": THRESHOLD - 1})
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ok: no new or grown large tracked files", result.stdout)

    def test_language_pack_is_exempt(self):
        root = self.repo({"locale/xx/pack.toml": THRESHOLD + 1000})
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_large_file_beside_a_language_pack_still_fails(self):
        root = self.repo({"locale/xx/other.toml": THRESHOLD})
        result = run(root)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_new_large_file_fails(self):
        root = self.repo({"data/dump.json": THRESHOLD})
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("data/dump.json", result.stdout)
        self.assertIn("new large file", result.stdout)
        self.assertIn("1 tracked-file-size offender(s)", result.stderr)

    def test_allowlisted_file_within_ceiling_passes(self):
        root = self.repo(
            {
                "data/frozen.bin": THRESHOLD + 10,
                "data/shrunk.bin": THRESHOLD + 5,
                ALLOW: (
                    "# header comment\n\n"
                    f"{THRESHOLD + 10} data/frozen.bin\n"
                    f"{THRESHOLD + 100} data/shrunk.bin\n"
                ),
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_allowlisted_file_that_grew_fails(self):
        root = self.repo(
            {"data/frozen.bin": THRESHOLD + 11, ALLOW: f"{THRESHOLD + 10} data/frozen.bin\n"}
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("data/frozen.bin", result.stdout)
        self.assertIn("grew past its ceiling", result.stdout)

    def test_stale_entry_for_untracked_path_fails(self):
        root = self.repo({"README.md": "small\n", ALLOW: f"{THRESHOLD} data/gone.bin\n"})
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("data/gone.bin", result.stdout)
        self.assertIn("stale entry", result.stdout)
        self.assertIn("remove the entry", result.stdout)

    def test_stale_entry_for_file_now_under_threshold_fails(self):
        root = self.repo(
            {"data/small.bin": THRESHOLD - 1, ALLOW: f"{THRESHOLD + 5} data/small.bin\n"}
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("data/small.bin", result.stdout)
        self.assertIn("stale entry", result.stdout)
        self.assertIn("under the threshold", result.stdout)

    def test_tracked_but_deleted_file_is_skipped(self):
        root = self.repo(
            {
                "data/removed.bin": THRESHOLD + 1,
                "data/listed.bin": THRESHOLD + 1,
                ALLOW: f"{THRESHOLD + 1} data/listed.bin\n",
            }
        )
        (root / "data/removed.bin").unlink()
        (root / "data/listed.bin").unlink()
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_untracked_large_file_is_not_flagged(self):
        root = self.repo({"data/dump.json": THRESHOLD}, add=False)
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("0 tracked files", result.stdout)

    def test_malformed_allowlist_is_usage_error(self):
        for bad in ("data/no-size.bin\n", "abc data/x.bin\n", "-5 data/x.bin\n", "262144\n"):
            with self.subTest(line=bad):
                root = self.repo({"README.md": "small\n", ALLOW: bad})
                result = run(root)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("expected `<max_bytes> <path>`", result.stderr)

    def test_not_a_git_repo_is_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run(Path(tmp)).returncode, 2)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
