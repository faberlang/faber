#!/usr/bin/env python3
"""Fixture test for scripta/check-no-key-material (run by check-static-gates)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-no-key-material"

# Assembled so this fixture test does not itself contain a key block when the
# gate scans the radix tree.
PRIVATE_KEY_BLOCK = (
    "-----BEGIN "
    "RSA PRIVATE KEY-----\n"
    "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu\n"
    "-----END "
    "RSA PRIVATE KEY-----\n"
)


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(GATE), "--root", str(root)], capture_output=True, text=True, check=False
    )


class CheckNoKeyMaterial(unittest.TestCase):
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

    def test_clean_tree_passes(self):
        root = self.repo(
            {
                "README.md": "nothing key-shaped here\n",
                "crates/faber/src/lib.rs": "pub fn ok() {}\n",
            }
        )
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ok: no tracked key material", result.stdout)

    def test_tracked_key_file_extensions_fail(self):
        for suffix in (".pem", ".key", ".p12", ".pfx", ".jks"):
            with self.subTest(suffix=suffix):
                root = self.repo({f"tls/server{suffix}": "not even key material\n"})
                result = run(root)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(f"tls/server{suffix}", result.stdout)
                self.assertIn("tracked key-material extension", result.stdout)
                self.assertIn("1 tracked file(s) carry key material", result.stderr)

    def test_private_key_block_in_other_extension_fails(self):
        root = self.repo(
            {"crates/faber/src/leaked.rs": f'const KEY: &str = "{PRIVATE_KEY_BLOCK}";\n'}
        )
        result = run(root)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("crates/faber/src/leaked.rs", result.stdout)
        self.assertIn("contains a private key block", result.stdout)

    def test_untracked_key_file_is_not_flagged(self):
        root = self.repo({"tls/server.key": "generated at run time\n"}, add=False)
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("tls/server.key", result.stdout)
        self.assertIn("0 tracked files", result.stdout)

    def test_tracked_but_deleted_key_file_is_not_flagged(self):
        root = self.repo({"tls/server.key": "removed before the commit\n"})
        (root / "tls/server.key").unlink()
        result = run(root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_not_a_git_repo_is_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "server.key").write_text("x\n", encoding="utf-8")
            self.assertEqual(run(Path(tmp)).returncode, 2)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
