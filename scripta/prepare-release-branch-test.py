#!/usr/bin/env python3
"""Unit tests for scripta/prepare-release-branch."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "prepare-release-branch"

loader = importlib.machinery.SourceFileLoader("prepare_release_branch", str(SCRIPT))
spec = importlib.util.spec_from_loader(loader.name, loader)
mod = importlib.util.module_from_spec(spec)
loader.exec_module(mod)


class ParseIssueTest(unittest.TestCase):
    def test_parses_meta_and_fenced_notes(self):
        digest = "sha256:" + ("a" * 64)
        body = (
            f'<!-- release-meta {{"version": "1.32.0", "launcher_digest": "{digest}"}} -->\n'
            "<!-- release-notes-start -->\n"
            "```markdown\n"
            "# Faber v1.32.0\n\n- Fixed things.\n"
            "```\n"
            "<!-- release-notes-end -->\n"
        )
        info = mod.parse_issue_release_info("Release Faber v1.32.0", body)
        self.assertEqual(info["version"], "1.32.0")
        self.assertEqual(info["launcher_digest"], digest)
        self.assertEqual(info["notes"], "# Faber v1.32.0\n\n- Fixed things.")

    def test_parses_4_backtick_fence_with_code_blocks_and_unescapes_arrows(self):
        body = (
            '<!-- release-meta {"version": "1.32.0"} -->\n'
            "<!-- release-notes-start -->\n"
            "````markdown\n"
            "# Faber v1.32.0\n\n"
            "Flow: a --&gt; b\n\n"
            "```fab\n"
            "functio main() {}\n"
            "```\n"
            "````\n"
            "<!-- release-notes-end -->\n"
        )
        info = mod.parse_issue_release_info("Release Faber v1.32.0", body)
        self.assertEqual(
            info["notes"],
            "# Faber v1.32.0\n\nFlow: a --> b\n\n```fab\nfunctio main() {}\n```",
        )

    def test_manual_issue_without_meta_uses_title_and_default_digest(self):
        info = mod.parse_issue_release_info("Release Faber v1.33.0", "Manual trigger.")
        self.assertEqual(info["version"], "1.33.0")
        self.assertEqual(info["launcher_digest"], mod.DEFAULT_DIGEST)
        self.assertIsNone(info["notes"])

    def test_rejects_bad_digest(self):
        body = '<!-- release-meta {"version": "1.32.0", "launcher_digest": "not-a-sha"} -->'
        with self.assertRaises(ValueError):
            mod.parse_issue_release_info("Release Faber v1.32.0", body)

    def test_parses_optional_base_sha_and_rejects_invalid(self):
        sha = "f" * 40
        body = f'<!-- release-meta {{"version": "1.32.0", "base_sha": "{sha.upper()}"}} -->'
        info = mod.parse_issue_release_info("Release Faber v1.32.0", body)
        self.assertEqual(info["base_sha"], sha)
        manual = mod.parse_issue_release_info("Release Faber v1.32.0", "Manual trigger.")
        self.assertIsNone(manual["base_sha"])
        bad = '<!-- release-meta {"version": "1.32.0", "base_sha": "short"} -->'
        with self.assertRaises(ValueError):
            mod.parse_issue_release_info("Release Faber v1.32.0", bad)


class BumpVersionFilesTest(unittest.TestCase):
    def _seed_tree(self, root: Path, ver: str = "1.31.0") -> None:
        (root / "crates/faber").mkdir(parents=True)
        (root / "crates/faber/Cargo.toml").write_text(
            f'[package]\nname = "faber"\nversion = "{ver}"\nedition = "2024"\n\n'
            f'[dependencies]\nother = {{ version = "{ver}" }}\n',
            encoding="utf-8",
        )
        (root / "Cargo.lock").write_text(
            '[[package]]\nname = "other"\nversion = "1.31.0"\n\n'
            f'[[package]]\nname = "faber"\nversion = "{ver}"\n',
            encoding="utf-8",
        )
        (root / "packaging/public").mkdir(parents=True)
        (root / "packaging/public/README.md").write_text(
            f"[Faber {ver}](https://github.com/faberlang/releases/releases/tag/faber-v{ver}).\n"
            f'  | sh -s -- --version {ver} --prefix "$HOME/.local"\n'
            "`faber update --version 1.17.0` switches back.\n"
            f"shasum -a 256 -c faber-v{ver}-aarch64-apple-darwin.tar.gz.sha256\n"
            f"tar -xzf faber-v{ver}-aarch64-apple-darwin.tar.gz\n",
            encoding="utf-8",
        )
        (root / "packaging/public/install.sh").write_text(
            f'#   curl -fsSL .../install.sh | sh -s -- --version {ver} --prefix "$HOME/.faber"\n'
            f'    *) echo "error: --version must look like {ver} (got ${{VERSION}})" >&2; exit 2 ;;\n',
            encoding="utf-8",
        )

    def test_bumps_all_files_preserving_suffixes_and_rollback_example(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._seed_tree(root, "1.31.0")
            changed = mod.bump_version_files(root, "1.32.0", "# Faber v1.32.0\n\nHighlights.\n")
            self.assertIn("crates/faber/Cargo.toml", changed)
            self.assertIn("Cargo.lock", changed)
            self.assertIn("packaging/public/README.md", changed)
            self.assertIn("packaging/public/install.sh", changed)
            self.assertIn("packaging/release/notes/v1.32.0.md", changed)

            cargo = (root / "crates/faber/Cargo.toml").read_text(encoding="utf-8")
            self.assertIn('version = "1.32.0"', cargo)
            self.assertIn('other = { version = "1.31.0" }', cargo)

            lock = (root / "Cargo.lock").read_text(encoding="utf-8")
            self.assertIn('name = "other"\nversion = "1.31.0"', lock)
            self.assertIn('name = "faber"\nversion = "1.32.0"', lock)

            readme = (root / "packaging/public/README.md").read_text(encoding="utf-8")
            self.assertIn("[Faber 1.32.0](https://github.com/faberlang/releases/releases/tag/faber-v1.32.0)", readme)
            self.assertIn("--version 1.32.0 --prefix", readme)
            self.assertIn("faber-v1.32.0-aarch64-apple-darwin.tar.gz.sha256", readme)
            self.assertIn("faber-v1.32.0-aarch64-apple-darwin.tar.gz", readme)
            self.assertIn("faber update --version 1.17.0", readme)

            install = (root / "packaging/public/install.sh").read_text(encoding="utf-8")
            self.assertIn("--version 1.32.0 --prefix", install)
            self.assertIn("must look like 1.32.0", install)

    def test_retry_when_already_at_target_version_keeps_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._seed_tree(root, "1.32.0")
            (root / "packaging/release/notes").mkdir(parents=True)
            (root / "packaging/release/notes/v1.32.0.md").write_text("# existing\n", encoding="utf-8")
            changed = mod.bump_version_files(root, "1.32.0", notes_text=None)
            self.assertEqual(changed, [])

    def test_missing_notes_raises(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._seed_tree(root, "1.31.0")
            with self.assertRaises(ValueError):
                mod.bump_version_files(root, "1.32.0", notes_text=None)

    def _seed_release_scripta(self, root: Path) -> None:
        """Copy the real release scripts so prepare_tree's subprocess calls run."""
        (root / "scripta").mkdir()
        for name in ("generate-release-manifest", "validate-release-manifest"):
            shutil.copy2(HERE / name, root / "scripta" / name)
        schema = root / "packaging/release/release-manifest.schema.json"
        schema.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE.parent / schema.relative_to(root), schema)
        radix = root / "crates/radix/Cargo.toml"
        radix.parent.mkdir(parents=True, exist_ok=True)
        radix.write_text('[package]\nname = "radix"\nversion = "0.80.0"\n',
                         encoding="utf-8")

    def test_placeholder_prepares_provisionally_and_repin_lands_genuine_digest(self):
        # The needs-release two-phase contract: a tracking issue without a
        # digest prepares with the zero placeholder (declared provisional pin;
        # publication refuses it), and the publish job re-invokes prepare_tree
        # with the digest computed from the built launcher bytes before
        # anything is published.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._seed_tree(root, "1.31.0")
            self._seed_release_scripta(root)
            changed = mod.prepare_tree(root, "1.32.0", "a" * 40,
                                       notes_text="# Faber v1.32.0\n")
            self.assertIn("release-manifest.yaml", changed)
            manifest = (root / "release-manifest.yaml").read_text(encoding="utf-8")
            self.assertIn("digest: sha256:" + "0" * 64, manifest)

            genuine = "sha256:" + "b" * 64
            mod.prepare_tree(root, "1.32.0", "a" * 40, launcher_digest=genuine)
            manifest = (root / "release-manifest.yaml").read_text(encoding="utf-8")
            self.assertIn(f"digest: {genuine}", manifest)
            self.assertNotIn("sha256:" + "0" * 64, manifest)


if __name__ == "__main__":
    unittest.main()
