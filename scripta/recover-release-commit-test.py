#!/usr/bin/env python3
"""Exercise release tag recovery against real Git trees and published evidence."""
import hashlib
import io
import json
import runpy
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripta/recover-release-commit"
VERSION = "1.5.0"
TARGETS = ("x86_64-unknown-linux-gnu", "aarch64-apple-darwin")


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "repo"
        self.repo.mkdir()
        self.evidence = Path(self.temp.name) / "dist"
        self.evidence.mkdir()
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        manifest = runpy.run_path(str(ROOT / "scripta/validate-release-manifest-test.py"))["VALID_INSTANCE"]
        manifest = manifest.replace("0123456789abcdef" * 4, "0" * 64)
        (self.repo / "release-manifest.yaml").write_text(manifest)
        for name, version in (("faber", VERSION), ("radix", "0.80.0")):
            path = self.repo / ("Cargo.toml" if name == "faber" else "crates/radix/Cargo.toml")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'[package]\nname = "{name}"\nversion = "{version}"\n')
        self.git("add", ".")
        self.git("commit", "-qm", "build")
        self.build = self.git("rev-parse", "HEAD")
        self.binary = b"actual launcher bytes"
        self.digest = hashlib.sha256(self.binary).hexdigest()
        for target in TARGETS:
            name = f"faber-v{VERSION}-{target}.tar.gz"
            archive = self.evidence / name
            with tarfile.open(archive, "w:gz") as tar:
                info = tarfile.TarInfo("bin/faber")
                info.size = len(self.binary)
                tar.addfile(info, io.BytesIO(self.binary))
            receipt = {"target": target, "version": VERSION, "archive": name,
                       "sourceCommit": self.build,
                       "archiveSha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                       "binarySha256": self.digest}
            (self.evidence / (name.removesuffix(".tar.gz") + ".identity.json")).write_text(json.dumps(receipt))
        path = self.repo / "release-manifest.yaml"
        path.write_text(path.read_text().replace("0" * 64, self.digest).replace(
            "preparedAt: 2026-08-07", "preparedAt: 2026-08-08"))
        self.git("add", ".")
        self.git("commit", "-qm", "pin")
        self.pin = self.git("rev-parse", "HEAD")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repo), *args], text=True).strip()

    def recover(self, ref="HEAD"):
        return subprocess.run([sys.executable, str(SCRIPT), str(self.repo), ref, str(self.evidence), VERSION],
                              text=True, capture_output=True)

    def test_recovers_pinned_commit_not_receipt_build(self):
        result = self.recover()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), self.pin)
        self.assertNotEqual(self.pin, self.build)
        # A provisional build is not a valid recovery target.
        self.assertNotEqual(self.recover(self.build).returncode, 0)

    def test_refuses_changed_branch_and_tampered_published_archive(self):
        (self.repo / "unexpected").write_text("advance")
        self.git("add", ".")
        self.git("commit", "-qm", "advance")
        result = self.recover()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("manifest-only", result.stderr)
        archive = self.evidence / f"faber-v{VERSION}-{TARGETS[0]}.tar.gz"
        archive.write_bytes(b"tampered")
        result = self.recover(self.pin)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("archive digest mismatch", result.stderr)

    def test_refuses_changed_source_pins_in_manifest_only_commit(self):
        self.git("checkout", "-q", "--detach", self.build)
        manifest = self.repo / "release-manifest.yaml"
        text = manifest.read_text().replace("0" * 64, self.digest).replace("3f1a2b4c5d6e7f8091a2b3c4d5e6f708192a3b4c", "a" * 40)
        manifest.write_text(text)
        self.git("add", ".")
        self.git("commit", "-qm", "bad pin")
        result = self.recover()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("more than the launcher digest", result.stderr)

    def test_recovery_works_with_depth_two_and_rejects_missing_pin(self):
        shallow = Path(self.temp.name) / "shallow"
        subprocess.run(["git", "clone", "-q", "--depth=2", self.repo.as_uri(), str(shallow)], check=True)
        result = subprocess.run([sys.executable, str(SCRIPT), str(shallow), "HEAD", str(self.evidence), VERSION],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), self.pin)
        missing = self.recover("f" * 40)
        self.assertNotEqual(missing.returncode, 0)

    def test_refuses_disagreeing_build_receipts(self):
        receipt_path = next(self.evidence.glob("*.identity.json"))
        receipt = json.loads(receipt_path.read_text())
        receipt["sourceCommit"] = "f" * 40
        receipt_path.write_text(json.dumps(receipt))
        result = self.recover()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("identities disagree", result.stderr)

    def test_no_repin_needed_when_build_already_has_genuine_digest(self):
        # Both published receipts then identify the already-pinned build.
        for receipt_path in self.evidence.glob("*.identity.json"):
            receipt = json.loads(receipt_path.read_text())
            receipt["sourceCommit"] = self.pin
            receipt_path.write_text(json.dumps(receipt))
        result = self.recover(self.pin)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), self.pin)


class WorkflowTest(unittest.TestCase):
    def test_checkout_precedes_download_and_pin_sets_fresh_runner_author(self):
        workflow = (ROOT / ".github/workflows/needs-release.yml").read_text()
        publish = workflow.split("  publish:\n", 1)[1].split("  tap:\n", 1)[0]
        self.assertLess(publish.index("- name: Check out the release branch"),
                        publish.index("- name: Download build artifacts"))
        self.assertIn("GIT_AUTHOR_NAME:", publish)
        self.assertIn("GIT_AUTHOR_EMAIL:", publish)
        self.assertIn("git commit -q", publish)
        prepare = workflow.split("  prepare:\n", 1)[1].split("  build:\n", 1)[0]
        self.assertIn("scripta/recover-release-commit", prepare)
        self.assertIn('sha="${tag_sha}"', prepare)


if __name__ == "__main__":
    unittest.main()
