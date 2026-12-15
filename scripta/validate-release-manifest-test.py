#!/usr/bin/env python3
"""Fixture tests for faber/scripta/validate-release-manifest.

Proves D5 of component-release-streamline Stage 3: the validator accepts the
faber-onboarding Stage-2 instance shape (pinnedInputs.packs rows per
release-manifest-schema.md §6) and rejects malformed input with named
reasons; the schema JSON mirrors the documented schema section-by-section
via the shared JSON-Schema engine.
"""

from __future__ import annotations

import hashlib
import io
import importlib.machinery
import importlib.util
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("validate-release-manifest")

VALID_INSTANCE = """\
schemaVersion: "1"
manifestName: faber-release
preparedAt: 2026-08-07
releaseIntent:
  component: faber
  version: "1.5.0"
  channel: stable
  line: "1.x"
pinnedInputs:
  source:
    - name: faber
      commit: 3f1a2b4c5d6e7f8091a2b3c4d5e6f708192a3b4c
      tag: v1.5.0
    - name: radix
      commit: 5bbdbbd49c0d1e2f3a4b5c6d7e8f9001a2b3c4d5
  packs:
    - name: launcher
      component: faber
      version: "1.5.0"
      digest: sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
      compatibility: "1.x"
      license: MIT
      destination: bin/faber
    - name: core-support
      component: faber
      version: "1.5.0"
      digest: sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210
      compatibility: "1.x"
      license: MIT
      destination: share/faber/core-support/
versionSources:
  - component: faber
    manifest: Cargo.toml
    version: "1.5.0"
  - component: radix
    manifest: crates/radix/Cargo.toml
    version: "0.80.0"
exclusions:
  - component: faber
    path: crates/radix-hygiene
    reason: not release-aligned; stays 0.1.0
  - component: radix
    path: crates/radix-hygiene
    reason: not release-aligned; stays 0.1.0
publication:
  releaseTag: faber-v1.5.0
  host: faberlang/releases
  advancesGlobalLatest: true
"""


def load_module():
    loader = importlib.machinery.SourceFileLoader(
        "faber_validate_release_manifest", str(SCRIPT)
    )
    spec = importlib.util.spec_from_loader("faber_validate_release_manifest", loader)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    loader.exec_module(module)
    return module


def swap(text: str, old: str, new: str) -> str:
    assert old in text, f"fixture missing {old!r}"
    return text.replace(old, new)


class ValidateReleaseManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.module = load_module()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write_instance(self, text: str, name: str = "release-manifest.yaml") -> Path:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def run_script(self, path: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(path)],
            check=False,
            capture_output=True,
            text=True,
        )

    def errors(self, text: str) -> list[str]:
        path = self.write_instance(text)
        return self.module.validate_instance_file(path)

    def test_valid_instance_has_no_errors(self) -> None:
        self.assertEqual(self.errors(VALID_INSTANCE), [])

    def test_committed_example_validates(self) -> None:
        example = Path(__file__).resolve().parents[1] / "packaging/release" \
            / "release-manifest.example.yaml"
        self.assertTrue(example.exists(), str(example))
        res = self.run_script(example)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_valid_instance_passes_cli(self) -> None:
        path = self.write_instance(VALID_INSTANCE)
        res = self.run_script(path)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("validates", res.stdout)

    def test_expected_release_identity_cli(self) -> None:
        sha = "3f1a2b4c5d6e7f8091a2b3c4d5e6f708192a3b4c"
        other = "5bbdbbd49c0d1e2f3a4b5c6d7e8f9001a2b3c4d5"
        valid = VALID_INSTANCE.replace(other, sha)
        (self.dir / "Cargo.toml").write_text('[package]\nversion = "1.5.0"\n')
        radix = self.dir / "crates/radix/Cargo.toml"
        radix.parent.mkdir(parents=True)
        radix.write_text('[package]\nversion = "0.80.0"\n')

        def run(text: str) -> subprocess.CompletedProcess[str]:
            path = self.write_instance(text)
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(path), "--expected-version", "1.5.0",
                 "--expected-commit", sha], capture_output=True, text=True, check=False)

        self.assertEqual(run(valid).returncode, 0)
        cases = [
            (valid.replace('  version: "1.5.0"', '  version: "1.6.0"', 1),
             "releaseIntent.version"),
            (valid.replace('    version: "1.5.0"\n  - component: radix',
                           '    version: "1.6.0"\n  - component: radix'),
             "versionSources.faber.version"),
            (valid.replace(f"commit: {sha}", f"commit: {other}", 1),
             "pinnedInputs.source.faber.commit"),
            (valid.replace(f"    - name: radix\n      commit: {sha}",
                           f"    - name: radix\n      commit: {other}"),
             "pinnedInputs.source.radix.commit"),
            (valid.replace(f"    - name: radix\n      commit: {sha}\n", ""),
             "pinnedInputs.source.radix.commit"),
            (valid.replace("  releaseTag: faber-v1.5.0",
                           "  releaseTag: faber-v1.4.0"),
             "publication.releaseTag"),
            (valid.replace('      version: "1.5.0"\n      digest:',
                           '      version: "1.4.0"\n      digest:', 1),
             "pinnedInputs.packs[0].version"),
            (valid.replace("    - name: launcher", "    - name: not-launcher"),
             "pinnedInputs.packs must contain exactly one faber launcher"),
        ]
        for text, error in cases:
            with self.subTest(error=error):
                self.assertNotEqual(text, valid)
                result = run(text)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(error, result.stderr)

    def test_expected_version_reads_component_manifests(self) -> None:
        # A manifest can bump its declared version while versionSources still
        # describes the previous component versions. Read the named manifests
        # so both components (not just faber) must agree.
        faber = self.dir / "Cargo.toml"
        radix = self.dir / "crates/radix/Cargo.toml"
        radix.parent.mkdir(parents=True)
        faber.write_text('[package]\nname = "faber"\nversion = "1.5.0"\n',
                         encoding="utf-8")
        radix.write_text('[package]\nname = "radix"\nversion = "0.80.0"\n',
                         encoding="utf-8")
        path = self.write_instance(VALID_INSTANCE)

        def run() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(path),
                 "--expected-version", "1.5.0"],
                capture_output=True, text=True, check=False)

        ok = run()
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

        radix.write_text('[package]\nname = "radix"\nversion = "0.81.0"\n',
                         encoding="utf-8")
        stale = run()
        self.assertEqual(stale.returncode, 1, stale.stdout + stale.stderr)
        self.assertIn("versionSources.radix.version does not match "
                      "crates/radix/Cargo.toml", stale.stderr)

        radix.write_text('[package]\nname = "radix"\nversion = "0.80.0"\n',
                         encoding="utf-8")
        faber.write_text('[package]\nname = "faber"\nversion = "1.6.0"\n',
                         encoding="utf-8")
        stale = run()
        self.assertEqual(stale.returncode, 1, stale.stdout + stale.stderr)
        self.assertIn("versionSources.faber.version does not match Cargo.toml",
                      stale.stderr)

        faber.write_text('[package]\nversion = "1.5.0"\n', encoding="utf-8")
        radix.unlink()
        missing = run()
        self.assertEqual(missing.returncode, 1, missing.stdout + missing.stderr)
        self.assertIn("versionSources.radix.manifest: cannot read [package] version "
                      "from crates/radix/Cargo.toml", missing.stderr)

        radix.write_bytes(b"\xff")
        unreadable = run()
        self.assertEqual(unreadable.returncode, 1, unreadable.stdout + unreadable.stderr)
        self.assertIn("versionSources.radix.manifest: cannot read [package] version "
                      "from crates/radix/Cargo.toml", unreadable.stderr)

    def test_releasing_commit_must_carry_the_manifest(self) -> None:
        git = shutil.which("git")
        if git is None:
            self.skipTest("git is not available")
        repo = self.dir / "repo"
        repo.mkdir()
        manifest = repo / "release-manifest.yaml"
        manifest.write_text(VALID_INSTANCE, encoding="utf-8")
        (repo / "unrelated.txt").write_text("base\n", encoding="utf-8")

        def run(*args: str) -> str:
            done = subprocess.run([git, "-C", str(repo), *args], check=True,
                                  capture_output=True, text=True)
            return done.stdout.strip()

        def validate(sha: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(manifest),
                 "--releasing-commit", sha], check=False,
                capture_output=True, text=True)

        run("init", "-q")
        run("config", "user.email", "test@example.test")
        run("config", "user.name", "Release Test")
        run("add", "-A")
        run("commit", "-qm", "root")

        # A root commit carries the manifest when its tree contains it.
        result = validate(run("rev-parse", "HEAD"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        # A bare post-release fix commit does not carry the manifest.
        (repo / "unrelated.txt").write_text("fix\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "fix")
        result = validate(run("rev-parse", "HEAD"))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("does not carry release-manifest.yaml", result.stderr)

        # The commit that updates the pins is the release commit.
        manifest.write_text(
            VALID_INSTANCE.replace("2026-08-07", "2026-08-08"), encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "pin")
        result = validate(run("rev-parse", "HEAD"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        # A version-only edit must not carry either old source pin forward.
        next_version = VALID_INSTANCE.replace("1.5.0", "1.6.0")
        manifest.write_text(next_version, encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "stale pins")
        result = validate(run("rev-parse", "HEAD"))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("pinnedInputs.source.faber.commit unchanged", result.stderr)
        self.assertIn("pinnedInputs.source.radix.commit unchanged", result.stderr)

        # Updating only one source still refuses the other stale pin.
        run("reset", "--soft", "HEAD^")
        next_version = next_version.replace(
            "3f1a2b4c5d6e7f8091a2b3c4d5e6f708192a3b4c", "a" * 40)
        manifest.write_text(next_version, encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "one stale pin")
        result = validate(run("rev-parse", "HEAD"))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("pinnedInputs.source.faber.commit unchanged", result.stderr)
        self.assertIn("pinnedInputs.source.radix.commit unchanged", result.stderr)

        run("reset", "--soft", "HEAD^")
        next_version = next_version.replace(
            "5bbdbbd49c0d1e2f3a4b5c6d7e8f9001a2b3c4d5", "b" * 40)
        manifest.write_text(next_version, encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "fresh pins")
        result = validate(run("rev-parse", "HEAD"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        missing = next_version.replace(
            "    - name: radix\n      commit: " + "b" * 40 + "\n", "")
        manifest.write_text(missing, encoding="utf-8")
        result = validate(run("rev-parse", "HEAD"))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("pinnedInputs.source.radix must occur exactly once", result.stderr)
        manifest.write_text(next_version, encoding="utf-8")

        # A commit the checkout does not have (a shallow clone) is exit 2.
        absent = "0" * 40
        result = validate(absent)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("cannot resolve releasing commit", result.stderr)

        # Outside a repository the cross-check cannot run at all.
        loose = self.dir / "loose"
        loose.mkdir()
        loose_manifest = loose / "release-manifest.yaml"
        loose_manifest.write_text(VALID_INSTANCE, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(loose_manifest),
             "--releasing-commit", run("rev-parse", "HEAD")], check=False,
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("needs a git repository", result.stderr)

    def test_launcher_archives_validate_actual_payload_before_publication(self) -> None:
        manifest = self.dir / "release-manifest.yaml"
        digest = hashlib.sha256(b"built launcher").hexdigest()
        manifest.write_text(VALID_INSTANCE.replace("0123456789abcdef" * 4, digest), encoding="utf-8")

        def archive(name: str, data: bytes, member: str = "bin/faber") -> Path:
            path = self.dir / name
            with tarfile.open(path, "w:gz") as tar:
                entry = tarfile.TarInfo(member)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
            return path

        linux = archive("linux.tar.gz", b"built launcher")
        mac = archive("mac.tar.gz", b"other architecture")

        def validate(*paths: Path) -> subprocess.CompletedProcess[str]:
            args = [part for path in paths for part in ("--launcher-archive", str(path))]
            return subprocess.run([sys.executable, str(SCRIPT), str(manifest), *args],
                                  capture_output=True, text=True)

        self.assertEqual(validate(linux, mac).returncode, 0)
        tampered = archive("tampered.tar.gz", b"modified launcher")
        result = validate(tampered, mac)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("does not match any built launcher", result.stderr)
        missing = archive("missing.tar.gz", b"built launcher", "bin/not-faber")
        result = validate(linux, missing)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("exactly one regular bin/faber", result.stderr)
        result = validate(linux, self.dir / "unavailable.tar.gz")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("cannot read launcher archive", result.stderr)
        link = self.dir / "link.tar.gz"
        with tarfile.open(link, "w:gz") as tar:
            entry = tarfile.TarInfo("bin/faber")
            entry.type = tarfile.SYMTYPE
            entry.linkname = "elsewhere"
            tar.addfile(entry)
        self.assertIn("exactly one regular bin/faber", validate(link).stderr)
        duplicate = self.dir / "duplicate.tar.gz"
        with tarfile.open(duplicate, "w:gz") as tar:
            for data in (b"built launcher", b"tampered"):
                entry = tarfile.TarInfo("bin/faber")
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
        self.assertIn("exactly one regular bin/faber", validate(duplicate).stderr)

    def test_placeholder_digest_is_provisional_until_publication(self) -> None:
        # Preparation writes the zero placeholder when the tracking issue supplies
        # no digest. Identity validation accepts that provisional pin; only the
        # publication gate (--launcher-archive) refuses it by name.
        sha = "3f1a2b4c5d6e7f8091a2b3c4d5e6f708192a3b4c"
        other = "5bbdbbd49c0d1e2f3a4b5c6d7e8f9001a2b3c4d5"
        placeholder = (VALID_INSTANCE.replace(other, sha)
                       .replace("0123456789abcdef" * 4, "0" * 64))
        (self.dir / "Cargo.toml").write_text('[package]\nversion = "1.5.0"\n')
        radix = self.dir / "crates/radix/Cargo.toml"
        radix.parent.mkdir(parents=True)
        radix.write_text('[package]\nversion = "0.80.0"\n')
        path = self.write_instance(placeholder)
        ok = subprocess.run(
            [sys.executable, str(SCRIPT), str(path),
             "--expected-version", "1.5.0", "--expected-commit", sha],
            check=False, capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        archive = self.dir / "built.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            entry = tarfile.TarInfo("bin/faber")
            entry.size = len(b"built launcher")
            tar.addfile(entry, io.BytesIO(b"built launcher"))
        res = subprocess.run(
            [sys.executable, str(SCRIPT), str(path), "--launcher-archive", str(archive)],
            check=False, capture_output=True, text=True)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("zero placeholder", res.stderr)
        self.assertIn("publication needs a digest pinned from built launcher bytes", res.stderr)

    def test_source_identity_squash_retry_and_merge(self) -> None:
        git = shutil.which("git")
        repo = self.dir / "identity"
        repo.mkdir()

        def run(*args: str) -> str:
            return subprocess.run([git, "-C", str(repo), *args], check=True,
                                  capture_output=True, text=True).stdout.strip()

        def validate() -> subprocess.CompletedProcess[str]:
            return subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                   "--source-identity", "HEAD"],
                                  capture_output=True, text=True, check=False)

        run("init", "-q")
        run("config", "user.email", "test@example.test")
        run("config", "user.name", "Test")
        (repo / "source").write_text("base\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "base")
        base = run("rev-parse", "HEAD")
        main = run("branch", "--show-current")
        run("checkout", "-qb", "release")
        manifest = repo / "release-manifest.yaml"
        good = VALID_INSTANCE.replace("3f1a2b4c5d6e7f8091a2b3c4d5e6f708192a3b4c", base).replace(
            "5bbdbbd49c0d1e2f3a4b5c6d7e8f9001a2b3c4d5", base)
        manifest.write_text(good, encoding="utf-8")
        (repo / "Cargo.lock").write_text("release\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "release")
        prepared = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                   "--prepared-base", base], capture_output=True, text=True)
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        invalid = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                  "--prepared-base", "a" * 40], capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2, invalid.stderr)
        (repo / "source").write_text("unintended source change\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "unexpected source")
        invalid = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                  "--prepared-base", base], capture_output=True, text=True)
        self.assertIn("outside the pinned source base", invalid.stderr)
        run("checkout", "-q", main)
        run("branch", "good-release", "release^")
        run("merge", "--squash", "good-release")
        run("commit", "-qm", "squashed release")
        self.assertEqual(validate().returncode, 0, validate().stderr)
        missing = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                  "--source-identity", "f" * 40],
                                 capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2, missing.stderr)
        self.assertIn("cannot resolve releasing commit", missing.stderr)
        run("commit", "--allow-empty", "-qm", "retry")
        self.assertEqual(validate().returncode, 0, validate().stderr)
        (repo / "source").write_text("fix\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "fix")
        self.assertIn("release tree changed", validate().stderr)
        # Updated versions and arbitrary, resolvable old pins do not prove identity.
        stale = good.replace("1.5.0", "1.6.0")
        manifest.write_text(stale, encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "bad pin")
        self.assertIn("does not match release base", validate().stderr)
        # One stale row must not hide behind a correct row.
        current_base = run("rev-parse", "HEAD")
        mixed = good.replace(base, current_base, 1).replace(base, "a" * 40)
        manifest.write_text(mixed, encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "one stale pin")
        result = validate()
        self.assertNotIn("source.faber.commit does not match", result.stderr)
        self.assertIn("source.radix.commit does not match", result.stderr)
        run("checkout", "-qb", "merge-target", base)
        run("merge", "--no-ff", "-qm", "merge release", "good-release")
        self.assertEqual(validate().returncode, 0, validate().stderr)
        (repo / "other").write_text("drift\n", encoding="utf-8")
        run("checkout", "-qb", "diverged", base)
        run("add", "-A")
        run("commit", "-qm", "main advanced")
        run("merge", "--no-ff", "-qm", "merge stale release", "good-release")
        self.assertIn("release branch is not based", validate().stderr)
        shallow = self.dir / "shallow-identity"
        subprocess.run([git, "clone", "-q", "--depth", "1", f"file://{repo}",
                        str(shallow)], check=True, capture_output=True, text=True)
        result = subprocess.run([sys.executable, str(SCRIPT),
                                 str(shallow / "release-manifest.yaml"),
                                 "--source-identity", "HEAD"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("complete checkout", result.stderr)

    def test_prepared_base_accepts_refreshed_branch_after_main_merge(self) -> None:
        git = shutil.which("git")
        repo = self.dir / "refresh"
        repo.mkdir()

        def run(*args: str) -> str:
            return subprocess.run([git, "-C", str(repo), *args], check=True,
                                  capture_output=True, text=True).stdout.strip()

        run("init", "-q")
        run("config", "user.email", "test@example.test")
        run("config", "user.name", "Test")
        (repo / "source").write_text("base\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "base")
        main = run("branch", "--show-current")
        base = run("rev-parse", "HEAD")
        run("checkout", "-qb", "release")
        manifest = repo / "release-manifest.yaml"
        def manifest_at(sha: str) -> str:
            return VALID_INSTANCE.replace("3f1a2b4c5d6e7f8091a2b3c4d5e6f708192a3b4c", sha).replace(
                "5bbdbbd49c0d1e2f3a4b5c6d7e8f9001a2b3c4d5", sha)
        manifest.write_text(manifest_at(base), encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "prepare")
        run("checkout", "-q", main)
        (repo / "source").write_text("fixed on main\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "fix")
        new_base = run("rev-parse", "HEAD")
        run("checkout", "-q", "release")
        run("merge", "--no-ff", "-qm", "refresh main", main)
        manifest.write_text(manifest_at(new_base), encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "refresh pins")
        result = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                 "--prepared-base", new_base],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        # Publish validates --source-identity on the refreshed release branch
        # before merging back to main.
        result = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                 "--source-identity", "HEAD"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        # Negative controls on a retried release branch:
        # 1. Stale pins still pointing at the pre-merge base must fail.
        refreshed_head = run("rev-parse", "HEAD")
        run("checkout", "-qb", "stale-retry", "HEAD~1")
        manifest.write_text(
            manifest_at(base).replace("2026-08-07", "2026-08-08"),
            encoding="utf-8",
        )
        run("add", "-A")
        run("commit", "-qm", "stale pins")
        stale = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                "--source-identity", "HEAD"],
                               capture_output=True, text=True)
        self.assertEqual(stale.returncode, 1, stale.stdout + stale.stderr)
        self.assertIn(f"does not match release base {new_base}", stale.stderr)
        # 2. A non-release source edit on the retried branch must fail.
        run("checkout", "-qb", "dirty-retry", "HEAD~1")
        (repo / "source").write_text("sneaky\n", encoding="utf-8")
        manifest.write_text(manifest_at(new_base), encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "dirty retry")
        dirty = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                "--source-identity", "HEAD"],
                               capture_output=True, text=True)
        self.assertEqual(dirty.returncode, 1, dirty.stdout + dirty.stderr)
        self.assertIn("outside the pinned source base", dirty.stderr)
        # 3. Merging the refreshed branch into main still passes --source-identity,
        #    and cutting a new version directly atop that merge commit pins the
        #    merge commit itself rather than its second parent.
        run("checkout", "-q", main)
        run("merge", "--no-ff", "-qm", "release merge", refreshed_head)
        result = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                 "--source-identity", "HEAD"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        merge_head = run("rev-parse", "HEAD")
        run("checkout", "-qb", "next-release")
        next_manifest = manifest_at(merge_head).replace("1.5.0", "1.6.0")
        manifest.write_text(next_manifest, encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "prepare 1.6.0")
        next_res = subprocess.run([sys.executable, str(SCRIPT), str(manifest),
                                   "--source-identity", "HEAD"],
                                  capture_output=True, text=True)
        self.assertEqual(next_res.returncode, 0, next_res.stderr)

    def test_root_commit_must_carry_the_manifest(self) -> None:
        git = shutil.which("git")
        if git is None:
            self.skipTest("git is not available")
        repo = self.dir / "root-repo"
        repo.mkdir()
        (repo / "unrelated.txt").write_text("base\n", encoding="utf-8")

        def run(*args: str) -> str:
            done = subprocess.run([git, "-C", str(repo), *args], check=True,
                                  capture_output=True, text=True)
            return done.stdout.strip()

        run("init", "-q")
        run("config", "user.email", "test@example.test")
        run("config", "user.name", "Release Test")
        run("add", "-A")
        run("commit", "-qm", "root")

        # The root commit is a genuine root, but its tree lacks the manifest.
        manifest = repo / "release-manifest.yaml"
        manifest.write_text(VALID_INSTANCE, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(manifest),
             "--releasing-commit", run("rev-parse", "HEAD")], check=False,
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("does not carry release-manifest.yaml", result.stderr)

    def test_missing_parent_is_not_a_root_commit(self) -> None:
        git = shutil.which("git")
        if git is None:
            self.skipTest("git is not available")
        source = self.dir / "source"
        source.mkdir()
        manifest = source / "release-manifest.yaml"
        manifest.write_text(VALID_INSTANCE, encoding="utf-8")

        def run(*args: str) -> str:
            done = subprocess.run([git, "-C", str(source), *args], check=True,
                                  capture_output=True, text=True)
            return done.stdout.strip()

        run("init", "-q")
        run("config", "user.email", "test@example.test")
        run("config", "user.name", "Release Test")
        run("add", "-A")
        run("commit", "-qm", "root")
        (source / "unrelated.txt").write_text("fix\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-qm", "tip")

        # A depth-1 checkout has the tip commit but not its parent. That is
        # missing history, not a root commit, so the check must fail closed.
        shallow = self.dir / "shallow"
        subprocess.run([git, "clone", "-q", "--depth", "1",
                        f"file://{source}", str(shallow)], check=True,
                       capture_output=True, text=True)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(shallow / "release-manifest.yaml"),
             "--releasing-commit", "HEAD"], check=False,
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("parent of releasing commit", result.stderr)

    def test_json_instance_is_accepted(self) -> None:
        data = self.module.parse_manifest(VALID_INSTANCE)
        path = self.write_instance(json.dumps(data, indent=2), "instance.json")
        res = self.run_script(path)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_missing_required_top_level_field(self) -> None:
        errors = self.errors(swap(VALID_INSTANCE,
                                  "  releaseTag: faber-v1.5.0\n", ""))
        self.assertTrue(any("publication" in e and "releaseTag" in e for e in errors),
                        errors)

    def test_bad_channel_rejected(self) -> None:
        errors = self.errors(swap(VALID_INSTANCE, "  channel: stable",
                                  "  channel: nightly"))
        self.assertTrue(any("channel" in e for e in errors), errors)

    def test_bad_digest_shape_rejected(self) -> None:
        errors = self.errors(swap(
            VALID_INSTANCE,
            "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "sha256:tooshort"))
        self.assertTrue(any("digest" in e for e in errors), errors)

    def test_wrong_schema_version_rejected(self) -> None:
        errors = self.errors(swap(VALID_INSTANCE, 'schemaVersion: "1"',
                                  'schemaVersion: "2"'))
        self.assertTrue(any("schemaVersion" in e for e in errors), errors)

    def test_boolean_as_string_rejected(self) -> None:
        errors = self.errors(swap(VALID_INSTANCE,
                                  "  advancesGlobalLatest: true",
                                  "  advancesGlobalLatest: \"true\""))
        self.assertTrue(any("boolean" in e for e in errors), errors)

    def test_additional_property_rejected(self) -> None:
        errors = self.errors(swap(VALID_INSTANCE,
                                  "  channel: stable",
                                  "  channel: stable\n  sneaky: yes"))
        self.assertTrue(any("additional property" in e for e in errors), errors)

    def test_malformed_yaml_rejected(self) -> None:
        bad = swap(VALID_INSTANCE, "pinnedInputs:", "\tpinnedInputs:")
        errors = self.errors(bad)
        self.assertTrue(any("malformed" in e for e in errors), errors)

    def test_commit_sha_short_form_accepted(self) -> None:
        # Short-form SHAs (7+ hex) are valid pins.
        text = swap(VALID_INSTANCE, "5bbdbbd49c0d1e2f3a4b5c6d7e8f9001a2b3c4d5",
                    "5bbdbbd")
        self.assertEqual(self.errors(text), [])

    def test_non_input_source_rows_are_rejected(self) -> None:
        text = swap(
            VALID_INSTANCE,
            "  packs:",
            "    - name: cista\n"
            "      commit: 99acb1e2f3a4b5c6d7e8f90a1b2c3d4e5f607182\n"
            "  packs:",
        )
        errors = self.errors(text)
        self.assertTrue(any("cista" in error and "expected one of" in error for error in errors),
                        errors)

    def test_hosts_source_row_is_rejected(self) -> None:
        # Radix is the single source repository; hosts is no longer a pin.
        text = swap(
            VALID_INSTANCE,
            "  packs:",
            "    - name: hosts\n"
            "      commit: ced40f81a2b3c4d5e6f708192a3b4c5d6e7f8091\n"
            "  packs:",
        )
        errors = self.errors(text)
        self.assertTrue(any("hosts" in error and "expected one of" in error for error in errors),
                        errors)

    def test_missing_file_returns_exit_2(self) -> None:
        res = self.run_script(self.dir / "does-not-exist.yaml")
        self.assertEqual(res.returncode, 2)

    def test_invalid_instance_returns_exit_1_with_reasons(self) -> None:
        path = self.write_instance(swap(VALID_INSTANCE, "  channel: stable",
                                        "  channel: nightly"))
        res = self.run_script(path)
        self.assertEqual(res.returncode, 1)
        self.assertIn("channel", res.stderr)

    def test_pack_row_missing_field_rejected(self) -> None:
        text = swap(VALID_INSTANCE, "      license: MIT\n", "")
        errors = self.errors(text)
        self.assertTrue(any("license" in e for e in errors), errors)

    def test_unsupported_schema_keyword_hard_fails(self) -> None:
        # head-cxo RR-2: silent ignore is a hard error. A $ref anywhere in
        # the schema fails with a named keyword, even for a valid instance.
        schema = self.module.load_schema()
        schema["$ref"] = "#/$defs/anything"
        schema_path = self.dir / "ref.schema.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        instance_path = self.write_instance(VALID_INSTANCE)
        errors = self.module.validate_instance_file(instance_path, schema_path)
        self.assertTrue(
            any("unsupported schema keyword" in e and "'$ref'" in e
                for e in errors),
            errors,
        )

    def test_unsupported_schema_keyword_nested_names_path(self) -> None:
        # The gate is schema-driven and names the offending keyword + path.
        schema = self.module.load_schema()
        schema["properties"]["preparedAt"]["minimum"] = "2026-01-01"
        schema_path = self.dir / "minimum.schema.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        instance_path = self.write_instance(VALID_INSTANCE)
        errors = self.module.validate_instance_file(instance_path, schema_path)
        self.assertTrue(
            any("unsupported schema keyword" in e and "'minimum'" in e
                and "preparedAt" in e for e in errors),
            errors,
        )

    def test_unsupported_schema_keyword_cli_exit_1(self) -> None:
        schema = self.module.load_schema()
        schema["properties"]["preparedAt"]["minLength"] = 10
        schema_path = self.dir / "minlength.schema.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        path = self.write_instance(VALID_INSTANCE)
        res = subprocess.run(
            [sys.executable, str(SCRIPT), str(path), "--schema", str(schema_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("unsupported schema keyword", res.stderr)
        self.assertIn("minLength", res.stderr)

    def test_schema_section_anchors(self) -> None:
        # Section-by-section mapping guard: the schema JSON carries the §2–§7
        # decisions. Assert the decisions the docs pin.
        schema = self.module.load_schema()
        self.assertEqual(schema["properties"]["schemaVersion"]["const"], "1")
        self.assertEqual(schema["properties"]["manifestName"]["const"], "faber-release")
        self.assertEqual(schema["properties"]["pinnedInputs"]["required"],
                         ["source", "packs"])
        source_names = schema["properties"]["pinnedInputs"]["properties"]["source"] \
                           ["items"]["properties"]["name"]["enum"]
        self.assertEqual(source_names, ["faber", "radix"])
        pack_req = schema["properties"]["pinnedInputs"]["properties"]["packs"] \
                       ["items"]["required"]
        self.assertEqual(pack_req, ["name", "component", "version", "digest",
                                    "compatibility", "license", "destination"])
        self.assertEqual(schema["properties"]["publication"]["properties"]["host"]["const"],
                         "faberlang/releases")
        channel = schema["properties"]["releaseIntent"]["properties"]["channel"]["enum"]
        self.assertEqual(channel, ["development", "candidate", "stable", "lts",
                                   "hotfix"])


if __name__ == "__main__":
    unittest.main()
