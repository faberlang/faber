#!/usr/bin/env python3
"""Exercise the genuine launcher-digest evidence step and the release route.

The unit cases drive `scripta/launcher-digest` — the needs-release publish
job's digest producer — against built-archive fixtures and refuse every
disagreement between receipts, archives and launcher bytes. The route case
replays the whole two-phase bump-PR automation against a scratch git
repository with the real scripts: a tracking issue without a digest prepares
the placeholder manifest and passes `--prepared-base`, publication refuses
the placeholder, the built-launcher evidence re-pins the manifest in a
manifest-only commit, the published archives validate, and the merged
release PR passes the `--source-identity` gate release-faber.yml enforces
on main. The release-meta entry shapes replay too: an issue-supplied genuine
digest publishes without any re-pin, and a wrong supplied digest is refused
at publication and repaired from the built launcher bytes before anything
is public.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripta/launcher-digest"
VERSION = "1.32.0"
BASE_VERSION = "1.31.0"
TARGETS = ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu")


def make_dist(dist: Path, version: str, build_sha: str,
              payloads: dict[str, bytes] | None = None) -> dict[str, bytes]:
    """Write two native archives plus identity receipts like locked-release-build."""
    dist.mkdir(parents=True, exist_ok=True)
    launchers: dict[str, bytes] = {}
    for target in TARGETS:
        payload = (payloads or {}).get(target) or f"launcher bytes for {target}".encode()
        launchers[target] = payload
        name = f"faber-v{version}-{target}.tar.gz"
        archive = dist / name
        with tarfile.open(archive, "w:gz") as tar:
            info = tarfile.TarInfo("bin/faber")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        receipt = {
            "schemaVersion": 1,
            "component": "faber",
            "version": version,
            "target": target,
            "sourceCommit": build_sha,
            "archive": name,
            "archiveSha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "binarySha256": hashlib.sha256(payload).hexdigest(),
            "verification": "dev-kit verification and release archive smoke test passed",
        }
        (dist / (name.removesuffix(".tar.gz") + ".identity.json")).write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return launchers


def run_digest(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args],
                          capture_output=True, text=True)


class LauncherDigestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dist = Path(self.temp.name) / "dist"
        self.launchers = make_dist(self.dist, VERSION, "b" * 40)

    def first_sorted_target(self) -> str:
        return sorted(TARGETS)[0]

    def test_pins_first_sorted_targets_launcher_digest(self) -> None:
        result = run_digest(str(self.dist), VERSION, "b" * 40)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = hashlib.sha256(self.launchers[self.first_sorted_target()]).hexdigest()
        other = hashlib.sha256(self.launchers[TARGETS[1]]).hexdigest()
        self.assertNotEqual(expected, other)
        self.assertEqual(result.stdout.strip(), "sha256:" + expected)

    def test_refuses_receipt_not_from_this_build(self) -> None:
        path = next(self.dist.glob("*.identity.json"))
        receipt = json.loads(path.read_text())
        receipt["sourceCommit"] = "c" * 40
        path.write_text(json.dumps(receipt))
        result = run_digest(str(self.dist), VERSION, "b" * 40)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("identity receipt is not from this build", result.stderr)

    def test_refuses_version_mismatch(self) -> None:
        path = next(self.dist.glob("*.identity.json"))
        receipt = json.loads(path.read_text())
        receipt["version"] = BASE_VERSION
        path.write_text(json.dumps(receipt))
        result = run_digest(str(self.dist), VERSION, "b" * 40)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("identity receipt is not from this build", result.stderr)

    def test_refuses_tampered_archive_bytes(self) -> None:
        archive = self.dist / f"faber-v{VERSION}-{TARGETS[0]}.tar.gz"
        archive.write_bytes(b"tampered")
        result = run_digest(str(self.dist), VERSION, "b" * 40)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("archive bytes do not match the receipt", result.stderr)

    def test_refuses_launcher_bytes_that_disagree_with_receipt(self) -> None:
        path = next(self.dist.glob("*.identity.json"))
        receipt = json.loads(path.read_text())
        receipt["binarySha256"] = "d" * 64
        path.write_text(json.dumps(receipt))
        result = run_digest(str(self.dist), VERSION, "b" * 40)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("launcher bytes do not match the receipt", result.stderr)

    def test_refuses_wrong_receipt_count(self) -> None:
        for expected_count in (1, 3):
            with self.subTest(receipts=expected_count):
                extra = tempfile.TemporaryDirectory()
                self.addCleanup(extra.cleanup)
                dist = Path(extra.name) / "dist"
                make_dist(dist, VERSION, "b" * 40)
                receipts = sorted(dist.glob("*.identity.json"))
                if expected_count == 1:
                    receipts[0].unlink()
                else:
                    shutil.copy2(receipts[0], dist / "extra.identity.json")
                result = run_digest(str(dist), VERSION, "b" * 40)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"found {expected_count}", result.stderr)

    def test_refuses_archive_without_regular_launcher(self) -> None:
        path = next(self.dist.glob("*.identity.json"))
        receipt = json.loads(path.read_text())
        archive = self.dist / receipt["archive"]
        archive.write_bytes(b"")
        with tarfile.open(archive, "w:gz") as tar:
            info = tarfile.TarInfo("bin/faber")
            info.type = tarfile.DIRTYPE
            tar.addfile(info)
        receipt["archiveSha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        path.write_text(json.dumps(receipt))
        result = run_digest(str(self.dist), VERSION, "b" * 40)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected exactly one regular bin/faber", result.stderr)

    def test_refuses_missing_archive(self) -> None:
        for archive in self.dist.glob("*.tar.gz"):
            archive.unlink()
        result = run_digest(str(self.dist), VERSION, "b" * 40)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("archive missing or unreadable", result.stderr)

    def test_usage_errors(self) -> None:
        self.assertEqual(run_digest().returncode, 2)
        result = run_digest(str(Path(self.temp.name) / "absent"), VERSION, "b" * 40)
        self.assertEqual(result.returncode, 2)
        self.assertIn("not found", result.stderr)


class PinStepWiringTest(unittest.TestCase):
    """The publish job's pin step must drive the tested script, not inline code."""

    def test_pin_step_calls_launcher_digest_and_commits_the_manifest_only(self) -> None:
        workflow = (ROOT / ".github/workflows/needs-release.yml").read_text()
        publish = workflow.split("  publish:\n", 1)[1].split("  tap:\n", 1)[0]
        pin = publish.split("Pin the launcher digest", 1)[1].split(
            "- name: Check out release notes", 1)[0]
        self.assertIn("python3 scripta/validate-release-manifest release-manifest.yaml", pin)
        self.assertIn('--expected-version "$VERSION" --source-identity "$BUILD_SHA"', pin)
        self.assertIn('python3 scripta/launcher-digest dist "$VERSION" "$BUILD_SHA"', pin)
        self.assertNotIn("<<'PY'", pin)
        self.assertIn("git add release-manifest.yaml", pin)
        self.assertIn('git commit -q -m "Pin the Faber v${VERSION} launcher digest"', pin)
        self.assertIn("git push -q", pin)
        self.assertIn("--launcher-archive", publish)

    def test_publish_path_validates_release_version_before_going_public(self) -> None:
        workflow = (ROOT / ".github/workflows/needs-release.yml").read_text()
        publish = workflow.split("  publish:\n", 1)[1].split("  tap:\n", 1)[0]
        checkout = publish.split("Check out the release branch", 1)[1].split(
            "      - name:", 1)[0]
        self.assertIn("fetch-depth: 0", checkout)
        notes = publish.split("Check out release notes", 1)[1].split(
            "      - name:", 1)[0]
        self.assertIn("crates/faber/Cargo.toml", notes)
        self.assertIn("crates/radix/Cargo.toml", notes)
        publish_step = publish.split("- name: Publish release", 1)[1].split(
            "- name: Tag the release commit", 1)[0]
        self.assertIn('python3 radix/scripta/validate-release-manifest radix/release-manifest.yaml', publish_step)
        self.assertIn('--expected-version "$VERSION"', publish_step)
        self.assertIn("--launcher-archive", publish_step)


class RouteRepoMixin:
    """A scratch git repository seeded for needs-release route replays."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "repo"
        self.repo.mkdir()

    def git(self, *args: str) -> str:
        result = subprocess.run(["git", "-C", str(self.repo), *args],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise AssertionError(f"git {args} failed: {result.stderr}")
        return result.stdout.strip()

    def script(self, script: str, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(self.repo / "scripta" / script), *args],
                              cwd=self.repo, capture_output=True, text=True)

    def validate(self, *args: str) -> subprocess.CompletedProcess[str]:
        return self.script("validate-release-manifest", "release-manifest.yaml", *args)

    def seed_release_tree(self) -> None:
        crates = self.repo / "crates/faber"
        crates.mkdir(parents=True)
        (crates / "Cargo.toml").write_text(
            f'[package]\nname = "faber"\nversion = "{BASE_VERSION}"\nedition = "2024"\n\n'
            f'[dependencies]\nother = {{ version = "{BASE_VERSION}" }}\n', encoding="utf-8")
        (self.repo / "Cargo.lock").write_text(
            f'[[package]]\nname = "other"\nversion = "{BASE_VERSION}"\n\n'
            f'[[package]]\nname = "faber"\nversion = "{BASE_VERSION}"\n', encoding="utf-8")
        public = self.repo / "packaging/public"
        public.mkdir(parents=True)
        (public / "README.md").write_text(
            f"[Faber {BASE_VERSION}](https://github.com/faberlang/releases/releases/tag/faber-v{BASE_VERSION}).\n"
            f'  | sh -s -- --version {BASE_VERSION} --prefix "$HOME/.local"\n'
            f"shasum -a 256 -c faber-v{BASE_VERSION}-aarch64-apple-darwin.tar.gz.sha256\n", encoding="utf-8")
        (public / "install.sh").write_text(
            f'#   curl -fsSL .../install.sh | sh -s -- --version {BASE_VERSION} --prefix "$HOME/.faber"\n'
            f'    *) echo "error: --version must look like {BASE_VERSION} (got ${{VERSION}})" >&2; exit 2 ;;\n',
            encoding="utf-8")
        radix = self.repo / "crates/radix/Cargo.toml"
        radix.parent.mkdir(parents=True)
        radix.write_text('[package]\nname = "radix"\nversion = "0.84.0"\n', encoding="utf-8")
        (self.repo / "scripta").mkdir()
        for name in ("generate-release-manifest", "validate-release-manifest",
                     "prepare-release-branch", "launcher-digest"):
            shutil.copy2(ROOT / "scripta" / name, self.repo / "scripta" / name)
        schema = self.repo / "packaging/release/release-manifest.schema.json"
        schema.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "packaging/release/release-manifest.schema.json", schema)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "test@example.test")
        self.git("config", "user.name", "Test")
        self.git("add", "-A")
        self.git("commit", "-qm", "base")

    def manifest_text(self) -> str:
        return (self.repo / "release-manifest.yaml").read_text(encoding="utf-8")


class TwoPhaseRouteTest(RouteRepoMixin, unittest.TestCase):
    """Replay the needs-release prepare -> pin -> publish -> merge-back route."""

    def test_route_pins_genuine_evidence_and_passes_the_release_gate(self) -> None:
        self.seed_release_tree()
        base = self.git("rev-parse", "HEAD")

        # Phase 1, prepare job: parse a tracking issue that carries no digest.
        # The issue body and extracted notes live outside the repo, like the
        # workflow's $RUNNER_TEMP, so the release commit carries only release
        # files.
        body = Path(self.temp.name) / "issue-body.md"
        body.write_text(
            "Cut the next release.\n\n"
            "<!-- release-notes-start -->\n"
            f"# Faber v{VERSION}\n\n- Genuine digest evidence route proof.\n"
            "<!-- release-notes-end -->\n", encoding="utf-8")
        notes = Path(self.temp.name) / "issue-notes.md"
        parsed = self.script("prepare-release-branch", "--parse-issue",
                             "--title", f"Release Faber v{VERSION}",
                             "--body-file", str(body), "--notes-out", str(notes))
        self.assertEqual(parsed.returncode, 0, parsed.stderr)
        info = json.loads(parsed.stdout)
        self.assertEqual(info["version"], VERSION)
        self.assertEqual(info["launcher_digest"], "sha256:" + "0" * 64)
        self.assertTrue(info["has_notes"])

        self.git("checkout", "-qb", f"release/v{VERSION}")
        prepared = self.script("prepare-release-branch", "--repo", ".",
                               "--version", VERSION, "--base-sha", base,
                               "--notes-file", str(notes))
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        self.git("add", "-A")
        self.git("commit", "-qm", f"Release Faber v{VERSION}")
        rel = self.git("rev-parse", "HEAD")

        # The prepare job's gate accepts the placeholder manifest on the branch.
        gate = self.validate("--expected-version", VERSION, "--prepared-base", base)
        self.assertEqual(gate.returncode, 0, gate.stderr)
        self.assertIn("commit: " + base, self.manifest_text())

        dist = Path(self.temp.name) / "dist"
        launchers = make_dist(dist, VERSION, rel)

        # Publication refuses the provisional placeholder before the re-pin.
        refused = self.validate("--launcher-archive", str(next(dist.glob("*.tar.gz"))))
        self.assertEqual(refused.returncode, 1, refused.stderr)
        self.assertIn("zero placeholder", refused.stderr)

        # The publish job first re-validates the built release commit: the
        # manifest it carries must declare this version with agreeing pins.
        built = self.validate("--expected-version", VERSION, "--source-identity", rel)
        self.assertEqual(built.returncode, 0, built.stderr)

        # Phase 2, publish job: genuine evidence from the built launcher bytes.
        genuine = launchers[sorted(TARGETS)[0]]
        digest = run_digest(str(dist), VERSION, rel)
        self.assertEqual(digest.returncode, 0, digest.stderr)
        self.assertEqual(digest.stdout.strip(), "sha256:" + hashlib.sha256(genuine).hexdigest())

        pin_base = re.search(r"commit: ([0-9a-f]{40})", self.manifest_text()).group(1)
        self.assertEqual(pin_base, base)
        repin = self.script("prepare-release-branch", "--repo", ".",
                            "--version", VERSION, "--base-sha", pin_base,
                            "--launcher-digest", digest.stdout.strip())
        self.assertEqual(repin.returncode, 0, repin.stderr)
        self.assertEqual(self.git("diff", "--name-only", "HEAD"),
                         "release-manifest.yaml")
        self.git("add", "release-manifest.yaml")
        self.git("commit", "-qm", f"Pin the Faber v{VERSION} launcher digest")
        pin = self.git("rev-parse", "HEAD")
        self.assertNotEqual(pin, rel)
        self.assertEqual(self.git("diff", "--name-only", rel, pin),
                         "release-manifest.yaml")

        text = self.manifest_text()
        self.assertNotIn("sha256:" + "0" * 64, text)
        self.assertIn(f"digest: sha256:{hashlib.sha256(genuine).hexdigest()}", text)
        self.assertIn(f'releaseTag: faber-v{VERSION}', text)
        self.assertIn(f'version: "{VERSION}"', text)
        self.assertEqual(text.count("commit: " + base), 2)

        # The publish job's gate accepts the re-pinned manifest for both archives
        # and re-checks the declared release version before anything is public.
        archives = sorted(dist.glob("*.tar.gz"))
        published = self.validate("--expected-version", VERSION,
                                  "--launcher-archive", str(archives[0]),
                                  "--launcher-archive", str(archives[1]))
        self.assertEqual(published.returncode, 0, published.stderr)

        # finalize merges the release PR, and release-faber.yml then runs the
        # source-identity gate on the merge commit that lands on main.
        self.git("checkout", "-q", "main")
        self.git("merge", "--no-ff", "-qm", f"Merge release/v{VERSION}", f"release/v{VERSION}")
        merged = self.git("rev-parse", "HEAD")
        self.git("diff", "--quiet", pin, merged)
        release_gate = self.validate("--expected-version", VERSION,
                                     "--source-identity", merged)
        self.assertEqual(release_gate.returncode, 0, release_gate.stderr)

    def test_publish_gate_refuses_stale_pins_behind_a_bumped_version(self) -> None:
        """The issue's headline defect fails closed on the branch-first route.

        A release tree that bumps every version file while its manifest keeps
        the previous release's source pins stops at the publish path's built
        -commit gate, before any digest is pinned or anything is public.
        """
        self.seed_release_tree()
        base = self.git("rev-parse", "HEAD")
        src = self.repo / "crates/faber/src"
        src.mkdir()
        (src / "lib.rs").write_text("pub fn f() {}\n", encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-qm", "main moves on")
        base2 = self.git("rev-parse", "HEAD")

        notes = Path(self.temp.name) / "issue-notes.md"
        notes.write_text(f"# Faber v{VERSION}\n\n- Stale-pin route proof.\n",
                         encoding="utf-8")
        self.git("checkout", "-qb", f"release/v{VERSION}")
        prepared = self.script("prepare-release-branch", "--repo", ".",
                               "--version", VERSION, "--base-sha", base2,
                               "--notes-file", str(notes))
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        self.git("add", "-A")
        self.git("commit", "-qm", f"Release Faber v{VERSION}")
        rel = self.git("rev-parse", "HEAD")

        # The valid release passes the publish path's built-commit gate.
        built = self.validate("--expected-version", VERSION, "--source-identity", rel)
        self.assertEqual(built.returncode, 0, built.stderr)

        # The defect: versions bumped, pins left at the pre-bump base.
        text = self.manifest_text()
        self.assertEqual(text.count("commit: " + base2), 2)
        stale = text.replace("commit: " + base2, "commit: " + base)
        (self.repo / "release-manifest.yaml").write_text(stale, encoding="utf-8")
        self.git("add", "release-manifest.yaml")
        self.git("commit", "-qm", "stale pins behind the bumped version")
        rel_stale = self.git("rev-parse", "HEAD")
        refused = self.validate("--expected-version", VERSION,
                                "--source-identity", rel_stale)
        self.assertEqual(refused.returncode, 1, refused.stdout + refused.stderr)
        self.assertIn("does not match release base", refused.stderr)
        self.assertIn("pinnedInputs.source.faber.commit", refused.stderr)
        self.assertIn("pinnedInputs.source.radix.commit", refused.stderr)

        # A follow-up commit cannot repair the branch: the pins must equal the
        # release commit's first parent, so the documented recovery is a fresh
        # cut with fresh pins against the built base.
        self.git("checkout", "-q", "main")
        self.git("checkout", "-qb", f"release/v{VERSION}-retry")
        repaired = self.script("prepare-release-branch", "--repo", ".",
                               "--version", VERSION, "--base-sha", base2,
                               "--launcher-digest", "sha256:" + "0" * 64,
                               "--notes-file", str(notes))
        self.assertEqual(repaired.returncode, 0, repaired.stderr)
        self.git("add", "-A")
        self.git("commit", "-qm", f"Release Faber v{VERSION} (fresh cut)")
        rel_fixed = self.git("rev-parse", "HEAD")
        self.assertEqual(self.git("rev-parse", f"release/v{VERSION}-retry^"), base2)
        fixed = self.validate("--expected-version", VERSION,
                              "--source-identity", rel_fixed)
        self.assertEqual(fixed.returncode, 0, fixed.stderr)


class SuppliedDigestRouteTest(RouteRepoMixin, unittest.TestCase):
    """A tracking issue may carry the launcher digest in its release-meta.

    The prepare job passes whatever digest the issue supplies to
    `prepare-release-branch --launcher-digest`; the publish job always
    recomputes the digest from the built launcher bytes, so genuine evidence
    wins over a wrong or stale claim before anything is public.
    """

    def parse_issue(self, meta: dict) -> tuple[subprocess.CompletedProcess[str], Path]:
        body = Path(self.temp.name) / "issue-body.md"
        body.write_text(
            "Cut the next release.\n\n"
            f"<!-- release-meta {json.dumps(meta)} -->\n\n"
            "<!-- release-notes-start -->\n"
            f"# Faber v{VERSION}\n\n- Supplied digest route proof.\n"
            "<!-- release-notes-end -->\n", encoding="utf-8")
        notes = Path(self.temp.name) / "issue-notes.md"
        parsed = self.script("prepare-release-branch", "--parse-issue",
                             "--title", f"Release Faber v{VERSION}",
                             "--body-file", str(body), "--notes-out", str(notes))
        return parsed, notes

    def prepare_branch(self, base: str, digest: str, notes: Path) -> None:
        self.git("checkout", "-qb", f"release/v{VERSION}")
        prepared = self.script("prepare-release-branch", "--repo", ".",
                               "--version", VERSION, "--base-sha", base,
                               "--launcher-digest", digest,
                               "--notes-file", str(notes))
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        self.git("add", "-A")
        self.git("commit", "-qm", f"Release Faber v{VERSION}")

    def repin_and_merge_back(self, base: str) -> None:
        """Replay the publish job's pin step, then finalize's merge-back."""
        built = self.validate("--expected-version", VERSION,
                              "--source-identity", self.git("rev-parse", "HEAD"))
        self.assertEqual(built.returncode, 0, built.stderr)
        pin_base = re.search(r"commit: ([0-9a-f]{40})", self.manifest_text()).group(1)
        self.assertEqual(pin_base, base)
        dist = Path(self.temp.name) / "dist"
        genuine = subprocess.run(
            [sys.executable, str(ROOT / "scripta" / "launcher-digest"),
             str(dist), VERSION, self.git("rev-parse", "HEAD")],
            capture_output=True, text=True)
        self.assertEqual(genuine.returncode, 0, genuine.stderr)
        repin = self.script("prepare-release-branch", "--repo", ".",
                            "--version", VERSION, "--base-sha", pin_base,
                            "--launcher-digest", genuine.stdout.strip())
        self.assertEqual(repin.returncode, 0, repin.stderr)
        changed = self.git("status", "--porcelain", "release-manifest.yaml")
        if changed:
            self.assertEqual(self.git("diff", "--name-only", "HEAD"),
                             "release-manifest.yaml")
            self.git("add", "release-manifest.yaml")
            self.git("commit", "-qm", f"Pin the Faber v{VERSION} launcher digest")
        archives = sorted(dist.glob("*.tar.gz"))
        published = self.validate("--expected-version", VERSION,
                                  "--launcher-archive", str(archives[0]),
                                  "--launcher-archive", str(archives[1]))
        self.assertEqual(published.returncode, 0, published.stderr)
        self.git("checkout", "-q", "main")
        self.git("merge", "--no-ff", "-qm", f"Merge release/v{VERSION}",
                 f"release/v{VERSION}")
        merged = self.git("rev-parse", "HEAD")
        gate = self.validate("--expected-version", VERSION,
                             "--source-identity", merged)
        self.assertEqual(gate.returncode, 0, gate.stderr)

    def test_supplied_genuine_digest_publishes_without_a_repin(self) -> None:
        self.seed_release_tree()
        base = self.git("rev-parse", "HEAD")
        payloads = {target: f"supplied launcher for {target}".encode()
                    for target in TARGETS}
        genuine = "sha256:" + hashlib.sha256(payloads[sorted(TARGETS)[0]]).hexdigest()

        parsed, notes = self.parse_issue({"version": VERSION,
                                          "launcher_digest": genuine})
        self.assertEqual(parsed.returncode, 0, parsed.stderr)
        info = json.loads(parsed.stdout)
        self.assertEqual(info["launcher_digest"], genuine)
        self.assertTrue(info["has_notes"])

        self.prepare_branch(base, genuine, notes)
        rel = self.git("rev-parse", "HEAD")
        gate = self.validate("--expected-version", VERSION, "--prepared-base", base)
        self.assertEqual(gate.returncode, 0, gate.stderr)
        text = self.manifest_text()
        self.assertIn(f"digest: {genuine}", text)
        self.assertNotIn("sha256:" + "0" * 64, text)

        dist = Path(self.temp.name) / "dist"
        make_dist(dist, VERSION, rel, payloads=payloads)
        archives = sorted(dist.glob("*.tar.gz"))
        published = self.validate("--launcher-archive", str(archives[0]),
                                  "--launcher-archive", str(archives[1]))
        self.assertEqual(published.returncode, 0, published.stderr)

        # The recomputed digest agrees with the claim, so the pin step is a no-op
        # ("Launcher digest already pinned") and the release commit stands.
        self.repin_and_merge_back(base)
        self.assertEqual(self.git("rev-parse", f"release/v{VERSION}"), rel)

    def test_wrong_supplied_digest_is_refused_then_repaired_from_built_bytes(self) -> None:
        self.seed_release_tree()
        base = self.git("rev-parse", "HEAD")
        wrong = "sha256:" + "f" * 64

        parsed, notes = self.parse_issue({"version": VERSION,
                                          "launcher_digest": wrong})
        self.assertEqual(parsed.returncode, 0, parsed.stderr)
        self.assertEqual(json.loads(parsed.stdout)["launcher_digest"], wrong)

        self.prepare_branch(base, wrong, notes)
        rel = self.git("rev-parse", "HEAD")
        gate = self.validate("--expected-version", VERSION, "--prepared-base", base)
        self.assertEqual(gate.returncode, 0, gate.stderr)
        self.assertIn(f"digest: {wrong}", self.manifest_text())

        make_dist(Path(self.temp.name) / "dist", VERSION, rel)
        refused = self.validate(
            "--launcher-archive",
            str(next((Path(self.temp.name) / "dist").glob("*.tar.gz"))))
        self.assertEqual(refused.returncode, 1, refused.stderr)
        self.assertIn("does not match any built launcher", refused.stderr)

        # The built bytes overwrite the claim in a manifest-only commit, and the
        # repaired tree publishes and lands on main with agreeing pins.
        self.repin_and_merge_back(base)
        pin = self.git("rev-parse", f"release/v{VERSION}")
        self.assertNotEqual(pin, rel)
        self.assertEqual(self.git("diff", "--name-only", rel, pin),
                         "release-manifest.yaml")
        text = self.manifest_text()
        self.assertNotIn(wrong, text)
        self.assertNotIn("sha256:" + "0" * 64, text)


if __name__ == "__main__":
    unittest.main()
