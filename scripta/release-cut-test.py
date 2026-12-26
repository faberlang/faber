#!/usr/bin/env python3
"""Fixture tests for scripta/release-cut.

Proves the orchestrator's contract without a build, a gate or a network:

  * --force continues past a failing gate only: a dirty tree, an existing
    tag, a failed branch create or a failed version bump aborts the cut even
    with --force
  * a dry run walks every step in a stable order and writes nothing
  * the release gate and the corpus verifier always run together, and every
    finding from both is reported in one block
  * --force continues past a failing step and writes the findings into the
    release notes as known issues
  * the version and notes precede the rerun, forced findings precede the
    manifest, and the manifest pins the cut base
  * the run never tags, never pushes main and never publishes; the only push
    is the release branch's own refspec and the only gh call is `pr create`
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("release-cut")
VERSION = "1.20.0"

STUB = """#!/usr/bin/env bash
printf '%s %s\\n' "$(basename "$0")" "$*" >> "$CALL_LOG"
{body}
exit {code}
"""


class ReleaseCutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.calls = self.root / "calls.log"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        scripts = self.root / "scripta"
        scripts.mkdir(parents=True)
        shutil.copy2(SCRIPT, scripts / "release-cut")
        self.cut = scripts / "release-cut"

        (self.root / "target/release").mkdir(parents=True)
        (self.root / "target/release/faber-full").write_bytes(b"launcher\n")
        (self.root / "crates/faber").mkdir(parents=True)
        (self.root / "crates/faber/Cargo.toml").write_text(
            '[package]\nname = "faber"\nversion = "1.19.1"\n', encoding="utf-8")
        public = self.root / "packaging/public"
        public.mkdir(parents=True)
        (public / "README.md").write_text(
            "this one is [Faber 1.19.1](https://example/tag/faber-v1.19.1).\n"
            "  | sh -s -- --version 1.19.1 --prefix \"$HOME/.local\"\n"
            "`faber update --version 1.17.0` switches back.\n",
            encoding="utf-8")
        (public / "install.sh").write_text(
            "#   ... --version 1.19.1 --prefix \"$HOME/.faber\"\n", encoding="utf-8")

        # Every external tool is a recording stub; git answers the read-only
        # queries the orchestrator makes and records every mutation.
        self.stub("git-filter-repo", code=0)
        self.stub("bump-version", code=0)
        self.stub("regen-lock", code=0)
        self.stub("release-gate", code=0)
        self.stub("corpus-release", code=0)
        self.stub("generate-release-manifest", code=0)
        self.stub("validate-release-manifest", code=0)
        self.stub("git", body="""
for arg in "$@"; do
  if [[ "$arg" == "rev-parse" ]]; then
    printf '%s\\n' 0123456789abcdef0123456789abcdef01234567
  fi
done
""", path=True)
        self.stub("gh", code=0, path=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def stub(self, name: str, code: int = 0, body: str = "",
             path: bool = False) -> None:
        target = (self.bin if path else self.root / "scripta") / name
        target.write_text(STUB.format(code=code, body=body), encoding="utf-8")
        target.chmod(0o755)

    def run_cut(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["CALL_LOG"] = str(self.calls)
        env["PATH"] = f"{self.bin}{os.pathsep}{env['PATH']}"
        for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN",
                     "GITLAB_TOKEN", "FABERLANG_RELEASES_TOKEN"):
            env.pop(name, None)
        return subprocess.run(
            [sys.executable, str(self.cut), VERSION, *args],
            cwd=self.root, env=env, check=False, capture_output=True,
            text=True, timeout=60)

    def calls_made(self) -> list[str]:
        if not self.calls.exists():
            return []
        return self.calls.read_text(encoding="utf-8").splitlines()

    def test_dry_run_walks_every_step_and_writes_nothing(self):
        before = sorted(str(p.relative_to(self.root))
                        for p in self.root.rglob("*") if p.is_file())
        result = self.run_cut("--dry-run")
        after = sorted(str(p.relative_to(self.root))
                       for p in self.root.rglob("*") if p.is_file())

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        after = [name for name in after if name != "calls.log"]
        self.assertEqual(before, after, "dry run wrote to the tree")
        self.assertFalse((self.root / "packaging/release/notes" / f"v{VERSION}.md").exists())
        log = [line for line in result.stdout.splitlines() if line.startswith("[")]
        self.assertEqual(
            [line.split()[1] for line in log],
            ["preflight", "candidate", "version", "notes", "gates",
             "commit", "rerun", "record", "manifest", "finalize", "publish"],
        )
        self.assertIn(f"would push: git push origin release/{VERSION}", result.stdout)
        # Only read-only git queries run in a dry run: no mutation is issued.
        mutations = ("switch", "push", "bump-version", "regen-lock",
                     "release-gate", "corpus-release",
                     "generate-release-manifest", "gh ",
                     " add -A", " commit -m ")
        calls = self.calls_made()
        self.assertFalse([c for c in calls if any(m in c for m in mutations)],
                         calls)

    def test_gate_and_corpus_findings_are_reported_together(self):
        self.stub("release-gate", code=1, body='echo "gate red: one test" >&2')
        self.stub("corpus-release", code=1, body='echo "corpus red: clif leg" >&2')
        result = self.run_cut("--no-push")

        self.assertEqual(result.returncode, 1)
        self.assertIn("gate red: one test", result.stderr)
        self.assertIn("corpus red: clif leg", result.stderr)
        self.assertIn("finding [gates]", result.stderr)
        calls = self.calls_made()
        self.assertTrue(any(c.startswith("release-gate") for c in calls))
        self.assertTrue(any(c.startswith("corpus-release") for c in calls))
        # Without --force the cut stops at the failing step, before publish.
        self.assertFalse(any(c.startswith("push") for c in calls))

    def test_force_records_findings_in_notes_and_continues(self):
        self.stub("release-gate", code=1, body='echo "gate red: one test" >&2')
        result = self.run_cut("--force", "--no-push")

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        notes = (self.root / "packaging/release/notes" / f"v{VERSION}.md").read_text(
            encoding="utf-8")
        self.assertIn("## Known issues", notes)
        self.assertIn("gate red: one test", notes)
        self.assertIn("manifest", result.stdout, "the cut continued past the gate")
        calls = self.calls_made()
        self.assertTrue(any(c.startswith("generate-release-manifest") for c in calls))

    def stub_git(self, status: str = "", tag: str = "", switch_code: int = 0) -> None:
        """A git stub with a configurable status, tag list and `switch` result."""
        self.stub("git", body=f"""
for arg in "$@"; do
  case "$arg" in
    rev-parse) printf '%s\\n' 0123456789abcdef0123456789abcdef01234567 ;;
    status) printf '%s' {status!r} ;;
    tag) printf '%s' {tag!r} ;;
    switch) if [[ {switch_code} -ne 0 ]]; then
              echo "fatal: cannot create branch" >&2; exit {switch_code}; fi ;;
  esac
done
""", path=True)

    def assert_forced_cut_aborts(self, step: str) -> None:
        result = self.run_cut("--force")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertRegex(result.stdout, rf"{step}\s+fail")
        self.assertIn("--force does not apply", result.stderr)
        calls = self.calls_made()
        # Nothing after the unsafe step ran: no gate, no commit, no push.
        self.assertFalse([c for c in calls
                          if c.startswith(("release-gate", "corpus-release",
                                           "push", "gh"))
                          or " add -A" in c or " commit -m " in c], calls)
        self.assertFalse((self.root / "packaging/release/notes"
                          / f"v{VERSION}.md").exists(),
                         "the unsafe failure was recorded as a known issue")

    def pr_create_call(self) -> str:
        """The `gh pr create` call with its multi-line body, from the raw log."""
        log = self.calls.read_text(encoding="utf-8")
        self.assertEqual(log.count("gh pr create"), 1, log)
        return log[log.index("gh pr create"):]

    def test_forced_cut_aborts_on_dirty_tree(self):
        self.stub_git(status=" M crates/faber/src/main.rs\n")
        self.assert_forced_cut_aborts("preflight")
        self.assertFalse([c for c in self.calls_made()
                          if c.startswith("bump-version")])

    def test_forced_cut_aborts_on_existing_tag(self):
        self.stub_git(tag=f"faber/v{VERSION}\n")
        self.assert_forced_cut_aborts("preflight")
        self.assertFalse([c for c in self.calls_made()
                          if c.startswith("bump-version")])

    def test_forced_cut_aborts_when_the_branch_cannot_be_created(self):
        self.stub_git(switch_code=128)
        self.assert_forced_cut_aborts("candidate")
        self.assertFalse([c for c in self.calls_made()
                          if c.startswith("bump-version")])

    def test_forced_cut_aborts_on_a_failed_version_bump(self):
        self.stub("bump-version", code=1, body='echo "bump red" >&2')
        self.assert_forced_cut_aborts("version")

    def test_forced_pr_body_lists_known_issues_instead_of_claiming_verified(self):
        self.stub("release-gate", code=1, body='echo "gate red: one test" >&2')
        result = self.run_cut("--force")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        body = self.pr_create_call()
        self.assertIn("known issues", body)
        self.assertIn("gate red: one test", body)
        self.assertNotIn("gates and corpus verified", body)

    def test_clean_pr_body_claims_verification(self):
        result = self.run_cut()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("gates and corpus verified", self.pr_create_call())

    def test_readme_install_example_is_bumped_and_update_example_is_not(self):
        result = self.run_cut("--no-push")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        readme = (self.root / "packaging/public/README.md").read_text(
            encoding="utf-8")
        self.assertIn(f"sh -s -- --version {VERSION} --prefix", readme)
        self.assertIn(f"faber-v{VERSION}", readme)
        self.assertIn("faber update --version 1.17.0", readme)

    def test_never_tags_pushes_main_or_publishes(self):
        result = self.run_cut()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls_made()
        refspec = (f"refs/heads/release/{VERSION}:refs/heads/release/{VERSION}")
        self.assertTrue(any(c.endswith(f" push origin {refspec}") for c in calls),
                        calls)
        # `tag -l` is the read-only collision check; creating a tag is not.
        self.assertFalse([c for c in calls
                          if " tag -a" in c or " tag -s" in c], calls)
        self.assertFalse([c for c in calls if "--tags" in c], calls)
        pushes = [c for c in calls if " push " in c]
        self.assertFalse([c for c in pushes if "main" in c], pushes)
        gh = [c for c in calls if c.startswith("gh ")]
        self.assertTrue(gh, "the cut opens the release PR")
        self.assertEqual([c for c in gh if not c.startswith("gh pr create")], [])

    def test_real_manifest_generator_and_gate_accept_squashed_forced_cut(self):
        real_git = shutil.which("git")
        self.calls = Path(tempfile.mkdtemp()) / "calls.log"
        self.addCleanup(shutil.rmtree, self.calls.parent, True)
        self.stub("git", body=f'exec {real_git} "$@"\n', path=True)
        scripts = self.root / "scripta"
        for name in ("generate-release-manifest", "validate-release-manifest"):
            shutil.copy2(SCRIPT.with_name(name), scripts / name)
        schema = self.root / "packaging/release/release-manifest.schema.json"
        schema.parent.mkdir(parents=True)
        shutil.copy2(SCRIPT.parent.parent / "packaging/release/release-manifest.schema.json", schema)
        radix = self.root / "crates/radix/Cargo.toml"
        radix.parent.mkdir(parents=True)
        radix.write_text('[package]\nname = "radix"\nversion = "0.1.0"\n', encoding="utf-8")
        self.stub("bump-version", body="""
python3 - "$1" <<'PYTEST'
import pathlib, re, sys
path = pathlib.Path("crates/faber/Cargo.toml")
path.write_text(re.sub(r'version = "[^"]+"', f'version = "{sys.argv[1]}"',
                       path.read_text(), count=1))
PYTEST
""")
        counter = self.calls.parent / "count"
        self.stub("release-gate", body=f"""
count=0
[ -f {counter} ] && count=$(cat {counter})
count=$((count + 1))
echo "$count" > {counter}
if (( count == 2 )); then echo "forced finding" >&2; exit 1; fi
""")

        def git(*args: str) -> str:
            return subprocess.run([real_git, *args], cwd=self.root, check=True,
                                  capture_output=True, text=True).stdout.strip()

        git("init", "-q")
        git("config", "user.email", "cut@example.test")
        git("config", "user.name", "Release Cut")
        git("add", "-A")
        git("commit", "-qm", "base")
        base = git("rev-parse", "HEAD")
        branch = git("branch", "--show-current")
        result = self.run_cut("--force", "--no-push")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        manifest = (self.root / "release-manifest.yaml").read_text(encoding="utf-8")
        self.assertEqual(manifest.count(base), 2)
        digest = hashlib.sha256(b"launcher\n").hexdigest()
        self.assertIn(f"sha256:{digest}", manifest)
        self.assertIn("forced finding", (self.root / f"packaging/release/notes/v{VERSION}.md").read_text())
        git("checkout", "-q", branch)
        git("merge", "--squash", f"release/{VERSION}")
        git("commit", "-qm", "squashed release")
        result = subprocess.run([sys.executable, str(scripts / "validate-release-manifest"),
                                 "release-manifest.yaml", "--expected-version", VERSION,
                                 "--source-identity", "HEAD"], cwd=self.root,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_invalid_prepared_manifest_stops_before_push(self):
        self.stub("validate-release-manifest", code=1, body='echo "bad source pin" >&2')
        result = self.run_cut()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("bad source pin", result.stderr)
        self.assertFalse([c for c in self.calls_made() if " push " in c])

    def test_edits_are_committed_and_manifest_pins_that_commit(self):
        # A real git repository proves the version, notes and public edits land
        # in a commit before the rerun, any rerun findings are committed next,
        # and the manifest pins the cut base and is the only later edit.
        real_git = shutil.which("git")
        self.calls = Path(tempfile.mkdtemp()) / "calls.log"
        self.addCleanup(shutil.rmtree, self.calls.parent, True)
        # Keep the real git behaviour, but log every call like the other stubs.
        self.stub("git", body=f'exec {real_git} "$@"\n', path=True)
        gate_count = self.calls.parent / "gate-count"
        # The gates pass; the rerun fails, so the finding is only known after
        # the candidate commit and must be committed before the manifest pin.
        self.stub("release-gate", body=f"""
count=0
[ -f {gate_count} ] && count=$(cat {gate_count})
count=$((count + 1))
echo "$count" > {gate_count}
if (( count == 2 )); then
  echo "gate red: known issue" >&2
  exit 1
fi
""")
        self.stub("generate-release-manifest", body="""
printf 'schemaVersion: "1"\n' > release-manifest.yaml
""")
        self.stub("bump-version", body="""
python3 - "$1" <<'PY'
import pathlib, re, sys
path = pathlib.Path("crates/faber/Cargo.toml")
text = path.read_text()
path.write_text(re.sub(r'version = "[^"]+"', f'version = "{sys.argv[1]}"',
                       text, count=1))
PY
""")
        subprocess.run([real_git, "init", "-q"], cwd=self.root, check=True)
        subprocess.run([real_git, "config", "user.email", "cut@example.test"],
                       cwd=self.root, check=True)
        subprocess.run([real_git, "config", "user.name", "Release Cut"],
                       cwd=self.root, check=True)
        subprocess.run([real_git, "add", "-A"], cwd=self.root, check=True)
        subprocess.run([real_git, "commit", "-qm", "base"], cwd=self.root,
                       check=True)
        base = subprocess.run([real_git, "rev-parse", "HEAD"],
                              cwd=self.root, check=True, capture_output=True,
                              text=True).stdout.strip()

        result = self.run_cut("--force", "--no-push")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        head = subprocess.run([real_git, "rev-parse", "HEAD"],
                              cwd=self.root, check=True, capture_output=True,
                              text=True).stdout.strip()
        pinned = subprocess.run([real_git, "rev-parse", "HEAD^"],
                                cwd=self.root, check=True, capture_output=True,
                                text=True).stdout.strip()
        self.assertNotEqual(head, base, "the candidate edits were not committed")
        # The final commit is the manifest alone; findings precede it.
        final_files = subprocess.run(
            [real_git, "show", "--name-only", "--format=", head],
            cwd=self.root, check=True, capture_output=True, text=True).stdout
        self.assertEqual(final_files.split(), ["release-manifest.yaml"])
        files = subprocess.run(
            [real_git, "diff", "--name-only", base, pinned],
            cwd=self.root, check=True, capture_output=True, text=True).stdout
        self.assertIn("crates/faber/Cargo.toml", files.split())
        self.assertIn(f"packaging/release/notes/v{VERSION}.md", files.split())
        self.assertIn("packaging/public/README.md", files.split())
        self.assertIn("packaging/public/install.sh", files.split())
        record_files = subprocess.run(
            [real_git, "show", "--name-only", "--format=", pinned],
            cwd=self.root, check=True, capture_output=True, text=True).stdout
        self.assertEqual(record_files.split(),
                         [f"packaging/release/notes/v{VERSION}.md"],
                         "the rerun finding was not committed on its own")
        cargo = subprocess.run(
            [real_git, "show", f"{pinned}:crates/faber/Cargo.toml"],
            cwd=self.root, check=True, capture_output=True, text=True).stdout
        self.assertIn(f'version = "{VERSION}"', cargo)
        notes = subprocess.run(
            [real_git, "show", f"{pinned}:packaging/release/notes/v{VERSION}.md"],
            cwd=self.root, check=True, capture_output=True, text=True).stdout
        self.assertIn("gate red: known issue", notes,
                      "the --force known issue was not committed before the pin")

        # The rerun finding is committed after the candidate commit and before
        # the manifest pin, which names the original base.
        calls = self.calls_made()
        commit_index = next(i for i, c in enumerate(calls)
                            if " commit -m " in c)
        rerun_index = next(i for i, c in enumerate(calls)
                           if i > commit_index
                           and c.startswith("corpus-release"))
        record_index = next(i for i, c in enumerate(calls)
                            if i > rerun_index and " commit -m " in c)
        manifest_index = next(i for i, c in enumerate(calls)
                              if c.startswith("generate-release-manifest"))
        self.assertLess(commit_index, rerun_index)
        self.assertLess(rerun_index, record_index)
        self.assertLess(record_index, manifest_index)
        self.assertIn(f"--faber-sha {base}", calls[manifest_index])
        self.assertIn(f"--radix-sha {base}", calls[manifest_index])
        self.assertNotIn(head, calls[manifest_index],
                         "the manifest was pinned after its own commit")


if __name__ == "__main__":
    unittest.main()
