#!/usr/bin/env python3
"""Behavior tests for the filtered corpus evidence report.

Every test runs the real script as a subprocess against stand-in corpus cases, JSONL logs and
a fake `gh`, so the report, the exit status, the step-summary append and the issue comment are
exercised without running `faber` or touching GitHub.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPORT = Path(__file__).with_name("report")
EN = "concept/reducta-filter-en/reducta-filter-en.fab"
LA = "concept/reducta-filter-la/reducta-filter-la.fab"
OTHER = "concept/other/other.fab"


def write_corpus(root, cases=(EN, LA, OTHER)):
    for case in cases:
        path = root / "reference" / case
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n\n+++ text stdout\n24\n")
    (root / "reference" / "corpus.toml").write_text('version = 1\ncases_dir = "."\n')


def case_row(case, status="pass", phase="run", reason=None):
    row = {"schema": 1, "type": "case", "case": case, "target": "ts", "status": status,
           "phase": phase}
    if reason is not None:
        row["reason"] = reason
    return row


def write_log(path, rows, status="pass"):
    lines = [json.dumps(row) for row in rows]
    lines.append(json.dumps({"schema": 1, "type": "summary", "target": "ts", "status": status,
                             "cases": len(rows)}))
    path.write_text("".join(line + "\n" for line in lines))


def manifest(root, run, **overrides):
    data = {
        "schema": 1,
        "target": "ts",
        "sha": "1234567890abcdef1234567890abcdef12345678",
        "filter": "reducta-filter",
        "issue": 11185,
        "run_url": "https://github.com/faberlang/faber/actions/runs/47800308431",
        "corpus": str(root / "corpus"),
        "runs": [run],
    }
    data.update(overrides)
    path = root / "manifest.json"
    path.write_text(json.dumps(data))
    return path


def suite_run(root, rows, exit_code=0, status="pass", stderr_text=""):
    log = root / "reference-ev.jsonl"
    write_log(log, rows, status)
    err = root / "reference.err"
    err.write_text(stderr_text)
    return {"suite": "reference", "jsonl": str(log), "exit": exit_code, "stderr": str(err)}


def fake_gh(root):
    binary = root / "bin"
    binary.mkdir()
    script = binary / "gh"
    script.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "$@" > "$GH_LOG"\n'
        'cp "${5:-/dev/null}" "$GH_BODY"\n'
    )
    script.chmod(0o755)
    return binary


class ReportTest(unittest.TestCase):
    def run_report(self, root, path, *arguments, env=None):
        return subprocess.run(
            [sys.executable, str(REPORT), str(path), *arguments],
            text=True,
            capture_output=True,
            check=False,
            env=env,
        )

    def test_passing_fixtures_match_their_declared_stdout_and_post_to_the_issue(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            run = suite_run(root, [case_row(EN), case_row(LA)])
            path = manifest(root, run)
            binary = fake_gh(root)
            env = dict(os.environ, PATH=f"{binary}:{os.environ['PATH']}",
                       GH_LOG=str(root / "gh.log"), GH_BODY=str(root / "gh.body"))
            env.pop("GITHUB_REPOSITORY", None)
            out, summary = root / "report.md", root / "summary.md"
            completed = self.run_report(root, path, "--out", str(out), "--summary", str(summary),
                                        "--post", env=env)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn("**Result: PASS**", completed.stdout)
            self.assertIn(f"| `reference/{EN}` | pass | run | stdout matched |", completed.stdout)
            self.assertIn(f"| `reference/{LA}` | pass | run | stdout matched |", completed.stdout)
            self.assertNotIn(OTHER, completed.stdout)
            self.assertIn("**Result: PASS**", out.read_text())
            self.assertIn("**Result: PASS**", summary.read_text())
            self.assertEqual((root / "gh.log").read_text().splitlines()[:4],
                             ["issue", "comment", "11185", "--body-file"])
            self.assertIn("stdout matched", (root / "gh.body").read_text())

    def test_stdout_mismatch_is_not_reported_as_a_failure_before_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            run = suite_run(root, [case_row(EN), case_row(LA, "fail", reason="stdout mismatch")])
            completed = self.run_report(root, manifest(root, run))
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("**Result: FAIL**", completed.stdout)
            self.assertIn(f"| `reference/{LA}` | fail | run | stdout mismatch |", completed.stdout)
            self.assertNotIn("failed before comparison", completed.stdout)
            self.assertIn(f"expected case `{LA}` is fail (stdout mismatch", completed.stdout)

    def test_nonzero_execution_keeps_the_partial_rows_and_names_what_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            run = suite_run(root, [case_row(EN)], exit_code=1, status="fail",
                            stderr_text="faber corpus: ts emit failed\n")
            completed = self.run_report(root, manifest(root, run))
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("corpus exited 1: `faber corpus: ts emit failed`", completed.stdout)
            self.assertIn(f"| `reference/{EN}` | pass | run | stdout matched |", completed.stdout)
            self.assertIn(f"expected case `{LA}` was not reported", completed.stdout)
            self.assertIn(f"`reference/{LA}`: no case row", completed.stdout)

    def test_missing_output_fails_even_with_a_zero_exit_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            run = {"suite": "reference", "jsonl": str(root / "absent.jsonl"), "exit": 0,
                   "stderr": str(root / "absent.err")}
            completed = self.run_report(root, manifest(root, run))
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("output missing at", completed.stdout)
            self.assertIn(f"expected case `{EN}` was not reported", completed.stdout)

    def test_malformed_rows_are_named_and_good_rows_survive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            log = root / "reference-ev.jsonl"
            log.write_text(
                json.dumps(case_row(EN)) + "\n"
                + "{not json\n"
                + json.dumps(case_row(LA)) + "\n"
                + json.dumps({"type": "summary", "target": "ts", "status": "pass"}) + "\n"
            )
            run = {"suite": "reference", "jsonl": str(log), "exit": 0, "stderr": ""}
            completed = self.run_report(root, manifest(root, run))
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("line 2 is not JSON", completed.stdout)
            self.assertIn(f"| `reference/{EN}` | pass | run | stdout matched |", completed.stdout)
            self.assertIn(f"| `reference/{LA}` | pass | run | stdout matched |", completed.stdout)

    def test_an_empty_log_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            log = root / "reference-ev.jsonl"
            log.write_text("")
            run = {"suite": "reference", "jsonl": str(log), "exit": 0, "stderr": ""}
            completed = self.run_report(root, manifest(root, run))
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("output has no case rows", completed.stdout)
            self.assertIn("output has no summary row", completed.stdout)

    def test_a_case_stopped_before_the_run_is_a_failure_before_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            run = suite_run(root, [case_row(EN),
                                    case_row(LA, "fail", "emit", "emit failed: E0001")])
            completed = self.run_report(root, manifest(root, run))
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn(f"| `reference/{LA}` | fail | emit | failed before comparison |",
                          completed.stdout)
            self.assertNotIn("| stdout mismatch |", completed.stdout)

    def test_a_filter_that_matches_no_case_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            run = suite_run(root, [])
            completed = self.run_report(root, manifest(root, run, filter="reducta-absent"))
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("filter 'reducta-absent' matches no case", completed.stdout)

    def test_a_failed_post_fails_the_run_after_writing_the_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            run = suite_run(root, [case_row(EN), case_row(LA)])
            path = manifest(root, run)
            binary = root / "bin"
            binary.mkdir()
            (binary / "gh").write_text("#!/bin/sh\nexit 7\n")
            (binary / "gh").chmod(0o755)
            env = dict(os.environ, PATH=f"{binary}:{os.environ['PATH']}")
            out = root / "report.md"
            completed = self.run_report(root, path, "--out", str(out), "--post", env=env)
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("could not post to #11185: gh exited 7", completed.stderr)
            self.assertIn("**Result: PASS**", out.read_text())

    def test_invalid_case_rows_are_rejected_without_losing_valid_evidence(self):
        mutations = [
            {"schema": 2}, {"schema": None}, {"target": "go"},
            {"status": "unknown"}, {"phase": None}, {"phase": "unknown"},
            {"reason": ["not a string"]}, {"case": ""},
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                write_corpus(root / "corpus")
                bad = case_row(LA)
                bad.update(mutation)
                run = suite_run(root, [case_row(EN), bad])
                completed = self.run_report(root, manifest(root, run))
                self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
                self.assertIn("line 2 is a malformed case row", completed.stdout)
                self.assertIn(f"| `reference/{EN}` | pass | run | stdout matched |", completed.stdout)
                self.assertIn(f"expected case `{LA}` was not reported", completed.stdout)
                self.assertNotIn(f"| `reference/{LA}` | pass", completed.stdout)

    def test_pre_run_pass_does_not_claim_stdout_comparison(self):
        for phase in ("emit", "build"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                write_corpus(root / "corpus")
                run = suite_run(root, [case_row(EN), case_row(LA, phase=phase)])
                completed = self.run_report(root, manifest(root, run))
                self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
                self.assertIn(f"| `reference/{LA}` | pass | {phase} | passed before comparison |",
                              completed.stdout)
                self.assertIn(f"`reference/{LA}`: passed before comparison", completed.stdout)

    def test_missing_output_includes_nonzero_status_and_stderr(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            err = root / "reference.err"
            err.write_text("execution failed before output\n")
            run = {"suite": "reference", "jsonl": str(root / "absent.jsonl"), "exit": 7,
                   "stderr": str(err)}
            completed = self.run_report(root, manifest(root, run))
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("output missing at", completed.stdout)
            self.assertIn("corpus exited 7: `execution failed before output`", completed.stdout)

    def test_expected_override_must_be_nonempty_and_match_filter(self):
        for expected in ([], [OTHER], [EN, OTHER]):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                write_corpus(root / "corpus")
                run = suite_run(root, [case_row(OTHER)])
                completed = self.run_report(root, manifest(root, run, expected=expected))
                self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
                self.assertIn("expected must be a nonempty list of case ids matching the filter",
                              completed.stderr)

    def test_an_empty_filter_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_corpus(root / "corpus")
            run = suite_run(root, [case_row(EN), case_row(LA)])
            completed = self.run_report(root, manifest(root, run, filter=""))
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("filter must be a nonempty case-id substring", completed.stderr)


if __name__ == "__main__":
    unittest.main()
