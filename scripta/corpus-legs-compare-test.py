#!/usr/bin/env python3
"""Fixture tests for the corpus-legs run comparison (run by check-static-gates).

Pins the comparator contract on small leg logs: status changes are named by
target and case with their reason, improvements and additions do not fail,
regressions and removed cases do, and a missing or incomplete log is a usage
error rather than a silent pass.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTA = Path(__file__).resolve().parent
COMPARE = SCRIPTA / "corpus-legs-compare.py"
SUMMARY = SCRIPTA / "corpus-legs-summary.py"
STATIC_GATES = SCRIPTA / "check-static-gates"


def write_log(directory: Path, target: str, rows: list[dict], *, summary: bool = True) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{target}.jsonl"
    lines = [json.dumps(row) for row in rows]
    if summary:
        lines.append(
            json.dumps(
                {
                    "schema": 1,
                    "type": "summary",
                    "target": target,
                    "cases": len(rows),
                    "passed": sum(row.get("status") == "pass" for row in rows),
                    "refused": sum(row.get("status") == "refused" for row in rows),
                    "not_applicable": sum(
                        row.get("status") == "not-applicable" for row in rows
                    ),
                    "failed": sum(row.get("status") == "fail" for row in rows),
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def case(case_id: str, status: str, reason: str | None = None) -> dict:
    return {
        "schema": 1,
        "type": "case",
        "case": case_id,
        "target": "x",
        "status": status,
        "reason": reason,
    }


class CorpusLegsCompareTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="corpus-legs-compare-")
        self.root = Path(self.tmp.name)
        self.baseline = self.root / "baseline"
        self.candidate = self.root / "candidate"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_compare(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(COMPARE), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def fixture_runs(self) -> subprocess.CompletedProcess[str]:
        write_log(
            self.baseline,
            "runner",
            [
                case("alpha/pass-stays", "pass"),
                case("alpha/now-fails", "pass"),
                case("beta/now-passes", "fail", "old failure"),
                case("beta/pass-to-refused", "pass"),
                case("gamma/refused-to-pass", "refused", "SEM002:unknown_type"),
                case("gamma/refused-to-not-applicable", "refused", "product input"),
                case("delta/removed", "pass"),
                case("epsilon/still-fails", "fail", "same failure"),
            ],
        )
        write_log(
            self.candidate,
            "runner",
            [
                case("alpha/pass-stays", "pass"),
                case("alpha/now-fails", "fail", "stdout mismatch"),
                case("beta/now-passes", "pass"),
                case("beta/pass-to-refused", "refused", "SEM002:unknown_type"),
                case("gamma/refused-to-pass", "pass"),
                case(
                    "gamma/refused-to-not-applicable",
                    "not-applicable",
                    "product input",
                ),
                case("zeta/added", "pass"),
                case("epsilon/still-fails", "fail", "same failure"),
            ],
        )
        return self.run_compare(str(self.baseline), str(self.candidate))

    def test_identical_runs_report_no_changes(self) -> None:
        write_log(self.baseline, "runner", [case("alpha/stays", "pass")])
        write_log(self.candidate, "runner", [case("alpha/stays", "pass")])
        result = self.run_compare(str(self.baseline), str(self.candidate))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("runner:\n  no changes", result.stdout)

    def test_status_changes_are_named_by_target_and_case(self) -> None:
        result = self.fixture_runs()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            "REGRESSION newly failing alpha/now-fails: pass -> fail | stdout mismatch",
            result.stdout,
        )
        self.assertIn(
            "IMPROVEMENT newly passing beta/now-passes: fail -> pass",
            result.stdout,
        )
        self.assertIn(
            "REGRESSION pass -> refused beta/pass-to-refused | SEM002:unknown_type",
            result.stdout,
        )
        self.assertIn(
            "IMPROVEMENT refused -> pass gamma/refused-to-pass", result.stdout
        )
        self.assertIn(
            "CHANGED gamma/refused-to-not-applicable: refused -> not-applicable",
            result.stdout,
        )
        self.assertNotIn("alpha/pass-stays", result.stdout)
        self.assertNotIn("epsilon/still-fails", result.stdout)

    def test_added_and_removed_cases_are_reported(self) -> None:
        result = self.fixture_runs()
        self.assertIn("ADDED zeta/added: pass", result.stdout)
        self.assertIn(
            "REGRESSION removed delta/removed: was pass", result.stdout
        )

    def test_added_case_alone_is_not_a_regression(self) -> None:
        write_log(self.baseline, "runner", [case("alpha/stays", "pass")])
        write_log(
            self.candidate,
            "runner",
            [case("alpha/stays", "pass"), case("beta/added", "pass")],
        )
        result = self.run_compare(str(self.baseline), str(self.candidate))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ADDED beta/added: pass", result.stdout)

    def test_improvements_alone_are_not_a_regression(self) -> None:
        write_log(
            self.baseline,
            "runner",
            [
                case("alpha/now-passes", "fail", "old failure"),
                case("beta/refused-to-pass", "refused", "SEM002:unknown_type"),
            ],
        )
        write_log(
            self.candidate,
            "runner",
            [
                case("alpha/now-passes", "pass"),
                case("beta/refused-to-pass", "pass"),
            ],
        )
        result = self.run_compare(str(self.baseline), str(self.candidate))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("IMPROVEMENT newly passing", result.stdout)
        self.assertIn("IMPROVEMENT refused -> pass", result.stdout)

    def test_target_filter_limits_the_comparison(self) -> None:
        write_log(self.baseline, "runner", [case("alpha/stays", "pass")])
        write_log(self.candidate, "runner", [case("alpha/stays", "pass")])
        write_log(self.baseline, "sexp", [case("alpha/stays", "pass")])
        write_log(self.candidate, "sexp", [case("alpha/stays", "fail")])
        result = self.run_compare(
            str(self.baseline), str(self.candidate), "runner"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("sexp:", result.stdout)

    def test_missing_requested_log_is_a_usage_error(self) -> None:
        write_log(self.baseline, "runner", [case("alpha/stays", "pass")])
        write_log(self.candidate, "runner", [case("alpha/stays", "pass")])
        result = self.run_compare(
            str(self.baseline), str(self.candidate), "runner", "sexp"
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("missing leg log: sexp", result.stderr)

    def test_target_missing_from_one_run_is_a_usage_error(self) -> None:
        write_log(self.baseline, "runner", [case("alpha/stays", "pass")])
        write_log(self.candidate, "runner", [case("alpha/stays", "pass")])
        write_log(self.baseline, "sexp", [case("alpha/stays", "pass")])
        result = self.run_compare(str(self.baseline), str(self.candidate))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(f"sexp ({self.candidate})", result.stderr)

    def test_incomplete_log_is_a_usage_error(self) -> None:
        write_log(self.baseline, "runner", [case("alpha/stays", "pass")])
        write_log(
            self.candidate,
            "runner",
            [case("alpha/stays", "pass")],
            summary=False,
        )
        result = self.run_compare(str(self.baseline), str(self.candidate))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("no summary object", result.stderr)

    def test_missing_directory_is_a_usage_error(self) -> None:
        result = self.run_compare(
            str(self.root / "absent"), str(self.candidate)
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("not a directory", result.stderr)

    def test_no_arguments_is_a_usage_error(self) -> None:
        result = self.run_compare()
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)

    def test_summary_baseline_option_delegates(self) -> None:
        write_log(self.baseline, "runner", [case("alpha/now-fails", "pass")])
        write_log(
            self.candidate,
            "runner",
            [case("alpha/now-fails", "fail", "stdout mismatch")],
        )
        result = subprocess.run(
            [
                sys.executable,
                str(SUMMARY),
                "--baseline",
                str(self.baseline),
                str(self.candidate),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("REGRESSION newly failing alpha/now-fails", result.stdout)

    def test_stage_one_wired_like_the_other_fixture_tests(self) -> None:
        commands = [
            line.strip().removeprefix("gate ")
            for line in STATIC_GATES.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        ]
        self.assertIn("python3 scripta/corpus-legs-compare-test.py", commands)


if __name__ == "__main__":
    unittest.main()
