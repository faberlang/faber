#!/usr/bin/env python3
"""Behavior tests for the corpus run comparator."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

COMPARE = Path(__file__).with_name("compare")


def write_run(directory, commit, stamp, cases):
    path = directory / f"clif-jit-{commit}-reference-{stamp}.jsonl"
    rows = [
        {"type": "case", "case": case, "status": status, "fingerprint": fingerprint,
         **({"reason": reason[0]} if reason else {})}
        for case, status, fingerprint, *reason in cases
    ]
    rows.append({"type": "summary", "cases": len(cases), "passed": 0,
                 "refused": 0, "failed": 0, "timing_ms": {"total": 1000}})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


class CompareTest(unittest.TestCase):
    def test_changed_case_is_new_but_unchanged_pass_to_refused_or_fail_regresses(self):
        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary)
            write_run(results, "1111111111", "20260101T000000Z", [
                ("edited", "pass", "old-source"),
                ("refused", "pass", "same-source"),
                ("failed", "pass", "same-source"),
                ("sticky", "pass", "same-source"),
            ])
            write_run(results, "1111111111", "20260101T003000Z", [
                ("edited", "pass", "old-source"),
                ("refused", "pass", "same-source"),
                ("failed", "pass", "same-source"),
                ("sticky", "refused", "same-source"),
            ])
            write_run(results, "2222222222", "20260101T010000Z", [
                ("edited", "refused", "new-source"),
                ("refused", "refused", "same-source"),
                ("failed", "fail", "same-source"),
                ("sticky", "refused", "same-source"),
            ])
            completed = subprocess.run(
                ["python3", str(COMPARE), str(results), "2222222222", "reference"],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("2 regressed", completed.stdout)
            self.assertIn("1 still regressed", completed.stdout)
            self.assertIn("**regressed** `reference/refused` (refused)", completed.stdout)
            self.assertIn("**regressed** `reference/failed` (fail)", completed.stdout)
            self.assertIn("**still regressed** `reference/sticky`", completed.stdout)
            self.assertNotIn("reference/edited", completed.stdout)

    def test_legacy_results_without_fingerprints_are_not_assumed_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary)
            old = results / "clif-jit-1111111111-reference-20260101T000000Z.jsonl"
            old.write_text(json.dumps({"type": "case", "case": "legacy", "status": "pass"}) + "\n")
            write_run(results, "2222222222", "20260101T003000Z", [
                ("legacy", "refused", "new-source"),
            ])
            completed = subprocess.run(
                ["python3", str(COMPARE), str(results), "2222222222", "reference"],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn("0 regressed", completed.stdout)

    def test_needs_device_history_and_exact_reason(self):
        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary)
            reason = "no_expected = needs-device on cpu"
            def run(sha):
                return subprocess.run(["python3", str(COMPARE), str(results), sha, "reference"],
                                      text=True, capture_output=True, check=False)
            write_run(results, "1111111111", "20260101T000000Z", [
                ("device", "pass", "same"), ("other", "pass", "same"),
                ("changed", "pass", "old"), ("missing", "pass", None)])
            write_run(results, "2222222222", "20260101T010000Z", [
                ("device", "not-applicable", "same", reason),
                ("other", "not-applicable", "same", reason + " extra"),
                ("changed", "not-applicable", "new", reason),
                ("missing", "not-applicable", None, reason)])
            first = run("2222222222")
            self.assertEqual(first.returncode, 1, first.stdout)
            self.assertIn("1 regressed", first.stdout)
            self.assertIn("1 reclassified (needs-device)", first.stdout)
            self.assertIn("**reclassified (needs-device)** `reference/device`", first.stdout)
            self.assertNotIn("reference/changed", first.stdout)
            self.assertNotIn("reference/missing", first.stdout)
            write_run(results, "3333333333", "20260101T020000Z", [
                ("device", "not-applicable", "same", reason)])
            repeated = run("3333333333")
            self.assertEqual(repeated.returncode, 0, repeated.stdout)
            self.assertIn("1 reclassified (needs-device)", repeated.stdout)
            for i in range(4, 16):
                write_run(results, f"{i:010x}", f"20260102T{i:02d}0000Z", [
                    ("device", "not-applicable", "same", reason)])
            expired = run(f"{15:010x}")
            self.assertEqual(expired.returncode, 0, expired.stdout)
            self.assertNotIn("reclassified", expired.stdout)

    def test_unexplained_not_applicable_regresses(self):
        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary)
            write_run(results, "1111111111", "20260101T000000Z", [
                ("gpu-only", "pass", "same-source"),
            ])
            write_run(results, "2222222222", "20260101T010000Z", [
                ("gpu-only", "not-applicable", "same-source"),
            ])
            completed = subprocess.run(
                ["python3", str(COMPARE), str(results), "2222222222", "reference"],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
            self.assertIn("1 regressed", completed.stdout)
            self.assertIn("gpu-only", completed.stdout)


if __name__ == "__main__":
    unittest.main()
