#!/usr/bin/env python3
"""Unit tests for .github/corpus/run-needs-corpus."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import re
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("run-needs-corpus")
WORKFLOW_DIR = Path(__file__).resolve().parents[2] / ".github" / "workflows"
LOADER = importlib.machinery.SourceFileLoader("run_needs_corpus", str(SCRIPT))
SPEC = importlib.util.spec_from_loader("run_needs_corpus", LOADER)
assert SPEC is not None
MOD = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(MOD)


class RunNeedsCorpusTest(unittest.TestCase):
    def test_full_defaults_have_in_tree_harness_recipes(self):
        # Keep this allowlist aligned with default_recipe in standard_targets.rs;
        # retired targets must remain explicit selections, not sweep defaults.
        in_tree_defaults = {"rust", "python"}
        targets, suites = MOD.resolve_targets_and_suites("full", {})
        self.assertTrue(targets)
        self.assertEqual(suites, ["reference"])
        self.assertLessEqual(set(targets), in_tree_defaults)
        self.assertEqual(
            MOD.resolve_targets_and_suites("full", {}, env_targets="ts,go,swift,c")[0],
            ["ts", "go", "swift", "c"],
        )

    def test_canonical_case_key_normalizes_behavior_main_fab(self):
        self.assertEqual(
            MOD.canonical_case_key("behavior", "fault-nuntius/nuntius-on-fault-carriers/main.fab"),
            "behavior/fault-nuntius/nuntius-on-fault-carriers",
        )
        self.assertEqual(
            MOD.canonical_case_key("behavior", "behavior/fault-nuntius/nuntius-on-fault-carriers"),
            "behavior/fault-nuntius/nuntius-on-fault-carriers",
        )
        self.assertEqual(
            MOD.canonical_case_key("reference", "concept/foo.fab"),
            "reference/concept/foo.fab",
        )
        self.assertEqual(
            MOD.canonical_case_key("product", "alias-contract-import"),
            "product/alias-contract-import",
        )

    def test_scrubbed_env_strips_all_github_tokens(self):
        env = MOD.scrubbed_env({
            "PATH": "/usr/bin",
            "GH_TOKEN": "secret1",
            "GITHUB_TOKEN": "secret2",
            "GH_READ_TOKEN": "secret3",
            "APP_TOKEN": "secret4",
            "DISPATCH_TOKEN": "secret5",
        })
        self.assertEqual(env, {"PATH": "/usr/bin"})

    def test_parse_jsonl_extracts_cases_summary_and_error_records(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.jsonl"
            p.write_text(
                "\n".join([
                    json.dumps({"type": "error", "message": "concept/direct-index.fab: case has no category"}),
                    json.dumps({
                        "type": "case",
                        "case": "fault-nuntius/foo/main.fab",
                        "status": "pass",
                        "fingerprint": "abc",
                        "reason": None,
                        "exit": 0,
                    }),
                    json.dumps({"type": "summary", "cases": 1, "passed": 1, "failed": 0, "refused": 0}),
                ]) + "\n",
                encoding="utf-8",
            )
            cases, summary, errors = MOD.parse_jsonl_file(p, "behavior")
            self.assertEqual(errors, ["concept/direct-index.fab: case has no category"])
            self.assertEqual(summary["passed"], 1)
            self.assertEqual(cases["fault-nuntius/foo/main.fab"]["canonical"], "behavior/fault-nuntius/foo")

    def test_parse_jsonl_preserves_the_refusal_class_of_a_case_row(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.jsonl"
            p.write_text(
                "\n".join([
                    json.dumps({"type": "case", "case": "reject/a.fab", "status": "refused", "refusal": "designed", "fingerprint": "fa"}),
                    json.dumps({"type": "case", "case": "reject/b.fab", "status": "refused", "refusal": "not-yet", "fingerprint": "fb"}),
                    json.dumps({"type": "case", "case": "concept/c.fab", "status": "pass", "fingerprint": "fc"}),
                    json.dumps({"type": "summary", "cases": 3, "passed": 1, "failed": 0, "refused": 2}),
                ]) + "\n",
                encoding="utf-8",
            )
            cases, _, _ = MOD.parse_jsonl_file(p, "reference")
            self.assertEqual(cases["reject/a.fab"]["refusal"], "designed")
            self.assertEqual(cases["reject/b.fab"]["refusal"], "not-yet")
            self.assertIsNone(cases["concept/c.fab"]["refusal"])

    def test_only_a_designed_refusal_satisfies_its_case(self):
        satisfied = [
            {"status": "pass"},
            {"status": "pass", "refusal": "designed"},
            {"status": "not-applicable"},
            {"status": "refused", "refusal": "designed"},
        ]
        unsatisfied = [
            None,
            {},
            {"status": "fail"},
            {"status": "refused", "refusal": "not-yet"},
            {"status": "refused", "refusal": "never"},
            {"status": "refused"},
            {"status": "refused", "refusal": None},
        ]
        for row in satisfied:
            self.assertTrue(MOD.is_satisfied(row), row)
        for row in unsatisfied:
            self.assertFalse(MOD.is_satisfied(row), row)
        self.assertTrue(MOD.is_designed_refusal({"status": "refused", "refusal": "designed"}))
        self.assertFalse(MOD.is_designed_refusal({"status": "refused", "refusal": "never"}))
        self.assertFalse(MOD.is_designed_refusal({"status": "pass", "refusal": "designed"}))

    def test_compute_suite_delta_ignores_incomplete_errored_jsonl_and_prefers_different_sha(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Good prior run at 1111111111 where c1 failed already and c2 passed
            (d / "edge-ts-1111111111-reference-20261204T100000Z.jsonl").write_text(
                "\n".join([
                    json.dumps({"type": "case", "case": "c1.fab", "status": "fail", "fingerprint": "fp1"}),
                    json.dumps({"type": "case", "case": "c2.fab", "status": "pass", "fingerprint": "fp2"}),
                    json.dumps({"type": "summary", "cases": 2, "passed": 1, "failed": 1}),
                ]) + "\n",
                encoding="utf-8",
            )
            # Broken 1-line errored JSONL at 2222222222 (no summary) — must be ignored!
            (d / "edge-ts-2222222222-reference-20261204T110000Z.jsonl").write_text(
                json.dumps({"type": "error", "message": "direct-index.fab: case has no category"}) + "\n",
                encoding="utf-8",
            )
            # First run of 3333333333 (same SHA retry scenario) where c2 regressed
            (d / "edge-ts-3333333333-reference-20261204T120000Z.jsonl").write_text(
                "\n".join([
                    json.dumps({"type": "case", "case": "c1.fab", "status": "fail", "fingerprint": "fp1"}),
                    json.dumps({"type": "case", "case": "c2.fab", "status": "fail", "fingerprint": "fp2"}),
                    json.dumps({"type": "summary", "cases": 2, "passed": 0, "failed": 2}),
                ]) + "\n",
                encoding="utf-8",
            )
            cur_path = d / "edge-ts-3333333333-reference-20261204T123000Z.jsonl"
            cur_cases = {
                "c1.fab": {"case": "c1.fab", "canonical": "reference/c1.fab", "status": "fail", "fingerprint": "fp1", "reason": "old", "exit": 1},
                "c2.fab": {"case": "c2.fab", "canonical": "reference/c2.fab", "status": "fail", "fingerprint": "fp2", "reason": "new", "exit": 1},
            }
            delta = MOD.compute_suite_delta(str(d), "edge-ts", "3333333333", "reference", cur_cases, str(cur_path))
            # Must compare against 1111111111 (skipping errored 2222222222 AND same-SHA 3333333333)
            self.assertEqual(delta["vs_sha"], "1111111111")
            # c1 was already failing (not new_failing!); c2 regressed!
            self.assertEqual([r["case"] for r in delta["regressed"]], ["reference/c2.fab"])
            self.assertEqual(delta["new_failing"], [])

    def test_compute_suite_delta_cold_run_surfaces_observed_failures_without_transition(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # No completed earlier JSONL at all: cold start.
            (d / "edge-ts-4444444444-reference-20261204T090000Z.jsonl").write_text(
                json.dumps({"type": "error", "message": "discovery aborted"}) + "\n",
                encoding="utf-8",
            )
            cur_path = d / "edge-ts-5555555555-reference-20261204T100000Z.jsonl"
            cur_cases = {
                "pass.fab": {"case": "pass.fab", "canonical": "reference/pass.fab", "status": "pass", "fingerprint": "fp-pass", "reason": None, "exit": 0},
                "fail.fab": {"case": "fail.fab", "canonical": "reference/fail.fab", "status": "fail", "fingerprint": "fp-fail", "reason": "mismatch", "exit": 1},
                "refused.fab": {"case": "refused.fab", "canonical": "reference/refused.fab", "status": "refused", "fingerprint": "fp-refused", "reason": "no target", "exit": 1},
                "na.fab": {"case": "na.fab", "canonical": "reference/na.fab", "status": "not-applicable", "fingerprint": "fp-na", "reason": "needs-device", "exit": 0},
            }
            delta = MOD.compute_suite_delta(str(d), "edge-ts", "5555555555", "reference", cur_cases, str(cur_path))
            self.assertIsNone(delta["vs_sha"])
            # No baseline, so no bucket may claim a pass-to-fail transition.
            self.assertEqual(delta["regressed"], [])
            self.assertEqual(delta["new_failing"], [])
            self.assertEqual(delta["fixed"], [])
            self.assertEqual(delta["still_regressed"], [])
            self.assertEqual(
                [(r["case"], r["status"]) for r in delta["observed_untracked"]],
                [("reference/fail.fab", "fail"), ("reference/refused.fab", "refused")],
            )

    def test_compute_suite_delta_unchanged_failing_run_still_surfaces_observed_failures(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Completed baseline where the same cases already failed/refused: no historical pass.
            (d / "edge-ts-1111111111-reference-20261204T080000Z.jsonl").write_text(
                "\n".join([
                    json.dumps({"type": "case", "case": "fail.fab", "status": "fail", "fingerprint": "fp-fail"}),
                    json.dumps({"type": "case", "case": "refused.fab", "status": "refused", "fingerprint": "fp-refused"}),
                    json.dumps({"type": "case", "case": "regressed.fab", "status": "pass", "fingerprint": "fp-regressed"}),
                    json.dumps({"type": "summary", "cases": 3, "passed": 1, "failed": 2}),
                ]) + "\n",
                encoding="utf-8",
            )
            cur_path = d / "edge-ts-2222222222-reference-20261204T090000Z.jsonl"
            cur_cases = {
                "fail.fab": {"case": "fail.fab", "canonical": "reference/fail.fab", "status": "fail", "fingerprint": "fp-fail", "reason": "mismatch", "exit": 1},
                "refused.fab": {"case": "refused.fab", "canonical": "reference/refused.fab", "status": "refused", "fingerprint": "fp-refused", "reason": "no target", "exit": 1},
                "regressed.fab": {"case": "regressed.fab", "canonical": "reference/regressed.fab", "status": "fail", "fingerprint": "fp-regressed", "reason": "mismatch", "exit": 1},
            }
            delta = MOD.compute_suite_delta(str(d), "edge-ts", "2222222222", "reference", cur_cases, str(cur_path))
            self.assertEqual(delta["vs_sha"], "1111111111")
            self.assertEqual(delta["new_failing"], [])
            self.assertEqual([r["case"] for r in delta["regressed"]], ["reference/regressed.fab"])
            # The unchanged failure/refusal without a historical pass stays visible exactly once,
            # while the genuine pass-to-fail case is reported only as regressed.
            self.assertEqual(
                [(r["case"], r["status"]) for r in delta["observed_untracked"]],
                [("reference/fail.fab", "fail"), ("reference/refused.fab", "refused")],
            )

    def test_compute_suite_delta_cold_run_keeps_designed_refusals_out_of_observed_untracked(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cur_path = d / "edge-ts-5555555555-reference-20261204T100000Z.jsonl"
            cur_cases = {
                "designed.fab": {"case": "designed.fab", "canonical": "reference/designed.fab", "status": "refused", "refusal": "designed", "fingerprint": "fp-d", "reason": "E0001", "exit": 1},
                "notyet.fab": {"case": "notyet.fab", "canonical": "reference/notyet.fab", "status": "refused", "refusal": "not-yet", "fingerprint": "fp-n", "reason": "E9001", "exit": 1},
                "never.fab": {"case": "never.fab", "canonical": "reference/never.fab", "status": "refused", "refusal": "never", "fingerprint": "fp-v", "reason": "E9002", "exit": 1},
                "untagged.fab": {"case": "untagged.fab", "canonical": "reference/untagged.fab", "status": "refused", "fingerprint": "fp-u", "reason": "no target", "exit": 1},
                "fail.fab": {"case": "fail.fab", "canonical": "reference/fail.fab", "status": "fail", "fingerprint": "fp-f", "reason": "mismatch", "exit": 1},
            }
            delta = MOD.compute_suite_delta(str(d), "edge-ts", "5555555555", "reference", cur_cases, str(cur_path))
            self.assertEqual(delta["regressed"], [])
            self.assertEqual(delta["new_failing"], [])
            self.assertEqual(delta["fixed"], [])
            self.assertEqual(delta["still_regressed"], [])
            # The designed refusal met its own oracle; every capability refusal stays visible.
            self.assertEqual(
                [(r["case"], r["status"]) for r in delta["observed_untracked"]],
                [
                    ("reference/fail.fab", "fail"),
                    ("reference/never.fab", "refused"),
                    ("reference/notyet.fab", "refused"),
                    ("reference/untagged.fab", "refused"),
                ],
            )

    def test_compute_suite_delta_treats_a_designed_refusal_as_satisfied_in_every_bucket(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            row = lambda case, status, fp, refusal=None: json.dumps(
                {"type": "case", "case": case, "status": status, "fingerprint": fp, **({"refusal": refusal} if refusal else {})}
            )
            summary = json.dumps({"type": "summary", "cases": 4, "passed": 3, "failed": 0, "refused": 1})
            # Two runs ago: everything passed except `settled`, an untagged refusal.
            (d / "edge-ts-1111111111-reference-20261204T080000Z.jsonl").write_text(
                "\n".join([
                    row("designed.fab", "pass", "fp-d"),
                    row("cap.fab", "pass", "fp-c"),
                    row("flipped.fab", "pass", "fp-f"),
                    row("settled.fab", "refused", "fp-s"),
                    summary,
                ]) + "\n",
                encoding="utf-8",
            )
            # Baseline: `designed`, `cap` and `settled` refuse, only `designed`/`settled` by design.
            (d / "edge-ts-2222222222-reference-20261204T090000Z.jsonl").write_text(
                "\n".join([
                    row("designed.fab", "refused", "fp-d", "designed"),
                    row("cap.fab", "refused", "fp-c", "not-yet"),
                    row("flipped.fab", "pass", "fp-f"),
                    row("settled.fab", "refused", "fp-s", "designed"),
                    summary,
                ]) + "\n",
                encoding="utf-8",
            )
            cur_path = d / "edge-ts-3333333333-reference-20261204T100000Z.jsonl"
            cur_cases = {
                "designed.fab": {"case": "designed.fab", "canonical": "reference/designed.fab", "status": "refused", "refusal": "designed", "fingerprint": "fp-d", "reason": "E0001", "exit": 1},
                "cap.fab": {"case": "cap.fab", "canonical": "reference/cap.fab", "status": "refused", "refusal": "not-yet", "fingerprint": "fp-c", "reason": "E9001", "exit": 1},
                "flipped.fab": {"case": "flipped.fab", "canonical": "reference/flipped.fab", "status": "refused", "refusal": "designed", "fingerprint": "fp-f", "reason": "E0002", "exit": 1},
                "settled.fab": {"case": "settled.fab", "canonical": "reference/settled.fab", "status": "pass", "fingerprint": "fp-s", "reason": None, "exit": 0},
            }
            delta = MOD.compute_suite_delta(str(d), "edge-ts", "3333333333", "reference", cur_cases, str(cur_path))
            self.assertEqual(delta["vs_sha"], "2222222222")
            # pass -> designed refusal is not a regression, and a designed refusal is not a fix in reverse.
            self.assertEqual(delta["regressed"], [])
            self.assertEqual(delta["fixed"], [])
            self.assertEqual(delta["new_failing"], [])
            # `cap` passed two runs ago and still lacks its capability; `designed` did too but is satisfied now.
            self.assertEqual([r["case"] for r in delta["still_regressed"]], ["reference/cap.fab"])
            self.assertEqual(delta["observed_untracked"], [])
        suite_results = [
            {
                "target": "clif-jit",
                "delta": {
                    "vs_sha": None,
                    "regressed": [],
                    "new_failing": [],
                    "fixed": [],
                    "still_regressed": [],
                    "observed_untracked": [
                        {"case": "behavior/a/fail", "canonical": "behavior/a/fail", "status": "fail", "reason": "E0002"},
                        {"case": "behavior/a/refused", "canonical": "behavior/a/refused", "status": "refused", "reason": "no target"},
                        {"case": "behavior/a/tracked", "canonical": "behavior/a/tracked", "status": "fail", "reason": "E0002"},
                    ],
                },
            }
        ]
        untracked = MOD.collect_untracked(suite_results, {("clif-jit", "behavior/a/tracked")})
        self.assertEqual(
            [(u["kind"], u["canonical"], u["status"]) for u in untracked],
            [
                ("observed_untracked", "behavior/a/fail", "fail"),
                ("observed_untracked", "behavior/a/refused", "refused"),
            ],
        )

    def test_compute_suite_delta_tracks_a_designed_refusal_that_stops_meeting_its_oracle(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            row = lambda case, status, fp, refusal=None: json.dumps(
                {"type": "case", "case": case, "status": status, "fingerprint": fp, **({"refusal": refusal} if refusal else {})}
            )
            summary = json.dumps({"type": "summary", "cases": 4, "passed": 0, "failed": 1, "refused": 3})
            # Two runs ago: `reject`, `late` and `cap` refuse by design; `recovering` fails.
            (d / "edge-ts-1111111111-reference-20261204T080000Z.jsonl").write_text(
                "\n".join([
                    row("reject.fab", "refused", "fp-r", "designed"),
                    row("late.fab", "refused", "fp-l", "designed"),
                    row("recovering.fab", "fail", "fp-g"),
                    row("cap.fab", "refused", "fp-c", "designed"),
                    summary,
                ]) + "\n",
                encoding="utf-8",
            )
            # Baseline: `reject` lost its diagnostic (the oracle no longer fires).
            (d / "edge-ts-2222222222-reference-20261204T090000Z.jsonl").write_text(
                "\n".join([
                    row("reject.fab", "fail", "fp-r"),
                    row("late.fab", "refused", "fp-l", "designed"),
                    row("recovering.fab", "fail", "fp-g"),
                    row("cap.fab", "refused", "fp-c", "not-yet"),
                    summary,
                ]) + "\n",
                encoding="utf-8",
            )
            cur_path = d / "edge-ts-3333333333-reference-20261204T100000Z.jsonl"
            designed = lambda case, fp: {"case": case, "canonical": f"reference/{case}", "status": "refused", "refusal": "designed", "fingerprint": fp, "reason": "E0001", "exit": 1}
            failed = lambda case, fp: {"case": case, "canonical": f"reference/{case}", "status": "fail", "fingerprint": fp, "reason": "diagnostics oracle expected a rejection, but compilation succeeded", "exit": 0}
            cur_cases = {
                "reject.fab": failed("reject.fab", "fp-r"),
                "late.fab": failed("late.fab", "fp-l"),
                "recovering.fab": designed("recovering.fab", "fp-g"),
                "cap.fab": designed("cap.fab", "fp-c"),
            }
            delta = MOD.compute_suite_delta(str(d), "edge-ts", "3333333333", "reference", cur_cases, str(cur_path))
            self.assertEqual(delta["vs_sha"], "2222222222")
            # designed -> fail is a tracked transition like pass -> fail, not an observed failure.
            self.assertEqual([r["case"] for r in delta["regressed"]], ["reference/late.fab"])
            self.assertEqual([r["case"] for r in delta["still_regressed"]], ["reference/reject.fab"])
            self.assertEqual(delta["still_regressed"][0]["last_passed_sha"], "1111111111")
            self.assertEqual(delta["new_failing"], [])
            # fail -> designed (and a closed capability gap) is a fix.
            self.assertEqual(delta["fixed"], ["reference/cap.fab", "reference/recovering.fab"])
            self.assertEqual(delta["observed_untracked"], [])

    def test_repeated_adjudication_rotates_bounded_window_and_retries_failure(self):
        rows = [
            {"case": f"case-{i:03}", "canonical": f"reference/case-{i:03}",
             "status": "refused" if i == 124 else "fail", "reason": "failure"}
            for i in range(125)
        ]
        suite = {
            "target": "clif-jit", "suite": "reference", "cases": {},
            "summary": {"cases": 125, "passed": 0, "failed": 124, "refused": 1},
            "suite_error": None, "elapsed_s": 0.5,
            "delta": {"vs_sha": None, "observed_untracked": rows},
        }
        issue = {"state": "open", "labels": [{"name": "needs:corpus-full"}], "body": ""}
        prompts = []

        def adjudicate(prompt, *args):
            payload = json.loads(prompt.split("```json\n", 1)[1].split("\n```", 1)[0])
            prompts.append(payload)
            if len(prompts) == 2:
                raise RuntimeError("adjudication failed")
            return {"summary": "covered"}, "test-model"

        with tempfile.TemporaryDirectory() as td, mock.patch.object(MOD, "HANDOFF_DIR", td), \
             mock.patch.object(MOD, "ISSUE", 42), mock.patch.object(MOD, "KIND", "full"), \
             mock.patch.object(MOD, "COMMIT", "abcdef1234"), \
             mock.patch.object(MOD, "EVENT_NAME", "workflow_dispatch"), \
             mock.patch.object(MOD, "gh_json", return_value=issue), \
             mock.patch.object(MOD, "is_trusted_author", return_value=True), \
             mock.patch.object(MOD, "resolve_targets_and_suites", return_value=(["clif-jit"], ["reference"])), \
             mock.patch.object(MOD, "run_corpus_suite", return_value=suite), \
             mock.patch.object(MOD, "load_safety_inventories", return_value=([], [])), \
             mock.patch.object(MOD, "resolve_tool_paths", return_value=("pi", "schema")), \
             mock.patch.object(MOD, "invoke_llm", side_effect=adjudicate), \
             mock.patch.object(MOD, "close_tracking_issue"):
            self.assertEqual([MOD.main() for _ in range(4)], [0, 1, 0, 0])

        windows = [p["untracked_regressions"] for p in prompts]
        self.assertTrue(all(len(w) == 60 for w in windows))
        self.assertTrue(all(p["untracked_total_count"] == 125 for p in prompts))
        self.assertEqual(windows[1], windows[2])
        self.assertEqual({x["canonical"] for w in windows for x in w}, {r["canonical"] for r in rows})
        self.assertIn("reference/case-124", {x["canonical"] for x in windows[3]})

    def test_cursor_handles_empty_and_invalid_handoff(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "adjudication-cursor.txt"
            path.write_text("invalid", encoding="utf-8")
            self.assertEqual(MOD.rotated_untracked([], td), ([], 0))
            entries = [{"case": str(i)} for i in range(61)]
            rotated, cursor = MOD.rotated_untracked(entries, td)
            self.assertEqual(rotated, entries)
            self.assertEqual(cursor, 60)
            MOD.save_adjudication_cursor(td, cursor)
            self.assertEqual(MOD.rotated_untracked(entries, td)[0][0], entries[60])

    def test_extract_issue_cases_prefers_structured_marker_skips_gpu_and_reference_prose(self):
        issue = {
            "number": 100,
            "title": "Regression: something",
            "labels": [{"name": "regression"}],
            "body": '<!-- regression-cases {"target":"clif-jit","device":"cpu","cases":["behavior/a/b/main.fab"]} -->\nText',
        }
        self.assertEqual(MOD.extract_issue_cases(issue, ["clif-jit"]), ("clif-jit", ["behavior/a/b"]))

        gpu_issue = {
            "number": 101,
            "title": "Regression: GPU issue",
            "labels": [{"name": "regression"}],
            "body": '<!-- regression-cases {"target":"clif-jit","device":"metal","cases":["reference/k.fab"]} -->',
        }
        self.assertEqual(MOD.extract_issue_cases(gpu_issue, ["clif-jit"]), (None, []))

        prose_issue = {
            "number": 7933,
            "title": "Regression: clif-jit issue",
            "labels": [{"name": "regression"}],
            "body": "Mentions reference/product prose and `reference/concept/real.fab`",
        }
        self.assertEqual(MOD.extract_issue_cases(prose_issue, ["clif-jit"]), ("clif-jit", ["reference/concept/real.fab"]))

    def test_match_open_regressions_enforces_protection_and_not_applicable_guards(self):
        observed = {
            "clif-jit": {
                "behavior/a/pass1": {"status": "pass", "reason": None},
                "behavior/a/na": {"status": "not-applicable", "reason": "needs-device"},
                "behavior/a/fail1": {"status": "fail", "reason": "E0002"},
            }
        }
        issues = [
            {
                "number": 1,
                "title": "Regression: clif-jit pass",
                "labels": [{"name": "regression"}],
                "assignees": [],
                "body": "Cases:\n- `behavior/a/pass1`",
            },
            {
                "number": 2,
                "title": "Regression: clif-jit parked",
                "labels": [{"name": "regression"}, {"name": "status:parked"}],
                "assignees": [],
                "body": "Cases:\n- `behavior/a/pass1`",
            },
            {
                "number": 3,
                "title": "Regression: clif-jit has open PR",
                "labels": [{"name": "regression"}],
                "assignees": [],
                "body": "Cases:\n- `behavior/a/pass1`",
            },
            {
                "number": 4,
                "title": "Regression: clif-jit not-applicable",
                "labels": [{"name": "regression"}],
                "assignees": [],
                "body": "Cases:\n- `behavior/a/na`",
            },
            {
                "number": 5,
                "title": "Regression: clif-jit partial",
                "labels": [{"name": "regression"}],
                "assignees": [],
                "body": "Cases:\n- `behavior/a/pass1`\n- `behavior/a/fail1`",
            },
        ]
        matched, tracked = MOD.match_open_regressions(issues, {3}, observed, ["clif-jit"])
        by_num = {m["issue"]: m for m in matched}
        self.assertTrue(by_num[1]["eligible_close"])
        self.assertFalse(by_num[2]["eligible_close"])
        self.assertTrue(by_num[2]["protected"])
        self.assertFalse(by_num[3]["eligible_close"])
        self.assertTrue(by_num[3]["protected"])
        self.assertFalse(by_num[4]["eligible_close"])
        self.assertFalse(by_num[5]["eligible_close"])
        self.assertIn(("clif-jit", "behavior/a/fail1"), tracked)

    def test_match_open_regressions_counts_a_designed_refusal_as_passed_for_close_eligibility(self):
        observed = {
            "clif-jit": {
                "reference/reject/designed.fab": {"status": "refused", "refusal": "designed", "reason": "E0001"},
                "reference/reject/notyet.fab": {"status": "refused", "refusal": "not-yet", "reason": "E9001"},
            }
        }
        issue = lambda num, *cases: {
            "number": num,
            "title": f"Regression: clif-jit reject batch {num}",
            "labels": [{"name": "regression"}],
            "assignees": [],
            "body": "Cases:\n" + "\n".join(f"- `{c}`" for c in cases),
        }
        matched, _ = MOD.match_open_regressions(
            [issue(1, "reference/reject/designed.fab"), issue(2, "reference/reject/notyet.fab"), issue(3, "reference/reject/designed.fab", "reference/reject/notyet.fab")],
            set(),
            observed,
            ["clif-jit"],
        )
        by_num = {m["issue"]: m for m in matched}
        # Every cited case met its own reject oracle: the issue is eligible to close.
        self.assertTrue(by_num[1]["eligible_close"])
        self.assertEqual(by_num[1]["passed_count"], 1)
        self.assertEqual(by_num[1]["failing"], [])
        # A capability refusal is still a non-passing refusal.
        self.assertFalse(by_num[2]["eligible_close"])
        self.assertEqual(
            by_num[2]["failing"],
            [{"case": "reference/reject/notyet.fab", "status": "refused", "reason": "E9001"}],
        )
        self.assertFalse(by_num[3]["eligible_close"])
        self.assertEqual(by_num[3]["passed_count"], 1)

    def test_validate_and_plan_actions_guardrails_observed_failures_and_infra_sig_dedupe(self):
        observed = {
            "ts": {
                "reference/already-tracked.fab": {"status": "fail", "reason": "old"},
                "reference/new-fail.fab": {"status": "fail", "reason": "mismatch"},
                "reference/actually-passed.fab": {"status": "pass", "reason": None},
            },
            "go": {},
        }
        matched = [
            {"issue": 10, "eligible_close": True, "protected": False},
            {"issue": 11, "eligible_close": False, "protected": True},
            {"issue": 12, "eligible_close": False, "protected": False},
        ]
        tracked = {("ts", "reference/already-tracked.fab")}
        suite_errors = [{"target": "ts", "suite": "reference", "rc": 78, "message": "concept/x.fab: case has no category"}]
        llm_out = {
            "summary": "Summary line.",
            "close_issues": [
                {"issue": 10, "comment": "Passed."},
                {"issue": 11, "comment": "Protected cannot close."},
                {"issue": 999, "comment": "Hallucinated."},
            ],
            "update_issues": [
                {"issue": 11, "comment": "Protected cannot update.", "reason": "x"},
                {"issue": 12, "comment": "Down to 1 failure.", "reason": "partial"},
            ],
            "create_issues": [
                {
                    "title": "Duplicate tracked",
                    "target": "ts",
                    "cases": ["reference/already-tracked.fab"],
                    "kind": "regression",
                    "body": "Already tracked.",
                },
                {
                    "title": "Hallucinated passing case",
                    "target": "ts",
                    "cases": ["reference/actually-passed.fab", "reference/nonexistent.fab"],
                    "kind": "regression",
                    "body": "Should be rejected.",
                },
                {
                    "title": "New TS failure",
                    "target": "ts",
                    "cases": ["reference/new-fail.fab"],
                    "kind": "regression",
                    "body": "Failed with mismatch.",
                },
                {
                    "title": "Broken header on concept/x.fab",
                    "target": "ts",
                    "cases": [],
                    "kind": "infra",
                    "body": "concept/x.fab missing category.",
                },
                {
                    "title": "Same header error rephrased for go",
                    "target": "go",
                    "cases": [],
                    "kind": "infra",
                    "body": "concept/x.fab lacks category header.",
                },
            ],
        }
        plan, rejected = MOD.validate_and_plan_actions(
            llm_out,
            kind="full",
            run_targets=["ts", "go"],
            observed_by_target=observed,
            matched_issues=matched,
            tracked_cases=tracked,
            open_regression_titles=[],
            existing_infra_sigs=set(),
            suite_errors=suite_errors,
            sha10="abcdef1234",
            tracking_issue=500,
        )
        self.assertEqual([c["issue"] for c in plan["close_issues"]], [10])
        self.assertEqual([u["issue"] for u in plan["update_issues"]], [12])
        self.assertEqual(len(plan["create_issues"]), 2)
        reg = [c for c in plan["create_issues"] if c["kind"] == "regression"][0]
        infra = [c for c in plan["create_issues"] if c["kind"] == "infra"][0]
        # Full secondary regressions MUST be priority:p3 without status:auto
        self.assertEqual(reg["labels"], ["faber", "regression", "priority:p3", "status:triage"])
        self.assertIn("<!-- regression-cases ", reg["body"])
        # Infra suite-blocking errors MUST be priority:p1 + status:auto and deduped across targets
        self.assertEqual(infra["labels"], ["faber", "regression", "priority:p1", "status:triage", "status:auto"])
        self.assertIn("<!-- corpus-infra ", infra["body"])
        self.assertTrue(len(rejected) >= 5)

    def test_validate_and_plan_actions_rejects_citing_a_designed_refusal(self):
        observed = {
            "ts": {
                "reference/reject/designed.fab": {"status": "refused", "refusal": "designed", "reason": "E0001"},
                "reference/reject/notyet.fab": {"status": "refused", "refusal": "not-yet", "reason": "E9001"},
            }
        }
        llm_out = {
            "summary": "Summary line.",
            "create_issues": [
                {
                    "title": "Designed refusals only",
                    "target": "ts",
                    "cases": ["reference/reject/designed.fab"],
                    "kind": "regression",
                    "body": "Every case refused with its own diagnostic.",
                },
                {
                    "title": "Capability gap",
                    "target": "ts",
                    "cases": ["reference/reject/designed.fab", "reference/reject/notyet.fab"],
                    "kind": "regression",
                    "body": "One case still lacks its capability.",
                },
            ],
        }
        plan, rejected = MOD.validate_and_plan_actions(
            llm_out,
            kind="full",
            run_targets=["ts"],
            observed_by_target=observed,
            matched_issues=[],
            tracked_cases=set(),
            open_regression_titles=[],
            existing_infra_sigs=set(),
            suite_errors=[],
            sha10="abcdef1234",
            tracking_issue=500,
        )
        # An issue citing only designed refusals has nothing untracked to file.
        self.assertEqual(len(rejected), 1)
        self.assertIn("create 'Designed refusals only' skipped: no untracked failing cases observed in this run", rejected)
        # A mixed issue keeps only the capability refusal.
        self.assertEqual(len(plan["create_issues"]), 1)
        created = plan["create_issues"][0]
        self.assertEqual(created["title"], "Capability gap")
        self.assertEqual(created["cases"], ["reference/reject/notyet.fab"])
        marker = re.search(r"<!-- regression-cases (.*?) -->", created["body"])
        self.assertIsNotNone(marker)
        self.assertEqual(json.loads(marker.group(1))["cases"], ["reference/reject/notyet.fab"])

    def test_gh_api_paginated_reaches_entries_beyond_the_former_five_page_cap(self):
        pages = {p: [{"number": p * 100 + i} for i in range(100)] for p in range(1, 8)}
        pages[8] = [{"number": 999}]
        requested: list[str] = []

        def fake_gh_json(*args, **kwargs):
            requested.append(args[1])
            page = int(re.search(r"[?&]page=(\d+)", args[1]).group(1))
            return pages.get(page, [])

        with mock.patch.object(MOD, "gh_json", side_effect=fake_gh_json):
            items = MOD.gh_api_paginated("repos/o/r/issues?state=open", require_complete=True)
        self.assertEqual(len(items), 701)
        self.assertEqual(items[-1], {"number": 999})
        self.assertEqual(len(requested), 8)

    def test_gh_api_paginated_fails_closed_when_a_safety_inventory_hits_its_bound(self):
        def fake_gh_json(*args, **kwargs):
            return [{"number": 1} for _ in range(100)]

        with mock.patch.object(MOD, "gh_json", side_effect=fake_gh_json), mock.patch.object(MOD, "MAX_INVENTORY_PAGES", 2):
            with self.assertRaises(MOD.InventoryIncomplete):
                MOD.gh_api_paginated("repos/o/r/issues?state=open", require_complete=True)
            # A bounded non-safety scan (recheck comments) keeps its short list instead.
            self.assertEqual(len(MOD.gh_api_paginated("repos/o/r/issues/1/comments", max_pages=2)), 200)

    def test_entries_beyond_the_page_cap_still_prevent_duplicate_create_and_unsafe_close(self):
        regression = {
            "number": 900,
            "title": "Regression: clif-jit untracked case",
            "labels": [{"name": "regression"}],
            "assignees": [],
            "body": (
                '<!-- regression-cases {"target":"clif-jit","device":"cpu",'
                '"cases":["behavior/a/newfail/main.fab"]} -->'
            ),
        }
        filler_issues = [{"number": n, "title": f"chore {n}", "labels": [], "body": ""} for n in range(1, 603)]
        issue_pages = {p: filler_issues[(p - 1) * 100 : p * 100] for p in range(1, 7)}
        issue_pages[7] = [regression, filler_issues[600], filler_issues[601]]
        filler_prs = [{"number": 5000 + n, "head": {"ref": f"feature/{n}"}} for n in range(1, 501)]
        pr_pages = {p: filler_prs[(p - 1) * 100 : p * 100] for p in range(1, 6)}
        pr_pages[6] = [{"number": 5600, "head": {"ref": "agent/issue-900"}}]

        def fake_gh_json(*args, **kwargs):
            path = args[1]
            page = int(re.search(r"[?&]page=(\d+)", path).group(1))
            return (pr_pages if "/pulls" in path else issue_pages).get(page, [])

        with mock.patch.object(MOD, "gh_json", side_effect=fake_gh_json):
            # The bounded read the run used before could not see either entry.
            truncated = [
                i
                for i in MOD.gh_api_paginated(f"repos/{MOD.REPO}/issues?labels=regression&state=open", max_pages=5)
                if "pull_request" not in i
            ]
            self.assertNotIn(900, [i["number"] for i in truncated])
            open_regressions, open_pr_issues = MOD.load_safety_inventories()

        self.assertIn(900, [i["number"] for i in open_regressions])
        self.assertIn(900, open_pr_issues)
        observed = {"clif-jit": {"behavior/a/newfail": {"status": "fail", "reason": "E0002"}}}
        matched, tracked = MOD.match_open_regressions(open_regressions, open_pr_issues, observed, ["clif-jit"])
        self.assertIn(("clif-jit", "behavior/a/newfail"), tracked)
        by_num = {m["issue"]: m for m in matched}
        self.assertTrue(by_num[900]["protected"])
        self.assertFalse(by_num[900]["eligible_close"])

        plan, rejected = MOD.validate_and_plan_actions(
            {
                "summary": "Run summary.",
                "close_issues": [{"issue": 900, "comment": "All cited cases passed."}],
                "update_issues": [],
                "create_issues": [
                    {
                        "title": "New clif-jit regression",
                        "target": "clif-jit",
                        "cases": ["behavior/a/newfail"],
                        "kind": "regression",
                        "body": "Fails with E0002.",
                    }
                ],
            },
            kind="full",
            run_targets=["clif-jit"],
            observed_by_target=observed,
            matched_issues=matched,
            tracked_cases=tracked,
            open_regression_titles=[{"number": i["number"], "title": i["title"]} for i in open_regressions],
            existing_infra_sigs=set(),
            suite_errors=[],
            sha10="abcdef1234",
            tracking_issue=500,
        )
        self.assertEqual(plan["close_issues"], [])
        self.assertEqual(plan["create_issues"], [])
        self.assertTrue(rejected)

        # With a passing case, the page-six PR must be the only close blocker.
        passing = {"clif-jit": {"behavior/a/newfail": {"status": "pass"}}}
        close_request = {"close_issues": [{"issue": 900, "comment": "All cited cases passed."}]}
        for pr_issues, expected_close in ((set(), True), (open_pr_issues, False)):
            with self.subTest(protected=not expected_close):
                matched, tracked = MOD.match_open_regressions(open_regressions, pr_issues, passing, ["clif-jit"])
                issue = next(m for m in matched if m["issue"] == 900)
                self.assertEqual(issue["eligible_close"], expected_close)
                self.assertEqual(issue["protected"], not expected_close)
                plan, rejected = MOD.validate_and_plan_actions(
                    close_request,
                    kind="full",
                    run_targets=["clif-jit"],
                    observed_by_target=passing,
                    matched_issues=matched,
                    tracked_cases=tracked,
                    open_regression_titles=[],
                    existing_infra_sigs=set(),
                    suite_errors=[],
                    sha10="abcdef1234",
                    tracking_issue=500,
                )
                self.assertEqual([c["issue"] for c in plan["close_issues"]], [900] if expected_close else [])
                self.assertEqual(bool(rejected), not expected_close)

    def test_main_refuses_before_acting_when_a_safety_inventory_is_incomplete(self):
        writes: list[tuple[str, str, dict | None]] = []
        tracking_issue = {
            "number": 42,
            "state": "open",
            "labels": [{"name": "needs:corpus-full"}],
            "body": "",
            "user": {"login": "operator"},
        }
        suite_result = {
            "target": "ts",
            "suite": "reference",
            "cases": {},
            "summary": {"cases": 0, "passed": 0, "failed": 0, "refused": 0},
            "suite_error": None,
            "elapsed_s": 0.5,
            "delta": {"vs_sha": None, "regressed": [], "fixed": [], "new_failing": [], "still_regressed": []},
        }

        with mock.patch.object(MOD, "ISSUE", 42), mock.patch.object(MOD, "KIND", "full"), mock.patch.object(
            MOD, "COMMIT", "abcdef1234"
        ), mock.patch.object(
            MOD, "EVENT_NAME", "workflow_dispatch"
        ), mock.patch.object(MOD, "gh_json", side_effect=lambda *a, **k: tracking_issue), mock.patch.object(
            MOD, "is_trusted_author", return_value=True
        ), mock.patch.object(MOD, "load_flow_enabled", return_value=True), mock.patch.object(
            MOD, "run_corpus_suite", return_value=suite_result
        ), mock.patch.object(
            MOD, "load_safety_inventories", side_effect=MOD.InventoryIncomplete("repos/o/r/pulls?state=open: truncated")
        ), mock.patch.object(
            MOD, "gh_api_write", side_effect=lambda method, path, payload=None: writes.append((method, path, payload))
        ), mock.patch.object(MOD, "gh", return_value=""):
            rc = MOD.main()

        self.assertEqual(rc, 2)
        # Only the tracking-issue refusal is written: nothing is filed, updated or closed.
        self.assertEqual([(m, p) for m, p, _ in writes], [("POST", f"repos/{MOD.REPO}/issues/42/comments")])
        self.assertIn("inventory-incomplete", writes[0][2]["body"])

    def test_load_safety_inventories_reports_read_failures_as_incomplete(self):
        failures = [
            RuntimeError("gh api repos/o/r/issues failed (rc=1): HTTP 502"),
            subprocess.TimeoutExpired(["gh", "api"], 90),
            json.JSONDecodeError("Expecting value", "<html>", 0),
        ]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), mock.patch.object(
                MOD, "gh_api_paginated", side_effect=failure
            ):
                with self.assertRaises(MOD.InventoryIncomplete) as ctx:
                    MOD.load_safety_inventories()
                self.assertIn(type(failure).__name__, str(ctx.exception))
        # An already-classified incomplete read is reported unchanged.
        original = MOD.InventoryIncomplete("repos/o/r/pulls?state=open: truncated")
        with mock.patch.object(MOD, "gh_api_paginated", side_effect=original):
            with self.assertRaises(MOD.InventoryIncomplete) as ctx:
                MOD.load_safety_inventories()
        self.assertIs(ctx.exception, original)

    def _run_main_with_inventory_read_failure(self, failure):
        """Run `main()` through the real inventory read with `failure`; return (rc, writes, gh_calls)."""
        writes: list[tuple[str, str, dict | None]] = []
        gh_calls: list[tuple[str, ...]] = []
        tracking_issue = {
            "number": 42,
            "state": "open",
            "labels": [{"name": "needs:corpus-full"}],
            "body": "",
            "user": {"login": "operator"},
        }
        suite_result = {
            "target": "ts",
            "suite": "reference",
            "cases": {},
            "summary": {"cases": 0, "passed": 0, "failed": 0, "refused": 0},
            "suite_error": None,
            "elapsed_s": 0.5,
            "delta": {"vs_sha": None, "regressed": [], "fixed": [], "new_failing": [], "still_regressed": []},
        }

        def fake_gh(*args, **kwargs):
            gh_calls.append(args)
            return ""

        with mock.patch.object(MOD, "ISSUE", 42), mock.patch.object(MOD, "KIND", "full"), mock.patch.object(
            MOD, "COMMIT", "abcdef1234"
        ), mock.patch.object(MOD, "EVENT_NAME", "workflow_dispatch"), mock.patch.object(
            MOD, "gh_json", side_effect=lambda *a, **k: tracking_issue
        ), mock.patch.object(
            MOD, "is_trusted_author", return_value=True
        ), mock.patch.object(
            MOD, "load_flow_enabled", return_value=True
        ), mock.patch.object(
            MOD, "run_corpus_suite", return_value=suite_result
        ), mock.patch.object(
            MOD, "gh_api_paginated", side_effect=failure
        ), mock.patch.object(
            MOD, "gh_api_write", side_effect=lambda method, path, payload=None: writes.append((method, path, payload))
        ), mock.patch.object(MOD, "gh", side_effect=fake_gh):
            rc = MOD.main()
        return rc, writes, gh_calls

    def test_main_posts_refusal_and_removes_trigger_when_an_inventory_read_fails(self):
        failures = [
            RuntimeError("gh api repos/o/r/issues failed (rc=1): HTTP 502"),
            subprocess.TimeoutExpired(["gh", "api"], 90),
            json.JSONDecodeError("Expecting value", "<html>", 0),
        ]
        label_path = f"repos/{MOD.REPO}/issues/42/labels/needs%3Acorpus-full"
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                rc, writes, gh_calls = self._run_main_with_inventory_read_failure(failure)
                self.assertEqual(rc, 2)
                # The promised refusal is posted and nothing is filed, updated or closed.
                self.assertEqual([(m, p) for m, p, _ in writes], [("POST", f"repos/{MOD.REPO}/issues/42/comments")])
                self.assertIn("inventory-incomplete", writes[0][2]["body"])
                self.assertIn(type(failure).__name__, writes[0][2]["body"])
                self.assertEqual(gh_calls, [("api", "-X", "DELETE", label_path)])

        # The second inventory read is covered too: the issue page reads clean, then the
        # open-pull-request page read fails.
        reads = {"n": 0}

        def fail_on_second_read(*args, **kwargs):
            reads["n"] += 1
            if reads["n"] == 1:
                return []
            raise RuntimeError("gh api repos/o/r/pulls failed (rc=1): HTTP 502")

        rc, writes, gh_calls = self._run_main_with_inventory_read_failure(fail_on_second_read)
        self.assertEqual(reads["n"], 2)
        self.assertEqual(rc, 2)
        self.assertEqual([(m, p) for m, p, _ in writes], [("POST", f"repos/{MOD.REPO}/issues/42/comments")])
        self.assertIn("inventory-incomplete", writes[0][2]["body"])
        self.assertEqual(gh_calls, [("api", "-X", "DELETE", label_path)])

    def test_plan_suite_timeouts_reserves_cleanup_and_caps_each_suite(self):
        full = MOD.plan_suite_timeouts(
            6, 6 * (MOD.SUITE_TIMEOUT_S + MOD.SUITE_CLEANUP_S)
        )
        self.assertEqual(full, [MOD.SUITE_TIMEOUT_S] * 6)
        self.assertEqual(MOD.plan_suite_timeouts(3, 0), [MOD.SUITE_TIMEOUT_S] * 3)
        self.assertEqual(MOD.plan_suite_timeouts(0, 100), [])

        # Configurable metadata may name more suite runs than the defaults; the total
        # timeout plus cleanup allowance must still stay inside the declared budget.
        many = MOD.plan_suite_timeouts(21, 3720)
        self.assertEqual(len(many), 21)
        self.assertTrue(all(t <= MOD.SUITE_TIMEOUT_S for t in many))
        self.assertLessEqual(sum(many) + 21 * MOD.SUITE_CLEANUP_S, 3720)
        self.assertEqual(MOD.plan_suite_timeouts(2, 10), [0, 0])

    def test_workflow_deadlines_cover_default_suite_budget_resolution_adjudication_and_reporting(self):
        def budget(name: str, *, require_llm: bool) -> tuple[int, int, int]:
            text = (WORKFLOW_DIR / name).read_text(encoding="utf-8")
            timeout_min = int(
                re.search(r"^\s*timeout-minutes:\s*(\d+)\s*$", text, re.M).group(1)
            )

            def env_int(key: str, *, required: bool = True) -> int:
                match = re.search(rf"^\s*{key}:\s*\"?([0-9]+)\"?\s*$", text, re.M)
                if not required and match is None:
                    return 0
                self.assertIsNotNone(match, f"{name} is missing {key}")
                return int(match.group(1))

            return (
                timeout_min * 60,
                env_int("SUITE_BUDGET_S"),
                env_int("LLM_MAX_SECONDS", required=require_llm),
            )

        for name, kind, require_llm in (
            ("needs-corpus-lean.yml", "lean", False),
            ("needs-corpus-full.yml", "full", True),
        ):
            deadline_s, suite_budget_s, llm_max_s = budget(name, require_llm=require_llm)
            cfg = MOD.DEFAULTS_BY_KIND[kind]
            runs = len(cfg["targets"]) * len(cfg["suites"])
            per_suite_ceiling = runs * (MOD.SUITE_TIMEOUT_S + MOD.SUITE_CLEANUP_S)
            self.assertGreaterEqual(suite_budget_s, per_suite_ceiling, name)
            self.assertEqual(
                MOD.plan_suite_timeouts(runs, suite_budget_s),
                [MOD.SUITE_TIMEOUT_S] * runs,
                name,
            )
            needed_s = (
                suite_budget_s
                + llm_max_s
                + MOD.BINARY_RESOLVE_WAIT_S
                + MOD.REPORT_RESERVE_S
            )
            self.assertLessEqual(needed_s, deadline_s, name)

    def test_run_corpus_suite_times_out_with_planned_budget_and_saves_partial_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            faber = root / "slow-faber"
            faber.write_text(
                "#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n",
                encoding="utf-8",
            )
            faber.chmod(0o755)
            results = root / "results"
            handoff = root / "handoff"
            evidence = root / "evidence"
            started = time.monotonic()
            sr = MOD.run_corpus_suite(
                str(faber),
                "clif-jit",
                "reference",
                "abc1234567",
                str(results),
                str(handoff),
                str(evidence),
                timeout_s=0.2,
            )
            elapsed = time.monotonic() - started
            self.assertEqual(sr["rc"], 124)
            self.assertFalse(sr["has_summary"])
            self.assertIn("timed out after 0.2s", sr["suite_error"]["message"])
            self.assertLess(elapsed, 5)
            self.assertEqual(list(handoff.glob("*.jsonl")), [])
            self.assertEqual(len(list(evidence.glob("*.jsonl"))), 1)
            self.assertEqual(len(list(evidence.glob("*.err"))), 1)


class EvaluateCorpusGreenTest(unittest.TestCase):
    def test_green_requires_non_empty_summaries_no_errors_and_zero_regressed_or_still_regressed(self):
        ok_suite = {"has_summary": True, "delta": {"regressed": [], "still_regressed": [], "new_failing": [{"case": "x"}]}}
        self.assertEqual(MOD.evaluate_corpus_green([ok_suite], []), (True, 0, 0, 0))
        self.assertEqual(MOD.evaluate_corpus_green([], []), (False, 0, 0, 0))
        self.assertEqual(MOD.evaluate_corpus_green([ok_suite], [{"message": "timeout"}]), (False, 0, 0, 0))
        no_summary = {"has_summary": False, "delta": {"regressed": [], "still_regressed": []}}
        self.assertEqual(MOD.evaluate_corpus_green([no_summary], []), (False, 0, 0, 0))
        regressed = {"has_summary": True, "delta": {"regressed": [{"case": "a"}, {"case": "b"}], "still_regressed": []}}
        self.assertEqual(MOD.evaluate_corpus_green([ok_suite, regressed], []), (False, 2, 0, 0))
        still_reg = {"has_summary": True, "delta": {"regressed": [], "still_regressed": [{"case": "a"}]}}
        self.assertEqual(MOD.evaluate_corpus_green([ok_suite, still_reg], []), (False, 0, 1, 0))

    def test_green_fails_when_regressed_against_saved_green_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "clif-jit-reference.jsonl").write_text(
                json.dumps({"case": "a/b.fab", "fingerprint": "fp1", "status": "pass"}) + "\n"
                + json.dumps({"type": "summary", "cases": 1, "passed": 1, "failed": 0, "refused": 0}) + "\n",
                encoding="utf-8",
            )
            sr = {
                "target": "clif-jit",
                "suite": "reference",
                "has_summary": True,
                "delta": {"regressed": [], "still_regressed": []},
                "cases": {"a/b.fab": {"fingerprint": "fp1", "status": "fail", "canonical": "reference/a/b.fab"}},
            }
            self.assertEqual(MOD.evaluate_corpus_green([sr], [], green_baseline_dir=str(base)), (False, 0, 0, 1))
            sr_ok = {
                **sr,
                "cases": {"a/b.fab": {"fingerprint": "fp1", "status": "pass", "canonical": "reference/a/b.fab"}},
            }
            self.assertEqual(MOD.evaluate_corpus_green([sr_ok], [], green_baseline_dir=str(base)), (True, 0, 0, 0))

    def test_green_baseline_ignores_designed_refusals_but_counts_capability_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "clif-jit-reference.jsonl").write_text(
                json.dumps({"case": "reject/designed.fab", "fingerprint": "fp1", "status": "pass"}) + "\n"
                + json.dumps({"case": "reject/cap.fab", "fingerprint": "fp2", "status": "pass"}) + "\n"
                + json.dumps({"type": "summary", "cases": 2, "passed": 2, "failed": 0, "refused": 0}) + "\n",
                encoding="utf-8",
            )
            sr = {
                "target": "clif-jit",
                "suite": "reference",
                "has_summary": True,
                "delta": {"regressed": [], "still_regressed": []},
                "cases": {
                    "reject/designed.fab": {"fingerprint": "fp1", "status": "refused", "refusal": "designed", "canonical": "reference/reject/designed.fab"},
                    "reject/cap.fab": {"fingerprint": "fp2", "status": "refused", "refusal": "not-yet", "canonical": "reference/reject/cap.fab"},
                },
            }
            self.assertEqual(
                [c["canonical"] for c in MOD.collect_green_baseline_regressions([sr], str(base))],
                ["reference/reject/cap.fab"],
            )
            self.assertEqual(MOD.evaluate_corpus_green([sr], [], green_baseline_dir=str(base)), (False, 0, 0, 1))
            sr_ok = {
                **sr,
                "cases": {
                    "reject/designed.fab": {"fingerprint": "fp1", "status": "refused", "refusal": "designed", "canonical": "reference/reject/designed.fab"},
                    "reject/cap.fab": {"fingerprint": "fp2", "status": "pass", "canonical": "reference/reject/cap.fab"},
                },
            }
            self.assertEqual(MOD.evaluate_corpus_green([sr_ok], [], green_baseline_dir=str(base)), (True, 0, 0, 0))

    def test_green_baseline_counts_a_designed_refusal_that_stops_meeting_its_oracle(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "clif-jit-reference.jsonl").write_text(
                json.dumps({"case": "reject/kept.fab", "fingerprint": "fp1", "status": "refused", "refusal": "designed"}) + "\n"
                + json.dumps({"case": "reject/lost.fab", "fingerprint": "fp2", "status": "refused", "refusal": "designed"}) + "\n"
                + json.dumps({"case": "other/skipped.fab", "fingerprint": "fp3", "status": "not-applicable"}) + "\n"
                + json.dumps({"type": "summary", "cases": 3, "passed": 0, "failed": 0, "refused": 2}) + "\n",
                encoding="utf-8",
            )
            sr = {
                "target": "clif-jit",
                "suite": "reference",
                "has_summary": True,
                "delta": {"regressed": [], "still_regressed": []},
                "cases": {
                    "reject/kept.fab": {"fingerprint": "fp1", "status": "refused", "refusal": "designed", "canonical": "reference/reject/kept.fab"},
                    "reject/lost.fab": {"fingerprint": "fp2", "status": "fail", "canonical": "reference/reject/lost.fab"},
                    "other/skipped.fab": {"fingerprint": "fp3", "status": "fail", "canonical": "reference/other/skipped.fab"},
                },
            }
            # `lost` met its oracle in the last-green baseline; a row that never ran is not a baseline.
            self.assertEqual(
                [c["canonical"] for c in MOD.collect_green_baseline_regressions([sr], str(base))],
                ["reference/reject/lost.fab"],
            )
            self.assertEqual(MOD.evaluate_corpus_green([sr], [], green_baseline_dir=str(base)), (False, 0, 0, 1))

    def test_first_regressed_ledger_prunes_a_case_that_now_refuses_as_designed(self):
        initial = {
            "clif-jit:reference/reject/a.fab": {"issue": 100, "sha": "aaaaaaaaaa", "kind": "regressed", "recorded_at": "t0"},
            "clif-jit:reference/reject/b.fab": {"issue": 100, "sha": "aaaaaaaaaa", "kind": "regressed", "recorded_at": "t0"},
        }
        suite_results = [{"target": "clif-jit", "suite": "reference", "has_summary": True, "delta": MOD._empty_delta()}]
        observed = {
            "clif-jit": {
                "reference/reject/a.fab": {"status": "refused", "refusal": "designed"},
                "reference/reject/b.fab": {"status": "refused", "refusal": "never"},
            }
        }
        updated = MOD.update_first_regressed(initial, suite_results, observed, "bbbbbbbbbb", issue_num=0)
        self.assertNotIn("clif-jit:reference/reject/a.fab", updated)
        self.assertIn("clif-jit:reference/reject/b.fab", updated)

    def test_first_regressed_ledger_seeds_still_regressed_and_vs_green_first_sightings(self):
        suite_results = [
            {
                "target": "clif-jit",
                "suite": "behavior",
                "has_summary": True,
                "delta": {
                    **MOD._empty_delta(),
                    "still_regressed": [
                        {
                            "case": "behavior/legacy/main.fab",
                            "canonical": "behavior/legacy",
                            "status": "fail",
                            "reason": "E0001",
                        }
                    ],
                },
            }
        ]
        observed = {"clif-jit": {"behavior/legacy": {"canonical": "behavior/legacy", "status": "fail"}}}
        vs_green = [
            {
                "target": "clif-jit",
                "suite": "behavior",
                "case": "behavior/aged/main.fab",
                "canonical": "behavior/aged",
                "status": "fail",
                "reason": "E0999",
            }
        ]
        updated = MOD.update_first_regressed(
            {},
            suite_results,
            observed,
            "cccccccccc",
            issue_num=12959,
            vs_green_cases=vs_green,
        )
        self.assertEqual(updated["clif-jit:behavior/legacy"]["issue"], 12959)
        self.assertEqual(updated["clif-jit:behavior/legacy"]["kind"], "still_regressed")
        self.assertEqual(updated["clif-jit:behavior/legacy"]["sha"], "cccccccccc")
        self.assertEqual(updated["clif-jit:behavior/aged"]["issue"], 12959)
        self.assertEqual(updated["clif-jit:behavior/aged"]["kind"], "vs_green")
        # Existing origins are preserved (never overwritten by a later close-only run).
        seeded = {
            "clif-jit:behavior/legacy": {
                "issue": 100,
                "sha": "aaaaaaaaaa",
                "kind": "regressed",
                "recorded_at": "t0",
            }
        }
        preserved = MOD.update_first_regressed(
            seeded,
            suite_results,
            observed,
            "cccccccccc",
            issue_num=12959,
            vs_green_cases=vs_green,
        )
        self.assertEqual(preserved["clif-jit:behavior/legacy"]["issue"], 100)
        self.assertEqual(preserved["clif-jit:behavior/aged"]["issue"], 12959)


class CadenceModeTest(unittest.TestCase):
    def test_queued_cadence_rechecks_target_switch(self):
        import sys
        import textwrap
        import tomllib

        config = (WORKFLOW_DIR.parent / "shipyard/config.toml").read_text()
        workflow = (WORKFLOW_DIR / "corpus.yml").read_text()
        guard = textwrap.dedent(workflow.split("<<'PY'\n", 1)[1].split("\n          PY", 1)[0])
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "config.toml"
            output = Path(tmp) / "output"
            def check(name, target, text, expected):
                settings.write_text(text)
                output.write_text("")
                subprocess.run([sys.executable, "-c", guard, str(settings)], check=True,
                               env={"JOB_NAME": name, "CORPUS_TARGETS": target, "GITHUB_OUTPUT": str(output)})
                self.assertEqual(output.read_text().strip(), f"enabled={expected}")

            for name, job in tomllib.loads(config)["workflows"].items():
                if job.get("workflow") == "corpus.yml":
                    expected = "true" if job["enabled"] and job["every"] != "off" else "false"
                    check(name, job["inputs"]["target"], config, expected)
            sample = '[workflows.corpus-go]\nworkflow="corpus.yml"\ninputs={target="go"}\nevery="6h"\n'
            check("corpus-go", "go", sample + "enabled=false", "false")
            check("corpus-go", "go", sample.replace("6h", "off"), "false")
            check("corpus-go", "rust", sample, "false")
            check("removed", "go", sample, "false")
            check("", "go", sample, "true")


    def test_resolve_targets_and_suites_honors_env_overrides_and_rejects_unknown(self):
        self.assertEqual(
            MOD.resolve_targets_and_suites("full", {}, env_targets="rust", env_suites="reference"),
            (["rust"], ["reference"]),
        )
        self.assertEqual(
            MOD.resolve_targets_and_suites("full", {}, env_targets="go, ts go", env_suites="reference product"),
            (["go", "ts"], ["reference", "product"]),
        )
        with self.assertRaises(ValueError):
            MOD.resolve_targets_and_suites("full", {}, env_targets="not-a-target", env_suites="reference")
        with self.assertRaises(ValueError):
            MOD.resolve_targets_and_suites("full", {}, env_targets="rust", env_suites="unknown-suite")

    def test_cadence_mode_runs_without_tracking_issue_and_writes_step_summary(self):
        import os
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            summary_file = root / "summary.md"
            handoff = root / "handoff"
            evidence = root / "evidence"
            results = root / "results"
            handoff.mkdir()
            evidence.mkdir()
            results.mkdir()
            fake_sr = {
                "target": "rust",
                "suite": "reference",
                "elapsed_s": 1.2,
                "rc": 0,
                "has_summary": True,
                "summary": {"cases": 10, "passed": 10, "failed": 0, "refused": 0},
                "cases": {},
                "suite_error": None,
                "delta": {"vs_sha": None, "regressed": [], "still_regressed": [], "fixed": [], "new_failing": []},
                "jsonl_name": "edge-rust-abcdef1234-reference.jsonl",
            }
            llm_reply = {"summary": "Rust reference clean.", "close_issues": [], "update_issues": [], "create_issues": []}
            with (
                mock.patch.object(MOD, "KIND", "full"),
                mock.patch.object(MOD, "ISSUE", 0),
                mock.patch.object(MOD, "CADENCE_MODE", True),
                mock.patch.object(MOD, "CORPUS_TARGETS", "rust"),
                mock.patch.object(MOD, "CORPUS_SUITES", "reference"),
                mock.patch.object(MOD, "COMMIT", "abcdef1234567890"),
                mock.patch.object(MOD, "RESULTS", str(results)),
                mock.patch.object(MOD, "HANDOFF_DIR", str(handoff)),
                mock.patch.object(MOD, "EVIDENCE_DIR", str(evidence)),
                mock.patch.object(MOD, "RUN_URL", "https://example.invalid/runs/1"),
                mock.patch.object(MOD, "run_corpus_suite", return_value=fake_sr) as m_run,
                mock.patch.object(MOD, "load_safety_inventories", return_value=([], set())),
                mock.patch.object(MOD, "resolve_tool_paths", return_value=("/bin/true", "/tmp/schema.json")),
                mock.patch.object(MOD, "invoke_llm", return_value=(llm_reply, "gpt-6-luna")),
                mock.patch.object(MOD, "gh_api_write") as m_write,
                mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_file)}),
            ):
                rc = MOD.main()
            self.assertEqual(rc, 0)
            m_run.assert_called_once()
            self.assertEqual(m_run.call_args.args[1], "rust")
            self.assertEqual(m_run.call_args.args[2], "reference")
            m_write.assert_not_called()
            self.assertIn("Rust reference clean.", summary_file.read_text(encoding="utf-8"))

    def test_cadence_mode_rejects_positive_issue(self):
        with (
            mock.patch.object(MOD, "KIND", "full"),
            mock.patch.object(MOD, "ISSUE", 99),
            mock.patch.object(MOD, "CADENCE_MODE", True),
        ):
            with self.assertRaises(SystemExit):
                MOD.main()


class DeterministicLeanFlowTest(unittest.TestCase):
    def test_emitter_gate_first_failure_repeat_recovery_and_relapse(self):
        import os

        sha = "a" * 40
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"EDGE_BUILD": "true"}), \
                mock.patch.object(MOD, "EVIDENCE_DIR", td):
            root = Path(td)
            verdict = root / "verdict.json"
            def run(number, passed, *, owner="faberlang/faber", kind="builtin", tag=None):
                platforms = {}
                for triple in MOD.EDGE_TRIPLES:
                    checks = {t: dict(tag=f"faber-emit-{t}-v1.0.0", owner=f"faberlang/faber-emit-{t}",
                                      kind="release", passed=True) for t in MOD.STABLE_EMITTERS}
                    checks["odin"] = dict(tier="preview", passed=False, tag=sha, kind="workspace",
                                          owner="faberlang/faber-emit", error="preview mismatch")
                    if not passed:
                        checks["python"] = dict(
                            tag=tag or sha, owner=owner, kind=kind,
                            passed=False, error="HIR schema mismatch",
                        )
                    platforms[triple] = {"emitters": dict(sha=sha, triple=triple, checks=checks)}
                (root / "edge.json").write_text(json.dumps(dict(sha=sha, platforms=platforms)))
                sr = dict(target="clif-jit", suite="reference", elapsed_s=1, has_summary=True,
                          summary={}, cases={}, suite_error=None, delta={"vs_sha": None})
                rc, writes, _ = self._run_lean_main(issue_num=number, sha=sha, suite_results=[sr],
                                                    handoff_dir=td, verdict_path=str(verdict))
                self.assertEqual(rc, 0)
                result = json.loads(verdict.read_text())
                self.assertIs(result["green"], passed)
                self.assertIs(result["emitters_green"], passed)
                self.assertEqual(len(result["emitters"]), 14)
                return writes

            # Built-in (faberlang/faber) stable emitter failure enters radix triage and tracks repeat/recovery/relapse.
            first = run(100, False)
            self.assertIn("HIR schema mismatch", first[0][2]["body"])
            self.assertEqual(first[1][2]["labels"], MOD.LEAN_TRIAGE_LABELS)
            repeat = run(101, False)
            self.assertIn("Tracked by: #100", repeat[0][2]["body"])
            self.assertFalse(any(path.endswith("/labels") for _, path, _ in repeat))
            run(102, True)
            self.assertFalse(MOD.load_first_regressed(td))
            self.assertEqual(run(103, False)[1][2]["labels"], MOD.LEAN_TRIAGE_LABELS)

            # External-repo stable emitter failure still blocks edge promotion (green=False, emitters_green=False),
            # includes the failure reason in the rollup, and closes the radix tracking issue without radix triage.
            ext = run(104, False, owner="faberlang/faber-emit-python", kind="release", tag="faber-emit-python-v1.0.0")
            self.assertIn("HIR schema mismatch", ext[0][2]["body"])
            self.assertIn("not `faberlang/faber` triage", ext[0][2]["body"])
            self.assertFalse(any(path.endswith("/labels") for _, path, _ in ext))
            self.assertEqual(ext[-1], ("PATCH", f"repos/{MOD.REPO}/issues/104", {"state": "closed", "state_reason": "completed"}))

    def test_lean_uses_pinned_emitter_asset(self):
        producer = (WORKFLOW_DIR / "build-faber.yml").read_text()
        consumer = (WORKFLOW_DIR / "needs-corpus-lean.yml").read_text()
        self.assertIn('pinned="$dist/edge-emitters-$SHA.json"', producer)
        self.assertLess(producer.index('--clobber "$pinned"'), producer.index('echo "published=true"'))
        self.assertIn('--pattern "edge-emitters-$COMMIT.json" --output "$out"', consumer)
        self.assertNotIn('--pattern edge.json --output', consumer)

    def test_hourly_publishes_danger_zone_and_green_lean_promotes_to_edge(self):
        producer = (WORKFLOW_DIR / "build-faber.yml").read_text()
        consumer = (WORKFLOW_DIR / "needs-corpus-lean.yml").read_text()
        self.assertIn("TAG: faber-danger-zone", producer)
        self.assertIn('"build_run_id": int(os.environ["BUILD_RUN_ID"])', producer)
        self.assertIn('$dist/danger-zone.json', producer)
        self.assertIn('DANGER_ZONE_TAG: faber-danger-zone', consumer)
        self.assertIn('EDGE_TAG: faber-edge', consumer)
        self.assertIn('permission-actions: read', consumer)
        self.assertIn('gh release upload "$EDGE_TAG" --repo "$RELEASE_REPO" --clobber "${archive_files[@]}"', consumer)
        self.assertIn('gh release upload "$EDGE_TAG" --repo "$RELEASE_REPO" --clobber "${meta_files[@]}"', consumer)
        self.assertLess(
            consumer.index('gh release upload "$EDGE_TAG" --repo "$RELEASE_REPO" --clobber "${archive_files[@]}"'),
            consumer.index('gh release upload "$EDGE_TAG" --repo "$RELEASE_REPO" --clobber "${meta_files[@]}"'),
        )
        self.assertNotIn("mapfile", consumer)

    def test_in_tree_emitter_receipts_must_match_compiler_revision(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "edge.json"
            sha = "a" * 40
            for tag, expected in ((sha, "pass"), ("b" * 40, "fail")):
                item = dict(tier="preview", owner=MOD.REPO, tag=tag, kind="workspace", passed=True)
                platforms = {
                    t: {"emitters": dict(sha=sha, triple=t, checks={"workspace-python": item})}
                    for t in MOD.EDGE_TRIPLES
                }
                path.write_text(json.dumps(dict(sha=sha, platforms=platforms)))
                cases = MOD.emitter_results(path, sha)
                for t in MOD.EDGE_TRIPLES:
                    self.assertEqual(cases[f"compat/workspace-python/{t}"]["status"], expected)

    def test_emitter_receipts_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "edge.json"
            sha = "a" * 40
            self.assertTrue(all(c["status"] == "fail" for c in MOD.emitter_results(path, sha).values()))
            platforms = {}
            for triple, version in zip(MOD.EDGE_TRIPLES, ("1.0.0", "1.1.0")):
                checks = {"rust": dict(tag="faber-emit-rust-v" + version, kind="release", owner="faberlang/faber-emit-rust", passed=True)}
                platforms[triple] = {"emitters": dict(sha=sha, triple=triple, checks=checks)}
            path.write_text(json.dumps(dict(sha=sha, platforms=platforms)))
            for want in (sha, "b" * 40):
                self.assertTrue(all(c["status"] == "fail" for c in MOD.emitter_results(path, want).values()))

    def _run_lean_main(
        self,
        *,
        issue_num: int,
        sha: str,
        suite_results: list[dict],
        handoff_dir: str,
        baseline_dir: str = "",
        verdict_path: str = "",
    ) -> tuple[int, list[tuple[str, str, dict | None]], list[tuple[str, ...]]]:
        import os

        writes: list[tuple[str, str, dict | None]] = []
        gh_calls: list[tuple[str, ...]] = []
        tracking_issue = {
            "number": issue_num,
            "state": "open",
            "labels": [{"name": "corpus-report"}, {"name": "needs:corpus-lean"}],
            "body": "",
            "user": {"login": "faber-romanus-agents[bot]"},
        }
        suites = [sr["suite"] for sr in suite_results]
        it = iter(suite_results)

        env_extra = {
            "EDGE_GREEN_BASELINE_DIR": baseline_dir,
            "VERDICT_PATH": verdict_path,
        }
        with (
            mock.patch.object(MOD, "KIND", "lean"),
            mock.patch.object(MOD, "ISSUE", issue_num),
            mock.patch.object(MOD, "CADENCE_MODE", False),
            mock.patch.object(MOD, "COMMIT", sha),
            mock.patch.object(MOD, "HANDOFF_DIR", handoff_dir),
            mock.patch.object(MOD, "EVENT_NAME", "issues"),
            mock.patch.object(MOD, "RUN_URL", "https://example.invalid/runs/1"),
            mock.patch.object(MOD, "gh_json", return_value=tracking_issue),
            mock.patch.object(MOD, "is_trusted_author", return_value=True),
            mock.patch.object(MOD, "load_flow_enabled", return_value=True),
            mock.patch.object(MOD, "resolve_targets_and_suites", return_value=(["clif-jit"], suites)),
            mock.patch.object(MOD, "run_corpus_suite", side_effect=lambda *a, **k: next(it)),
            mock.patch.object(MOD, "invoke_llm", side_effect=AssertionError("lean must not invoke LLM")),
            mock.patch.object(
                MOD, "load_safety_inventories", side_effect=AssertionError("lean must not load safety inventories")
            ),
            mock.patch.object(
                MOD, "gh_api_write", side_effect=lambda method, path, payload=None: writes.append((method, path, payload))
            ),
            mock.patch.object(MOD, "gh", side_effect=lambda *args, **kwargs: gh_calls.append(args) or ""),
            mock.patch.dict(os.environ, env_extra),
        ):
            rc = MOD.main()
        return rc, writes, gh_calls

    def test_new_regressions_keep_issue_open_with_triage_and_p1_and_record_origin(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            verdict_path = root / "verdict.json"
            handoff.mkdir()
            sr = {
                "target": "clif-jit",
                "suite": "behavior",
                "elapsed_s": 10.0,
                "rc": 1,
                "has_summary": True,
                "summary": {"cases": 2, "passed": 1, "failed": 1, "refused": 0},
                "cases": {
                    "ok/main.fab": {"canonical": "behavior/ok", "status": "pass", "fingerprint": "fp-ok"},
                    "broken/main.fab": {"canonical": "behavior/broken", "status": "fail", "reason": "E1273 `bad`", "fingerprint": "fp-b"},
                },
                "suite_error": None,
                "delta": {
                    "vs_sha": "1111111111",
                    "regressed": [
                        {"case": "behavior/broken/main.fab", "canonical": "behavior/broken", "status": "fail", "reason": "E1273 `bad`"}
                    ],
                    "new_failing": [],
                    "fixed": [],
                    "still_regressed": [],
                    "observed_untracked": [],
                },
                "jsonl_name": "edge-clif-jit-2222222222-behavior.jsonl",
            }
            rc, writes, gh_calls = self._run_lean_main(
                issue_num=12954,
                sha="2222222222aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                suite_results=[sr],
                handoff_dir=str(handoff),
                verdict_path=str(verdict_path),
            )
            self.assertEqual(rc, 0)
            # Comment is posted FIRST, then labels added; issue is NOT closed!
            self.assertEqual(
                [(m, p) for m, p, _ in writes],
                [
                    ("POST", f"repos/{MOD.REPO}/issues/12954/comments"),
                    ("POST", f"repos/{MOD.REPO}/issues/12954/labels"),
                ],
            )
            comment = writes[0][2]["body"]
            self.assertIn("### New Regressions (1)", comment)
            self.assertIn("`behavior/broken`", comment)
            self.assertIn("E1273 'bad'", comment)
            self.assertIn("<!-- regression-cases ", comment)
            self.assertEqual(writes[1][2], {"labels": ["faber", "regression", "priority:p1", "status:triage"]})
            # Both corpus-report and needs:corpus-lean are stripped so triage/pick won't skip the issue.
            self.assertEqual(
                gh_calls,
                [
                    ("api", "-X", "DELETE", f"repos/{MOD.REPO}/issues/12954/labels/corpus-report"),
                    ("api", "-X", "DELETE", f"repos/{MOD.REPO}/issues/12954/labels/needs%3Acorpus-lean"),
                ],
            )
            ledger = MOD.load_first_regressed(str(handoff))
            self.assertEqual(ledger["clif-jit:behavior/broken"]["issue"], 12954)
            self.assertEqual(ledger["clif-jit:behavior/broken"]["sha"], "2222222222")
            verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
            self.assertFalse(verdict["green"])
            self.assertEqual(verdict["regressed"], 1)

    def test_close_only_run_seeds_untracked_still_regressed_and_vs_green_origins(self):
        """Rollout / legacy still_regressed+vs_green with an empty ledger must seed origins (#12959)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            baseline = root / "baseline"
            verdict_path = root / "verdict.json"
            handoff.mkdir()
            baseline.mkdir()
            (baseline / "clif-jit-behavior.jsonl").write_text(
                json.dumps({"case": "aged/main.fab", "fingerprint": "fp-aged", "status": "pass"}) + "\n"
                + json.dumps({"type": "summary", "cases": 1, "passed": 1, "failed": 0, "refused": 0}) + "\n",
                encoding="utf-8",
            )
            sr = {
                "target": "clif-jit",
                "suite": "behavior",
                "elapsed_s": 10.0,
                "rc": 1,
                "has_summary": True,
                "summary": {"cases": 2, "passed": 0, "failed": 2, "refused": 0},
                "cases": {
                    "broken/main.fab": {
                        "canonical": "behavior/broken",
                        "status": "fail",
                        "reason": "E1273",
                        "fingerprint": "fp-b",
                    },
                    "aged/main.fab": {
                        "canonical": "behavior/aged",
                        "status": "fail",
                        "reason": "E0999",
                        "fingerprint": "fp-aged",
                    },
                },
                "suite_error": None,
                "delta": {
                    "vs_sha": "2222222222",
                    "regressed": [],
                    "new_failing": [],
                    "fixed": [],
                    "still_regressed": [
                        {
                            "case": "behavior/broken/main.fab",
                            "canonical": "behavior/broken",
                            "status": "fail",
                            "reason": "E1273",
                            "last_passed_sha": "1111111111",
                        }
                    ],
                    "observed_untracked": [],
                },
                "jsonl_name": "edge-clif-jit-3333333333-behavior.jsonl",
            }
            rc, writes, _ = self._run_lean_main(
                issue_num=12980,
                sha="3333333333bbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                suite_results=[sr],
                handoff_dir=str(handoff),
                baseline_dir=str(baseline),
                verdict_path=str(verdict_path),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(writes[-1], ("PATCH", f"repos/{MOD.REPO}/issues/12980", {"state": "closed", "state_reason": "completed"}))
            comment = writes[0][2]["body"]
            self.assertIn("### Still Regressed (2)", comment)
            # Self-seeded origins are not linked as Tracked by on the seeding issue itself.
            self.assertNotIn("Tracked by:", comment)
            ledger = MOD.load_first_regressed(str(handoff))
            self.assertEqual(ledger["clif-jit:behavior/broken"]["issue"], 12980)
            self.assertEqual(ledger["clif-jit:behavior/broken"]["kind"], "still_regressed")
            self.assertEqual(ledger["clif-jit:behavior/aged"]["issue"], 12980)
            self.assertEqual(ledger["clif-jit:behavior/aged"]["kind"], "vs_green")
            self.assertEqual(ledger["clif-jit:behavior/broken"]["sha"], "3333333333")

            # A later close-only run on a new tracking issue links back to the seeded origins.
            handoff2 = root / "handoff2"
            handoff2.mkdir()
            MOD.save_first_regressed(str(handoff2), ledger)
            rc2, writes2, _ = self._run_lean_main(
                issue_num=12981,
                sha="4444444444cccccccccccccccccccccccccccccc",
                suite_results=[sr],
                handoff_dir=str(handoff2),
                baseline_dir=str(baseline),
                verdict_path=str(root / "verdict2.json"),
            )
            self.assertEqual(rc2, 0)
            comment2 = writes2[0][2]["body"]
            self.assertIn("Tracked by: #12980", comment2)
            self.assertIn("first regressed in #12980 at `3333333333`", comment2)
            self.assertEqual(MOD.load_first_regressed(str(handoff2))["clif-jit:behavior/broken"]["issue"], 12980)

    def test_no_new_regressions_closes_issue_and_links_still_regressed_to_origin_issues(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            baseline = root / "baseline"
            verdict_path = root / "verdict.json"
            handoff.mkdir()
            baseline.mkdir()
            # Pre-seed origin ledger: one still_regressed case, one aged-out vs_green case,
            # and one case that now passes (prior work, should be pruned!).
            MOD.save_first_regressed(
                str(handoff),
                {
                    "clif-jit:behavior/broken": {"issue": 12954, "sha": "2222222222", "kind": "regressed", "recorded_at": "2026-12-10T11:00:00Z"},
                    "clif-jit:behavior/aged": {"issue": 12900, "sha": "1010101010", "kind": "regressed", "recorded_at": "2026-12-10T01:00:00Z"},
                    "clif-jit:behavior/fixed": {"issue": 12800, "sha": "0909090909", "kind": "regressed", "recorded_at": "2026-12-10T00:00:00Z"},
                },
            )
            (baseline / "clif-jit-behavior.jsonl").write_text(
                json.dumps({"case": "aged/main.fab", "fingerprint": "fp-aged", "status": "pass"}) + "\n"
                + json.dumps({"type": "summary", "cases": 1, "passed": 1, "failed": 0, "refused": 0}) + "\n",
                encoding="utf-8",
            )
            sr = {
                "target": "clif-jit",
                "suite": "behavior",
                "elapsed_s": 10.0,
                "rc": 1,
                "has_summary": True,
                "summary": {"cases": 3, "passed": 1, "failed": 2, "refused": 0},
                "cases": {
                    "broken/main.fab": {"canonical": "behavior/broken", "status": "fail", "reason": "E1273", "fingerprint": "fp-b"},
                    "aged/main.fab": {"canonical": "behavior/aged", "status": "fail", "reason": "E0999", "fingerprint": "fp-aged"},
                    "fixed/main.fab": {"canonical": "behavior/fixed", "status": "pass", "fingerprint": "fp-fixed"},
                },
                "suite_error": None,
                "delta": {
                    "vs_sha": "2222222222",
                    "regressed": [],
                    "new_failing": [],
                    "fixed": ["behavior/fixed/main.fab"],
                    "still_regressed": [
                        {"case": "behavior/broken/main.fab", "canonical": "behavior/broken", "status": "fail", "reason": "E1273", "last_passed_sha": "1111111111"}
                    ],
                    "observed_untracked": [],
                },
                "jsonl_name": "edge-clif-jit-3333333333-behavior.jsonl",
            }
            rc, writes, gh_calls = self._run_lean_main(
                issue_num=12960,
                sha="3333333333bbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                suite_results=[sr],
                handoff_dir=str(handoff),
                baseline_dir=str(baseline),
                verdict_path=str(verdict_path),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                [(m, p) for m, p, _ in writes],
                [
                    ("POST", f"repos/{MOD.REPO}/issues/12960/comments"),
                    ("PATCH", f"repos/{MOD.REPO}/issues/12960"),
                ],
            )
            self.assertEqual(writes[1][2], {"state": "closed", "state_reason": "completed"})
            self.assertEqual(
                gh_calls,
                [("api", "-X", "DELETE", f"repos/{MOD.REPO}/issues/12960/labels/needs%3Acorpus-lean")],
            )
            comment = writes[0][2]["body"]
            self.assertIn("### Still Regressed (2)", comment)
            self.assertIn("Tracked by: #12900, #12954", comment)
            self.assertIn("first regressed in #12954 at `2222222222`", comment)
            self.assertIn("first regressed in #12900 at `1010101010`", comment)
            # Passing case was pruned; older regressions kept their original issue numbers.
            ledger = MOD.load_first_regressed(str(handoff))
            self.assertNotIn("clif-jit:behavior/fixed", ledger)
            self.assertEqual(ledger["clif-jit:behavior/broken"]["issue"], 12954)
            self.assertEqual(ledger["clif-jit:behavior/aged"]["issue"], 12900)
            verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
            self.assertFalse(verdict["green"])
            self.assertEqual(verdict["still_regressed"], 1)
            self.assertEqual(verdict["vs_green"], 1)

    def test_clean_green_run_closes_issue_writes_green_verdict_and_prunes_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            verdict_path = root / "verdict.json"
            handoff.mkdir()
            MOD.save_first_regressed(
                str(handoff),
                {"clif-jit:behavior/broken": {"issue": 12954, "sha": "2222222222", "kind": "regressed", "recorded_at": "2026-12-10T11:00:00Z"}},
            )
            sr = {
                "target": "clif-jit",
                "suite": "behavior",
                "elapsed_s": 10.0,
                "rc": 0,
                "has_summary": True,
                "summary": {"cases": 1, "passed": 1, "failed": 0, "refused": 0},
                "cases": {"broken/main.fab": {"canonical": "behavior/broken", "status": "pass", "fingerprint": "fp-b"}},
                "suite_error": None,
                "delta": {"vs_sha": "2222222222", "regressed": [], "new_failing": [], "fixed": ["behavior/broken/main.fab"], "still_regressed": [], "observed_untracked": []},
                "jsonl_name": "edge-clif-jit-4444444444-behavior.jsonl",
            }
            rc, writes, _ = self._run_lean_main(
                issue_num=12961,
                sha="4444444444cccccccccccccccccccccccccccccc",
                suite_results=[sr],
                handoff_dir=str(handoff),
                verdict_path=str(verdict_path),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(writes[-1], ("PATCH", f"repos/{MOD.REPO}/issues/12961", {"state": "closed", "state_reason": "completed"}))
            self.assertIn("edge gate is GREEN", writes[0][2]["body"])
            self.assertEqual(MOD.load_first_regressed(str(handoff)), {})
            self.assertTrue(json.loads(verdict_path.read_text(encoding="utf-8"))["green"])

    def test_first_regressed_ledger_handles_corrupt_file_errored_suite_and_same_sha_retry(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / MOD.FIRST_REGRESSED_FILE
            p.write_text("{not-json", encoding="utf-8")
            self.assertEqual(MOD.load_first_regressed(td), {})

            # Existing entry for reference must NOT be pruned if reference suite errored (no summary),
            # while a deleted case in a completed behavior suite IS pruned.
            initial = {
                "clif-jit:reference/a.fab": {"issue": 100, "sha": "aaaaaaaaaa", "kind": "regressed", "recorded_at": "t0"},
                "clif-jit:behavior/deleted": {"issue": 101, "sha": "aaaaaaaaaa", "kind": "regressed", "recorded_at": "t0"},
                "clif-jit:behavior/retry": {"issue": 102, "sha": "bbbbbbbbbb", "kind": "regressed", "recorded_at": "t0"},
            }
            suite_results = [
                {"target": "clif-jit", "suite": "reference", "has_summary": False, "delta": MOD._empty_delta()},
                {
                    "target": "clif-jit",
                    "suite": "behavior",
                    "has_summary": True,
                    "delta": {
                        **MOD._empty_delta(),
                        "regressed": [{"case": "behavior/retry/main.fab", "canonical": "behavior/retry", "status": "fail"}],
                    },
                },
            ]
            observed = {"clif-jit": {"behavior/retry": {"canonical": "behavior/retry", "status": "fail"}}}
            updated = MOD.update_first_regressed(initial, suite_results, observed, "bbbbbbbbbb", issue_num=999)
            self.assertIn("clif-jit:reference/a.fab", updated)
            self.assertNotIn("clif-jit:behavior/deleted", updated)
            # Same-SHA retry on prior work preserves original prior work.
            self.assertEqual(updated["clif-jit:behavior/retry"]["issue"], 102)

    def test_lean_workflow_preserves_first_regressed_ledger_and_drops_llm_step(self):
        text = (WORKFLOW_DIR / "needs-corpus-lean.yml").read_text(encoding="utf-8")
        self.assertIn("first-regressed.json", text)
        self.assertNotIn("pi-json", text)
        self.assertNotIn("LLM_MAX_SECONDS", text)
        # Handoff save must stay gated on completed *.jsonl so failed/skipped runs never overwrite prior baselines.
        self.assertNotIn('corpus-handoff/first-regressed.json" ] || has=1', text)
        # Must extract run-needs-corpus from the prepared $repo after an authenticated GitHub main fetch.
        self.assertIn('git -C "$repo" show "origin/main:.github/corpus/run-needs-corpus"', text)
        self.assertNotIn('git -C "$LANE_REPO" show "origin/main:.github/corpus/run-needs-corpus"', text)

    def test_suite_error_keeps_issue_open_without_regression_cases_marker(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            verdict_path = root / "verdict.json"
            handoff.mkdir()
            sr = {
                "target": "clif-jit",
                "suite": "reference",
                "elapsed_s": 1.0,
                "rc": 78,
                "has_summary": False,
                "summary": {},
                "cases": {},
                "suite_error": {
                    "target": "clif-jit",
                    "suite": "reference",
                    "rc": 78,
                    "message": "concept/bad.fab: missing `category`\nline2",
                    "sig": "file:concept/bad.fab",
                    "stderr_tail": "",
                },
                "delta": MOD._empty_delta(),
                "jsonl_name": "",
            }
            rc, writes, gh_calls = self._run_lean_main(
                issue_num=12970,
                sha="5555555555dddddddddddddddddddddddddddddd",
                suite_results=[sr],
                handoff_dir=str(handoff),
                verdict_path=str(verdict_path),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                [(m, p) for m, p, _ in writes],
                [
                    ("POST", f"repos/{MOD.REPO}/issues/12970/comments"),
                    ("POST", f"repos/{MOD.REPO}/issues/12970/labels"),
                ],
            )
            comment = writes[0][2]["body"]
            self.assertIn("### Suite Errors", comment)
            self.assertIn("concept/bad.fab: missing 'category' line2", comment)
            self.assertNotIn("<!-- regression-cases ", comment)
            self.assertEqual(writes[1][2], {"labels": ["faber", "regression", "priority:p1", "status:triage"]})
            self.assertEqual(
                gh_calls,
                [
                    ("api", "-X", "DELETE", f"repos/{MOD.REPO}/issues/12970/labels/corpus-report"),
                    ("api", "-X", "DELETE", f"repos/{MOD.REPO}/issues/12970/labels/needs%3Acorpus-lean"),
                ],
            )
            self.assertFalse(json.loads(verdict_path.read_text(encoding="utf-8"))["green"])

    def test_new_failing_keeps_issue_open_while_verdict_stays_green(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            verdict_path = root / "verdict.json"
            handoff.mkdir()
            sr = {
                "target": "clif-jit",
                "suite": "behavior",
                "elapsed_s": 5.0,
                "rc": 1,
                "has_summary": True,
                "summary": {"cases": 1, "passed": 0, "failed": 1, "refused": 0},
                "cases": {"added/main.fab": {"canonical": "behavior/added", "status": "fail", "reason": "E1001", "fingerprint": "fp-new"}},
                "suite_error": None,
                "delta": {
                    **MOD._empty_delta(),
                    "vs_sha": "1111111111",
                    "new_failing": [{"case": "behavior/added/main.fab", "canonical": "behavior/added", "status": "fail", "reason": "E1001"}],
                },
                "jsonl_name": "edge-clif-jit-6666666666-behavior.jsonl",
            }
            rc, writes, _ = self._run_lean_main(
                issue_num=12971,
                sha="6666666666eeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
                suite_results=[sr],
                handoff_dir=str(handoff),
                verdict_path=str(verdict_path),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(writes[-1], ("POST", f"repos/{MOD.REPO}/issues/12971/labels", {"labels": ["faber", "corpus-failure", "priority:p2", "status:triage"]}))
            self.assertIn("### New Failing Cases (1)", writes[0][2]["body"])
            self.assertTrue(json.loads(verdict_path.read_text(encoding="utf-8"))["green"])
            self.assertEqual(MOD.load_first_regressed(str(handoff))["clif-jit:behavior/added"]["issue"], 12971)

    def test_multi_subsystem_lean_failures_fan_out_and_close_rollup(self):
        import os

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            verdict_path = root / "verdict.json"
            handoff.mkdir()
            sr = {
                "target": "clif-jit",
                "suite": "behavior",
                "elapsed_s": 5.0,
                "rc": 1,
                "has_summary": True,
                "summary": {"cases": 3, "passed": 0, "failed": 3, "refused": 0},
                "cases": {
                    "ad-activation/air-sigmoid/main.fab": {"canonical": "behavior/ad-activation/air-sigmoid", "status": "fail", "reason": "wrong stdout", "fingerprint": "fp-1"},
                    "device-programs/matmul/main.fab": {"canonical": "behavior/device-programs/matmul", "status": "fail", "reason": "E0877", "fingerprint": "fp-2"},
                    "glyph-binary/extrema/main.fab": {"canonical": "behavior/glyph-binary/extrema", "status": "fail", "reason": "E0288", "fingerprint": "fp-3"},
                },
                "suite_error": None,
                "delta": {
                    **MOD._empty_delta(),
                    "vs_sha": "1111111111",
                    "regressed": [{"case": "behavior/ad-activation/air-sigmoid/main.fab", "canonical": "behavior/ad-activation/air-sigmoid", "status": "fail", "reason": "wrong stdout"}],
                    "new_failing": [
                        {"case": "behavior/device-programs/matmul/main.fab", "canonical": "behavior/device-programs/matmul", "status": "fail", "reason": "E0877"},
                        {"case": "behavior/glyph-binary/extrema/main.fab", "canonical": "behavior/glyph-binary/extrema", "status": "fail", "reason": "E0288"},
                    ],
                },
                "jsonl_name": "edge-clif-jit-8888888888-behavior.jsonl",
            }
            writes: list[tuple[str, str, dict | None]] = []
            created_num = [15000]

            def fake_write(method, path, payload=None):
                writes.append((method, path, payload))
                if method == "POST" and path == f"repos/{MOD.REPO}/issues":
                    created_num[0] += 1
                    return {"number": created_num[0]}
                return {}

            tracking_issue = {
                "number": 14824,
                "state": "open",
                "labels": [{"name": "corpus-report"}, {"name": "needs:corpus-lean"}],
                "body": "",
                "user": {"login": "faber-romanus-agents[bot]"},
            }
            with (
                mock.patch.object(MOD, "KIND", "lean"),
                mock.patch.object(MOD, "ISSUE", 14824),
                mock.patch.object(MOD, "CADENCE_MODE", False),
                mock.patch.object(MOD, "COMMIT", "8888888888" + "a" * 30),
                mock.patch.object(MOD, "HANDOFF_DIR", str(handoff)),
                mock.patch.object(MOD, "EVENT_NAME", "issues"),
                mock.patch.object(MOD, "RUN_URL", "https://example.invalid/runs/9"),
                mock.patch.object(MOD, "gh_json", return_value=tracking_issue),
                mock.patch.object(MOD, "is_trusted_author", return_value=True),
                mock.patch.object(MOD, "load_flow_enabled", return_value=True),
                mock.patch.object(MOD, "resolve_targets_and_suites", return_value=(["clif-jit"], ["behavior"])),
                mock.patch.object(MOD, "run_corpus_suite", return_value=sr),
                mock.patch.object(MOD, "gh_api_write", side_effect=fake_write),
                mock.patch.object(MOD, "_existing_lean_fanout_children", return_value={}),
                mock.patch.object(MOD, "gh", return_value=""),
                mock.patch.dict(os.environ, {"EDGE_GREEN_BASELINE_DIR": "", "VERDICT_PATH": str(verdict_path)}),
            ):
                rc = MOD.main()
            self.assertEqual(rc, 0)
            created = [payload for m, p, payload in writes if m == "POST" and p == f"repos/{MOD.REPO}/issues"]
            self.assertEqual(len(created), 3)
            # Regressed subsystem gets regression+p1; new_failing subsystems get corpus-failure+p2.
            self.assertEqual(created[0]["labels"], ["faber", "regression", "priority:p1", "status:triage"])
            self.assertEqual(created[1]["labels"], ["faber", "corpus-failure", "priority:p2", "status:triage"])
            self.assertEqual(created[2]["labels"], ["faber", "corpus-failure", "priority:p2", "status:triage"])
            # Rollup closes cleanly and links all 3 child issues; ledger records child origins.
            self.assertEqual(writes[-1], ("PATCH", f"repos/{MOD.REPO}/issues/14824", {"state": "closed", "state_reason": "completed"}))
            rollup_comment = next(pl["body"] for m, p, pl in writes if p == f"repos/{MOD.REPO}/issues/14824/comments")
            self.assertIn("### Split into Subsystem Issues", rollup_comment)
            self.assertIn("#15001", rollup_comment)
            self.assertIn("#15002", rollup_comment)
            self.assertIn("#15003", rollup_comment)
            ledger = MOD.load_first_regressed(str(handoff))
            self.assertEqual(ledger["clif-jit:behavior/ad-activation/air-sigmoid"]["issue"], 15001)
            self.assertEqual(ledger["clif-jit:behavior/device-programs/matmul"]["issue"], 15002)
            self.assertEqual(ledger["clif-jit:behavior/glyph-binary/extrema"]["issue"], 15003)

    def test_strip_checkout_paths_and_full_corpus_failure_label_and_roster_scope(self):
        raw = "/Volumes/Example/cache/trees/faber-corpus-02/repos/faberlang/faber/corpus/behavior/glyph-binary/extrema-mixed-literals/main.fab:12:5: E0288 mixed literal"
        cleaned = MOD._sanitize_inline_code(raw, limit=160)
        self.assertNotIn("/Volumes/Example", cleaned)
        self.assertIn("E0288 mixed literal", cleaned)

        # Full adjudication labels observed_untracked as corpus-failure (not regression) and adds exact-roster scope note
        observed = {
            "c": {
                "reference/a.fab": {"canonical": "reference/a.fab", "status": "refused", "refusal": "not-yet", "reason": "E1765"},
                "reference/b.fab": {"canonical": "reference/b.fab", "status": "fail", "reason": "E0001"},
            }
        }
        llm_out = {
            "summary": "Observed C refusals.",
            "close_issues": [],
            "update_issues": [],
            "create_issues": [
                {"title": "C E1765 refusals", "body": "Observed.", "target": "c", "kind": "regression", "cases": ["reference/a.fab"]},
                {"title": "C real regression", "body": "Regressed.", "target": "c", "kind": "regression", "cases": ["reference/b.fab"]},
            ],
        }
        plan, _ = MOD.validate_and_plan_actions(
            llm_out, "full", ["c"], observed, [], set(), [], set(), [], "deadbeef01", 0,
            untracked_kinds={("c", "reference/a.fab"): "observed_untracked", ("c", "reference/b.fab"): "regressed"},
            untracked_totals_by_target={"c": 1938},
        )
        self.assertEqual(plan["create_issues"][0]["labels"], ["faber", "corpus-failure", "priority:p3", "status:triage"])
        self.assertIn("do not grep-approximate additional files", plan["create_issues"][0]["body"])
        self.assertIn("untracked-roster.json", plan["create_issues"][0]["body"])
        self.assertEqual(plan["create_issues"][1]["labels"], ["faber", "regression", "priority:p3", "status:triage"])

        # Safety inventory loads and deduplicates both regression and corpus-failure open issues
        def fake_paginated(path, **kw):
            if "labels=regression" in path:
                return [{"number": 1, "title": "R"}, {"number": 2, "title": "Both"}]
            if "labels=corpus-failure" in path:
                return [{"number": 2, "title": "Both"}, {"number": 3, "title": "CF"}]
            return []
        with mock.patch.object(MOD, "gh_api_paginated", side_effect=fake_paginated):
            issues, _ = MOD.load_safety_inventories()
        self.assertEqual([i["number"] for i in issues], [1, 2, 3])

        # Roster artifact is written to EVIDENCE_DIR
        with tempfile.TemporaryDirectory() as td:
            roster_path = MOD.write_untracked_roster(td, "deadbeef01", [
                {"target": "c", "kind": "observed_untracked", "canonical": "reference/a.fab", "status": "refused", "reason": raw},
            ])
            data = json.loads(roster_path.read_text(encoding="utf-8"))
            self.assertEqual(data["total"], 1)
            self.assertNotIn("/Volumes/Example", data["by_target"]["c"][0]["reason"])

    def test_lean_fanout_edge_cases_flat_grouping_priority_overflow_body_cap_and_dedup(self):
        # 2-component flat product/* cases group together instead of 1 issue per case
        self.assertEqual(MOD.lean_subsystem_key("clif-jit", "product/case-a"), "clif-jit:product")
        self.assertEqual(MOD.lean_subsystem_key("clif-jit", "product/case-b"), "clif-jit:product")
        self.assertEqual(MOD.lean_subsystem_key("clif-jit", "behavior/ad/case-a"), "clif-jit:behavior/ad")

        # Symlinked /private/var/... paths strip cleanly without leaving /private
        with mock.patch("os.getcwd", return_value="/var/folders/x/work"), mock.patch.object(
            Path, "resolve", return_value=Path("/private/var/folders/x/work")
        ):
            self.assertEqual(
                MOD.strip_checkout_paths("/private/var/folders/x/work/corpus/a.fab:1: E01"),
                "corpus/a.fab:1: E01",
            )
        # Legacy single-repo lane path strips cleanly
        self.assertEqual(
            MOD.strip_checkout_paths("/Volumes/Example/cache/trees/faber-corpus-01/repo/corpus/a.fab:1: E02"),
            "corpus/a.fab:1: E02",
        )

        # P1 regressions sort ahead of alphabetically earlier P2 new_failing when > MAX_LEAN_FANOUT
        new_nf = [
            ("clif-jit", {"canonical": f"behavior/aa-{i}/c", "status": "fail", "reason": "E1"})
            for i in range(6)
        ]
        new_reg = [("clif-jit", {"canonical": "behavior/zz-reg/c", "status": "fail", "reason": "E2"})]
        groups = MOD.group_lean_new_cases(new_reg, new_nf)
        self.assertEqual(groups[0]["subsystem"], "behavior/zz-reg")

        # Partial fanout + overflow: kept-open rollup only reports unfiled remainder, keeps regression-cases marker,
        # and uses remaining priority (priority:p2 since the P1 group was split out)
        sr = {
            "target": "clif-jit",
            "suite": "behavior",
            "has_summary": True,
            "delta": {
                **MOD._empty_delta(),
                "regressed": [new_reg[0][1]],
                "new_failing": [it for _, it in new_nf],
            },
        }
        next_id = [16000]
        created_bodies: list[str] = []

        def fake_write(method, path, payload=None):
            if method == "POST" and path == f"repos/{MOD.REPO}/issues":
                next_id[0] += 1
                created_bodies.append(payload["body"])
                return {"number": next_id[0]}
            return {}

        def fake_existing_paginated(path, **kw):
            if "labels=corpus-failure" in path:
                return [{
                    "number": 15999,
                    "body": "Split from Corpus Lean rollup #14900 at `abcdef1234` (subsystem `behavior/aa-0`, target `clif-jit`, `--device cpu`).",
                }]
            return []

        with (
            mock.patch.object(MOD, "gh_api_write", side_effect=fake_write),
            mock.patch.object(MOD, "gh_api_paginated", side_effect=fake_existing_paginated),
        ):
            filed, overrides, unfiled = MOD.fanout_lean_subsystem_issues(
                groups, sha10="abcdef1234", tracking_issue=14900, run_url="https://example.invalid/r/1"
            )
        # Existing child prior work was reused without duplicate POST; 4 more were filed up to MAX_LEAN_FANOUT=5; 2 overflowed
        self.assertEqual(len(filed), 5)
        self.assertEqual(len(created_bodies), 4)
        self.assertEqual(overrides["clif-jit:behavior/aa-0/c"], 15999)
        self.assertEqual(len(unfiled), 2)

        keep_open, comment = MOD.build_lean_report(
            full_sha="a" * 40,
            sha10="abcdef1234",
            md_table="| t |",
            suite_results=[sr],
            suite_errors=[],
            is_green=False,
            regressed_count=1,
            still_regressed_count=0,
            vs_green_cases=[],
            first_regressed={},
            run_url="https://example.invalid/r/1",
            issue_num=14900,
            filed_children=filed,
            unfiled_keys={g["key"] for g in unfiled},
        )
        self.assertTrue(keep_open)
        self.assertIn("`priority:p2`", comment)
        self.assertIn("<!-- regression-cases ", comment)
        self.assertNotIn("behavior/zz-reg/c", comment)
        self.assertIn("### New Failing Cases (2)", comment)
        self.assertIn("behavior/aa-4/c", comment)
        self.assertIn("behavior/aa-5/c", comment)

        # update_first_regressed lets origin_overrides supersede a previously seeded rollup origin
        updated = MOD.update_first_regressed(
            {"clif-jit:behavior/zz-reg/c": {"issue": 14900, "sha": "abcdef1234", "kind": "regressed"}},
            [sr],
            {"clif-jit": {"behavior/zz-reg/c": {"status": "fail"}}},
            "abcdef1234",
            14900,
            origin_overrides={"clif-jit:behavior/zz-reg/c": 16001},
        )
        self.assertEqual(updated["clif-jit:behavior/zz-reg/c"]["issue"], 16001)

        # External-emitter-only RED gate avoids misleading "(0 older regression(s) still open)"
        keep_open_ext, comment_ext = MOD.build_lean_report(
            full_sha="a" * 40,
            sha10="abcdef1234",
            md_table="| t |",
            suite_results=[],
            suite_errors=[],
            is_green=False,
            regressed_count=0,
            still_regressed_count=0,
            vs_green_cases=[],
            first_regressed={},
            run_url="",
            issue_num=14901,
        )
        self.assertFalse(keep_open_ext)
        self.assertIn("external emitter compatibility", comment_ext)
        self.assertNotIn("0 older regression(s)", comment_ext)

    def test_same_sha_retry_on_new_issue_links_origin_and_closes_without_duplicate_triage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            handoff.mkdir()
            MOD.save_first_regressed(
                str(handoff),
                {"clif-jit:behavior/broken": {"issue": 12954, "sha": "2222222222", "kind": "regressed", "recorded_at": "2026-12-10T11:00:00Z"}},
            )
            sr = {
                "target": "clif-jit",
                "suite": "behavior",
                "elapsed_s": 5.0,
                "rc": 1,
                "has_summary": True,
                "summary": {"cases": 1, "passed": 0, "failed": 1, "refused": 0},
                "cases": {"broken/main.fab": {"canonical": "behavior/broken", "status": "fail", "reason": "E1273", "fingerprint": "fp-b"}},
                "suite_error": None,
                "delta": {
                    **MOD._empty_delta(),
                    "vs_sha": "1111111111",
                    "regressed": [{"case": "behavior/broken/main.fab", "canonical": "behavior/broken", "status": "fail", "reason": "E1273"}],
                },
                "jsonl_name": "edge-clif-jit-2222222222-behavior.jsonl",
            }
            rc, writes, _ = self._run_lean_main(
                issue_num=12972,
                sha="2222222222aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                suite_results=[sr],
                handoff_dir=str(handoff),
            )
            self.assertEqual(rc, 0)
            # Must close prior work and link to prior work rather than opening a duplicate triage issue.
            self.assertEqual(writes[-1], ("PATCH", f"repos/{MOD.REPO}/issues/12972", {"state": "closed", "state_reason": "completed"}))
            comment = writes[0][2]["body"]
            self.assertIn("Tracked by: #12954", comment)
            self.assertIn("first regressed in #12954 at `2222222222`", comment)
            self.assertEqual(MOD.load_first_regressed(str(handoff))["clif-jit:behavior/broken"]["issue"], 12954)

    def test_delete_label_ignores_404_and_aborts_promotion_on_non_404(self):
        writes: list[tuple[str, str, dict | None]] = []
        with mock.patch.object(MOD, "gh", side_effect=RuntimeError("gh api failed (rc=1): HTTP 404: Label does not exist")):
            MOD.delete_label(10, "corpus-report")

        def fail_on_corpus_report(*args, **kwargs):
            if "corpus-report" in args[3]:
                raise RuntimeError("gh api failed (rc=1): HTTP 502 Bad Gateway")
            return ""

        with (
            mock.patch.object(MOD, "gh_api_write", side_effect=lambda m, p, d=None: writes.append((m, p, d))),
            mock.patch.object(MOD, "gh", side_effect=fail_on_corpus_report),
        ):
            with self.assertRaises(RuntimeError):
                MOD.promote_tracking_issue_to_triage(10, ["needs:corpus-lean", "corpus-report"], MOD.LEAN_TRIAGE_LABELS, "body")
        # Must NOT have posted status:triage labels after corpus-report DELETE failed.
        self.assertEqual([(m, p) for m, p, _ in writes], [("POST", f"repos/{MOD.REPO}/issues/10/comments")])

    def test_lean_main_persists_ledger_and_verdict_before_label_delete_failure(self):
        import os

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            verdict_path = root / "verdict.json"
            handoff.mkdir()
            writes: list[tuple[str, str, dict | None]] = []
            tracking_issue = {
                "number": 12975,
                "state": "open",
                "labels": [{"name": "corpus-report"}, {"name": "needs:corpus-lean"}],
                "body": "",
                "user": {"login": "faber-romanus-agents[bot]"},
            }
            sr = {
                "target": "clif-jit",
                "suite": "behavior",
                "elapsed_s": 5.0,
                "rc": 1,
                "has_summary": True,
                "summary": {"cases": 1, "passed": 0, "failed": 1, "refused": 0},
                "cases": {"broken/main.fab": {"canonical": "behavior/broken", "status": "fail", "reason": "E1273", "fingerprint": "fp-b"}},
                "suite_error": None,
                "delta": {
                    **MOD._empty_delta(),
                    "vs_sha": "1111111111",
                    "regressed": [{"case": "behavior/broken/main.fab", "canonical": "behavior/broken", "status": "fail", "reason": "E1273"}],
                },
                "jsonl_name": "edge-clif-jit-7777777777-behavior.jsonl",
            }

            def fail_on_corpus_report(*args, **kwargs):
                if "corpus-report" in args[3]:
                    raise RuntimeError("gh api failed (rc=1): HTTP 502 Bad Gateway")
                return ""

            with (
                mock.patch.object(MOD, "KIND", "lean"),
                mock.patch.object(MOD, "ISSUE", 12975),
                mock.patch.object(MOD, "CADENCE_MODE", False),
                mock.patch.object(MOD, "COMMIT", "7777777777ffffffffffffffffffffffffffffff"),
                mock.patch.object(MOD, "HANDOFF_DIR", str(handoff)),
                mock.patch.object(MOD, "EVENT_NAME", "issues"),
                mock.patch.object(MOD, "RUN_URL", "https://example.invalid/runs/1"),
                mock.patch.object(MOD, "gh_json", return_value=tracking_issue),
                mock.patch.object(MOD, "is_trusted_author", return_value=True),
                mock.patch.object(MOD, "load_flow_enabled", return_value=True),
                mock.patch.object(MOD, "resolve_targets_and_suites", return_value=(["clif-jit"], ["behavior"])),
                mock.patch.object(MOD, "run_corpus_suite", return_value=sr),
                mock.patch.object(MOD, "gh_api_write", side_effect=lambda m, p, d=None: writes.append((m, p, d))),
                mock.patch.object(MOD, "gh", side_effect=fail_on_corpus_report),
                mock.patch.dict(os.environ, {"EDGE_GREEN_BASELINE_DIR": "", "VERDICT_PATH": str(verdict_path)}),
            ):
                with self.assertRaises(RuntimeError):
                    MOD.main()

            # Ledger and verdict were persisted before GitHub label mutation aborted.
            ledger = MOD.load_first_regressed(str(handoff))
            self.assertEqual(ledger["clif-jit:behavior/broken"]["issue"], 12975)
            self.assertEqual(ledger["clif-jit:behavior/broken"]["sha"], "7777777777")
            self.assertFalse(json.loads(verdict_path.read_text(encoding="utf-8"))["green"])
            # Triage labels were NOT added when corpus-report deletion failed.
            self.assertEqual([(m, p) for m, p, _ in writes], [("POST", f"repos/{MOD.REPO}/issues/12975/comments")])

    def test_large_lean_report_stays_under_github_comment_limit_and_load_rejects_bad_keys(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / MOD.FIRST_REGRESSED_FILE
            p.write_text(
                json.dumps({
                    "badkey": {"issue": 1, "sha": "aaa"},
                    "clif-jit:noslash": {"issue": 2, "sha": "aaa"},
                    "clif-jit:behavior/good": {"issue": 3, "sha": "aaa"},
                }),
                encoding="utf-8",
            )
            self.assertEqual(list(MOD.load_first_regressed(td)), ["clif-jit:behavior/good"])

        big_reason = "E9999 " + ("x" * 180)
        make_items = lambda prefix: [
            {"case": f"behavior/{prefix}/{i:03}/main.fab", "canonical": f"behavior/{prefix}/{i:03}", "status": "fail", "reason": big_reason}
            for i in range(120)
        ]
        sr = {
            "target": "clif-jit",
            "suite": "behavior",
            "has_summary": True,
            "delta": {
                "vs_sha": "1111111111",
                "regressed": make_items("reg"),
                "new_failing": make_items("new"),
                "still_regressed": make_items("old"),
                "fixed": [],
                "observed_untracked": [],
            },
        }
        keep_open, comment = MOD.build_lean_report(
            full_sha="a" * 40,
            sha10="aaaaaaaaaa",
            md_table="| table |",
            suite_results=[sr],
            suite_errors=[],
            is_green=False,
            regressed_count=120,
            still_regressed_count=120,
            vs_green_cases=[],
            first_regressed={},
            run_url="https://example.invalid/runs/1",
            issue_num=500,
        )
        self.assertTrue(keep_open)
        self.assertLessEqual(len(comment), 65536)
        self.assertLessEqual(len(comment), MOD.MAX_COMMENT_CHARS)

    def test_is_trusted_author_accepts_faber_agents_bot(self):
        for login in ("faber-agents[bot]", "faber-romanus-agents[bot]", "shipyard-agents[bot]", "github-actions[bot]"):
            with self.subTest(login=login):
                self.assertTrue(
                    MOD.is_trusted_author({"author_association": "NONE", "user": {"login": login}}),
                )
        with mock.patch.object(MOD, "gh_json", return_value=None):
            self.assertFalse(
                MOD.is_trusted_author({"author_association": "NONE", "user": {"login": "untrusted-stranger[bot]"}}),
            )

    def test_workflows_dispatch_lean_and_use_workspace_relative_cache_paths(self):
        producer = (WORKFLOW_DIR / "build-faber.yml").read_text(encoding="utf-8")
        self.assertIn("permission-actions: write", producer)
        self.assertIn("actions/workflows/needs-corpus-lean.yml/dispatches", producer)
        self.assertIn('-f "inputs[issue]=${existing}"', producer)
        self.assertIn('-f "inputs[issue]=${num}"', producer)
        self.assertNotIn("labels[]=needs:corpus-lean", producer)

        lean = (WORKFLOW_DIR / "needs-corpus-lean.yml").read_text(encoding="utf-8")
        self.assertIn("path: .corpus-handoff", lean)
        self.assertIn("path: .edge-green-baseline", lean)
        self.assertIn("github.event_name != 'issues'", lean)
        for name in (
            "needs-corpus-lean.yml",
            "needs-corpus-full.yml",
            "corpus.yml",
            "corpus-target.yml",
            *(p.name for p in WORKFLOW_DIR.glob("*.y*ml")),
        ):
            text = (WORKFLOW_DIR / name).read_text(encoding="utf-8")
            self.assertNotRegex(
                text,
                r"uses:\s*actions/cache/(?:restore|save)@v4\n\s+with:\n\s+path:\s*\$\{\{\s*runner\.temp\s*\}\}",
                f"{name} must not pass runner-specific runner.temp path to actions/cache",
            )

    def test_load_latest_first_regressed_prefers_newer_and_falls_back(self):
        import os

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            results = root / "results"
            handoff.mkdir()
            results.mkdir()

            MOD.save_first_regressed(str(handoff), {"clif-jit:behavior/old": {"issue": 100, "sha": "1111111111", "kind": "regressed", "recorded_at": "2026-12-10T00:00:00Z"}})
            MOD.save_first_regressed(str(results), {"clif-jit:behavior/new": {"issue": 200, "sha": "2222222222", "kind": "new_failing", "recorded_at": "2026-12-13T00:00:00Z"}})
            os.utime(handoff / MOD.FIRST_REGRESSED_FILE, (1_700_000_000, 1_700_000_000))
            os.utime(results / MOD.FIRST_REGRESSED_FILE, (1_700_000_500, 1_700_000_500))

            loaded = MOD.load_latest_first_regressed(str(handoff), str(results))
            self.assertEqual(list(loaded), ["clif-jit:behavior/new"])

            # Newer handoff wins (including an empty {} ledger after a green run).
            MOD.save_first_regressed(str(handoff), {})
            os.utime(handoff / MOD.FIRST_REGRESSED_FILE, (1_700_001_000, 1_700_001_000))
            self.assertEqual(MOD.load_latest_first_regressed(str(handoff), str(results)), {})

            # Corrupt newer file falls back to valid older file.
            (handoff / MOD.FIRST_REGRESSED_FILE).write_text("{broken", encoding="utf-8")
            os.utime(handoff / MOD.FIRST_REGRESSED_FILE, (1_700_002_000, 1_700_002_000))
            self.assertEqual(list(MOD.load_latest_first_regressed(str(handoff), str(results))), ["clif-jit:behavior/new"])

    def test_lean_open_issue_dedupe_suppresses_duplicates_when_ledger_cold(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            handoff = root / "handoff"
            results = root / "results"
            handoff.mkdir()
            results.mkdir()

            open_issues = [
                {
                    "number": 14991,
                    "title": "Corpus Lean (behavior/policy-float): 1 new failing case(s) at bce102c2a2",
                    "labels": [{"name": "corpus-failure"}, {"name": "faber"}],
                    "body": '<!-- regression-cases {"target":"clif-jit","device":"cpu","cases":["behavior/policy-float/comptime-saturating-clamps"]} -->\n',
                },
                {
                    "number": 15000,
                    "title": "Duplicate newer open issue",
                    "labels": [{"name": "corpus-failure"}],
                    "body": '<!-- regression-cases {"target":"clif-jit","device":"cpu","cases":["behavior/policy-float/comptime-saturating-clamps"]} -->\n',
                },
                {
                    "number": 15010,
                    "title": "Unrelated passing open issue",
                    "labels": [{"name": "regression"}],
                    "body": '<!-- regression-cases {"target":"clif-jit","device":"cpu","cases":["behavior/unrelated/passes"]} -->\n',
                },
                {
                    "number": 15174,
                    "title": "Corpus Lean (compat/go): 2 new failing case(s) at b890239e2e",
                    "labels": [{"name": "regression"}],
                    "body": "Split from Corpus Lean rollup #15172 (subsystem `compat/go`, target `emitters`).\n- `compat/go/aarch64-apple-darwin` (`fail`)\n",
                },
                {
                    "number": 15172,
                    "title": "Corpus Lean @ b890239e2e",
                    "labels": [{"name": "corpus-report"}],
                    "body": "Rollup mentioning `compat/go/x86_64-unknown-linux-gnu`",
                },
            ]
            origins = MOD.extract_open_lean_origins(open_issues, ["clif-jit"], exclude_issue=15200)
            self.assertEqual(origins["clif-jit:behavior/policy-float/comptime-saturating-clamps"]["issue"], 14991)
            self.assertEqual(origins["emitters:compat/go/aarch64-apple-darwin"]["issue"], 15174)
            self.assertNotIn("emitters:compat/go/x86_64-unknown-linux-gnu", origins)

            sr = {
                "target": "clif-jit",
                "suite": "behavior",
                "elapsed_s": 5.0,
                "rc": 1,
                "has_summary": True,
                "summary": {"cases": 2, "passed": 1, "failed": 1, "refused": 0},
                "cases": {
                    "policy-float/comptime-saturating-clamps/main.fab": {
                        "canonical": "behavior/policy-float/comptime-saturating-clamps",
                        "status": "fail",
                        "reason": "E1069",
                        "fingerprint": "fp-edited",
                    },
                    "unrelated/passes/main.fab": {
                        "canonical": "behavior/unrelated/passes",
                        "status": "pass",
                        "reason": "",
                        "fingerprint": "fp-pass",
                    },
                },
                "suite_error": None,
                "delta": {
                    **MOD._empty_delta(),
                    "vs_sha": "1111111111",
                    "new_failing": [{
                        "case": "behavior/policy-float/comptime-saturating-clamps/main.fab",
                        "canonical": "behavior/policy-float/comptime-saturating-clamps",
                        "status": "fail",
                        "reason": "E1069",
                    }],
                },
                "jsonl_name": "edge-clif-jit-68fd2dc0b8-behavior.jsonl",
            }
            with (
                mock.patch.object(MOD, "RESULTS", str(results)),
                mock.patch.object(MOD, "_load_open_lean_issues", return_value=open_issues),
            ):
                rc, writes, _ = self._run_lean_main(
                    issue_num=15200,
                    sha="68fd2dc0b8" + "0" * 30,
                    suite_results=[sr],
                    handoff_dir=str(handoff),
                )
            self.assertEqual(rc, 0)
            # Closed without opening a duplicate triage issue, linked to prior work.
            self.assertEqual(writes[-1], ("PATCH", f"repos/{MOD.REPO}/issues/15200", {"state": "closed", "state_reason": "completed"}))
            self.assertFalse(any(m == "POST" and p == f"repos/{MOD.REPO}/issues" for m, p, _ in writes))
            comment = writes[0][2]["body"]
            self.assertIn("Tracked by: #14991", comment)
            self.assertIn("first regressed in #14991", comment)
            # Seeded prior work into both handoff and local RESULTS mirror, without polluting passing open issues.
            handoff_ledger = MOD.load_first_regressed(str(handoff))
            results_ledger = MOD.load_first_regressed(str(results))
            self.assertEqual(handoff_ledger, results_ledger)
            self.assertEqual(handoff_ledger["clif-jit:behavior/policy-float/comptime-saturating-clamps"]["issue"], 14991)
            self.assertNotIn("clif-jit:behavior/unrelated/passes", handoff_ledger)


if __name__ == "__main__":
    unittest.main()
