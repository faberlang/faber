#!/usr/bin/env python3
"""Unit tests for scripta/test-emission-parity.py (zero external compilers needed)."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPTA = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTA.parent
HARNESS_PATH = SCRIPTA / "test-emission-parity.py"
MANIFEST_PATH = REPO_ROOT / "fixtures" / "test-emission" / "manifest.toml"


def _load_harness():
    spec = importlib.util.spec_from_file_location("test_emission_parity", HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["test_emission_parity"] = mod
    spec.loader.exec_module(mod)
    return mod


H = _load_harness()


def _make_oracle_case(
    unit: str,
    suite: str,
    name: str,
    verdict: str,
    *,
    reason: str | None = None,
    stdout_trace: tuple[str, ...] = (),
    classification: str | None = None,
):
    return H.CaseRecord(
        unit=unit,
        suite=suite,
        name=name,
        verdict=verdict,
        reason=reason,
        stdout_trace=stdout_trace,
        classification=classification,
    )


def _gates(findings) -> list[str]:
    return [f.gate for f in findings]


class ManifestAndOracleTest(unittest.TestCase):
    def test_manifest_loads_all_nine_wave1_packages(self) -> None:
        packages = H.load_manifest(MANIFEST_PATH)
        names = [p.name for p in packages]
        self.assertEqual(
            names,
            [
                "core-discovery",
                "binary-only",
                "hooks-trace",
                "isolation-repeat",
                "modifiers",
                "focus-only",
                "refusal-flaky",
                "refusal-bench",
                "intentional-failure",
            ],
        )

    def test_parse_faber_json_and_nocapture_attaches_traces(self) -> None:
        pkg_dir = Path("/tmp/fake/hooks-trace")
        json_out = json.dumps(
            {
                "success": False,
                "passed": 1,
                "failed": 1,
                "blocked": 0,
                "skipped": 0,
                "cases": [
                    {
                        "unit": f"{pkg_dir}/src/lifecycle.fab::test",
                        "suite": "outer",
                        "name": "passing outer case",
                        "path": f"{pkg_dir}/src/lifecycle.fab::test::outer/passing outer case",
                        "status": "passed",
                        "duration_ms": 4,
                        "reason": None,
                        "gap": None,
                    },
                    {
                        "unit": f"{pkg_dir}/src/lifecycle.fab::test",
                        "suite": "outer",
                        "name": "failing case skips teardown",
                        "path": f"{pkg_dir}/src/lifecycle.fab::test::outer/failing case skips teardown",
                        "status": "failed",
                        "duration_ms": 3,
                        "reason": "assertion failed",
                        "gap": None,
                    },
                ],
                "census": {"blocked": [], "gaps": []},
            }
        )
        nocapture_out = textwrap.dedent(
            f"""\
            ok   {pkg_dir}/src/lifecycle.fab::test::outer/passing outer case (4 ms)
            outer:setup_all
            outer:setup_each
            outer:case_pass
            outer:teardown_each
            outer:teardown_all
            FAIL {pkg_dir}/src/lifecycle.fab::test::outer/failing case skips teardown (3 ms)
            outer:setup_all
            outer:setup_each
            outer:case_fail_before
            test result: FAILED. 1 passed; 1 failed; 0 blocked; 0 skipped
            """
        )
        traces = H.parse_faber_nocapture(nocapture_out, pkg_dir)
        suite = H.parse_faber_json(
            json_out, 1, package="hooks-trace", package_dir=pkg_dir, traces=traces
        )
        self.assertEqual(suite.exit_code, 1)
        self.assertEqual(suite.discovered_count, 2)
        self.assertEqual(suite.cases[0].unit, "src/lifecycle.fab::test")
        self.assertEqual(
            suite.cases[0].stdout_trace,
            (
                "outer:setup_all",
                "outer:setup_each",
                "outer:case_pass",
                "outer:teardown_each",
                "outer:teardown_all",
            ),
        )
        self.assertEqual(
            suite.cases[1].stdout_trace,
            ("outer:setup_all", "outer:setup_each", "outer:case_fail_before"),
        )

    def test_modifiers_manifest_swaps_os_expectations(self) -> None:
        packages = {p.name: p for p in H.load_manifest(MANIFEST_PATH)}
        mod = packages["modifiers"]
        linux_oracle = H.make_suite(
            package="modifiers",
            source="oracle",
            exit_code=0,
            cases=(
                _make_oracle_case("src/modifiers.fab::test", "modifiers", "skipped with reason", "skipped", reason="faber: omitte - waiting on runtime capability"),
                _make_oracle_case("src/modifiers.fab::test", "modifiers", "todo with reason", "skipped", reason="faber: futurum - not implemented yet"),
                _make_oracle_case("src/modifiers.fab::test", "modifiers", "tagged smoke case", "passed"),
                _make_oracle_case("src/modifiers.fab::test", "modifiers", "only in ci alias", "skipped", reason="faber: solum_in - only in ci"),
                _make_oracle_case("src/modifiers.fab::test", "modifiers", "only in linux os", "passed"),
                _make_oracle_case("src/modifiers.fab::test", "modifiers", "only in macos os", "skipped", reason="faber: solum_in - only in macos"),
            ),
        )
        self.assertEqual(
            H.validate_oracle_against_manifest(linux_oracle, mod, host_os="linux"),
            [],
        )


class StrictVerdictNormalizationTest(unittest.TestCase):
    def test_erratur_normalization_rules(self) -> None:
        # Expected failure failing as expected -> passed.
        self.assertEqual(H.normalize_verdict("failed", expected_failure=True), "passed")
        # Unexpected pass on erratur -> failed.
        self.assertEqual(H.normalize_verdict("passed", expected_failure=True), "failed")
        # Skipped / blocked / refused never turn into passed under erratur.
        self.assertEqual(H.normalize_verdict("skipped", expected_failure=True), "skipped")
        self.assertEqual(H.normalize_verdict("blocked", expected_failure=True), "blocked")
        self.assertEqual(H.normalize_verdict("failed", expected_failure=True, refused=True), "refused")


class NativeRunnerParserPositiveTest(unittest.TestCase):
    def test_cargo_parser_and_parity(self) -> None:
        cargo_out = textwrap.dedent(
            """\
            running 4 tests
            test outer::passing_outer_case ... outer:setup_all
            outer:setup_each
            outer:case_pass
            outer:teardown_each
            outer:teardown_all
            ok
            test outer::failing_case_skips_teardown ... outer:setup_all
            outer:setup_each
            outer:case_fail_before
            FAILED
            test expected_failure::failing_as_expected_passes - should panic ... ok
            test modifiers::skipped_with_reason ... ignored, faber: omitte - waiting on runtime capability

            failures:

            ---- outer::failing_case_skips_teardown stdout ----
            thread 'outer::failing_case_skips_teardown' panicked at src/lib.rs:20:9:
            assertion failed
            note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace

            failures:
                outer::failing_case_skips_teardown

            test result: FAILED. 2 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.01s
            """
        )
        oracle = H.make_suite(
            package="cargo-pos",
            source="oracle",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "src/a.fab::test",
                    "outer",
                    "passing outer case",
                    "passed",
                    stdout_trace=(
                        "outer:setup_all",
                        "outer:setup_each",
                        "outer:case_pass",
                        "outer:teardown_each",
                        "outer:teardown_all",
                    ),
                ),
                _make_oracle_case(
                    "src/a.fab::test",
                    "outer",
                    "failing case skips teardown",
                    "failed",
                    reason="assertion failed",
                    stdout_trace=(
                        "outer:setup_all",
                        "outer:setup_each",
                        "outer:case_fail_before",
                    ),
                ),
                _make_oracle_case(
                    "src/a.fab::test",
                    "expected failure",
                    "failing as expected passes",
                    "passed",
                    classification="xfail",
                ),
                _make_oracle_case(
                    "src/a.fab::test",
                    "modifiers",
                    "skipped with reason",
                    "skipped",
                    reason="faber: omitte - waiting on runtime capability",
                ),
            ),
        )
        candidate = H.parse_cargo_output(cargo_out, "", 1, package="cargo-pos")
        self.assertEqual(candidate.discovered_count, 4)
        self.assertEqual(H.compare_suites(oracle, candidate), [])

    def test_cargo_counts_multiple_binaries(self) -> None:
        cargo_out = textwrap.dedent(
            """\
            running 1 test
            test alpha::one ... ok

            test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

            running 1 test
            test beta::two ... ok

            test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
            """
        )
        suite = H.parse_cargo_output(cargo_out, "", 0, package="multi")
        self.assertEqual(suite.discovered_count, 2)
        self.assertEqual(suite.counts["passed"], 2)

    def test_unittest_parser_and_parity(self) -> None:
        stdout = textwrap.dedent(
            """\
            FABER_CASE_BEGIN: test_lifecycle.OuterTests::test_passing
            outer:setup_all
            outer:case_pass
            outer:teardown_all
            FABER_CASE_END: test_lifecycle.OuterTests::test_passing
            """
        )
        stderr = textwrap.dedent(
            """\
            test_passing (test_lifecycle.OuterTests) ... ok
            test_xfail (test_lifecycle.OuterTests) ... expected failure
            test_xpass (test_lifecycle.OuterTests) ... unexpected success
            test_skip (test_lifecycle.OuterTests) ... skipped 'faber: omitte - waiting on runtime capability'
            test_fail (test_lifecycle.OuterTests) ... FAIL

            ======================================================================
            FAIL: test_fail (test_lifecycle.OuterTests)
            ----------------------------------------------------------------------
            Traceback (most recent call last):
              File "test_lifecycle.py", line 12, in test_fail
                self.assertEqual(1, 2)
            AssertionError: 1 != 2

            ----------------------------------------------------------------------
            Ran 5 tests in 0.002s

            FAILED (failures=1, skipped=1, expected failures=1, unexpected successes=1)
            """
        )
        oracle = H.make_suite(
            package="py-pos",
            source="oracle",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "test_lifecycle",
                    "OuterTests",
                    "test_passing",
                    "passed",
                    stdout_trace=("outer:setup_all", "outer:case_pass", "outer:teardown_all"),
                ),
                _make_oracle_case("test_lifecycle", "OuterTests", "test_xfail", "passed", classification="xfail"),
                _make_oracle_case("test_lifecycle", "OuterTests", "test_xpass", "failed", classification="xpass-fail"),
                _make_oracle_case(
                    "test_lifecycle",
                    "OuterTests",
                    "test_skip",
                    "skipped",
                    reason="faber: omitte - waiting on runtime capability",
                ),
                _make_oracle_case("test_lifecycle", "OuterTests", "test_fail", "failed", reason="assertion failed"),
            ),
        )
        candidate = H.parse_unittest_output(stdout, stderr, 1, package="py-pos")
        self.assertEqual(candidate.discovered_count, 5)
        self.assertEqual(H.compare_suites(oracle, candidate), [])

    def test_go_test_json_parser_and_parity(self) -> None:
        events = [
            {"Action": "run", "Package": "example/hooks", "Test": "TestOuter"},
            {"Action": "run", "Package": "example/hooks", "Test": "TestOuter/passing_outer_case"},
            {"Action": "output", "Package": "example/hooks", "Test": "TestOuter/passing_outer_case", "Output": "=== RUN   TestOuter/passing_outer_case\n"},
            {"Action": "output", "Package": "example/hooks", "Test": "TestOuter/passing_outer_case", "Output": "outer:setup_all\n"},
            {"Action": "output", "Package": "example/hooks", "Test": "TestOuter/passing_outer_case", "Output": "outer:case_pass\n"},
            {"Action": "output", "Package": "example/hooks", "Test": "TestOuter/passing_outer_case", "Output": "outer:teardown_all\n"},
            {"Action": "output", "Package": "example/hooks", "Test": "TestOuter/passing_outer_case", "Output": "--- PASS: TestOuter/passing_outer_case (0.00s)\n"},
            {"Action": "pass", "Package": "example/hooks", "Test": "TestOuter/passing_outer_case", "Elapsed": 0.001},
            {"Action": "run", "Package": "example/hooks", "Test": "TestOuter/failing_case_skips_teardown"},
            {"Action": "output", "Package": "example/hooks", "Test": "TestOuter/failing_case_skips_teardown", "Output": "outer:setup_all\n"},
            {"Action": "output", "Package": "example/hooks", "Test": "TestOuter/failing_case_skips_teardown", "Output": "outer:case_fail_before\n"},
            {"Action": "output", "Package": "example/hooks", "Test": "TestOuter/failing_case_skips_teardown", "Output": "    lifecycle_test.go:24: assertion failed\n"},
            {"Action": "fail", "Package": "example/hooks", "Test": "TestOuter/failing_case_skips_teardown", "Elapsed": 0.001},
            {"Action": "run", "Package": "example/hooks", "Test": "TestOuter/skipped_with_reason"},
            {"Action": "output", "Package": "example/hooks", "Test": "TestOuter/skipped_with_reason", "Output": "    lifecycle_test.go:30: faber: omitte - waiting on runtime capability\n"},
            {"Action": "skip", "Package": "example/hooks", "Test": "TestOuter/skipped_with_reason", "Elapsed": 0.0},
            {"Action": "fail", "Package": "example/hooks", "Test": "TestOuter", "Elapsed": 0.002},
            {"Action": "fail", "Package": "example/hooks", "Elapsed": 0.003},
        ]
        ndjson = "\n".join(json.dumps(e) for e in events)
        oracle = H.make_suite(
            package="go-pos",
            source="oracle",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "example/hooks",
                    "TestOuter",
                    "passing_outer_case",
                    "passed",
                    stdout_trace=("outer:setup_all", "outer:case_pass", "outer:teardown_all"),
                ),
                _make_oracle_case(
                    "example/hooks",
                    "TestOuter",
                    "failing_case_skips_teardown",
                    "failed",
                    reason="assertion failed",
                    stdout_trace=("outer:setup_all", "outer:case_fail_before"),
                ),
                _make_oracle_case(
                    "example/hooks",
                    "TestOuter",
                    "skipped_with_reason",
                    "skipped",
                    reason="faber: omitte - waiting on runtime capability",
                ),
            ),
        )
        candidate = H.parse_go_test_json(ndjson, "", 1, package="go-pos")
        # Parent container TestOuter must not be counted alongside its 3 leaves.
        self.assertEqual(candidate.discovered_count, 3)
        self.assertEqual(H.compare_suites(oracle, candidate), [])

    def test_node_tap_parser_and_parity(self) -> None:
        tap = textwrap.dedent(
            """\
            TAP version 13
            # Subtest: outer
                # Subtest: passing outer case
                # outer:setup_all
                # outer:case_pass
                # outer:teardown_all
                ok 1 - passing outer case
                  ---
                  duration_ms: 1.2
                  ...
                # Subtest: failing case
                not ok 2 - failing case
                  ---
                  duration_ms: 0.9
                  error: 'assertion failed'
                  ...
                # Subtest: skipped with reason
                ok 3 - skipped with reason # SKIP waiting on runtime capability
                  ---
                  duration_ms: 0.1
                  ...
                1..3
            not ok 1 - outer
              ---
              duration_ms: 2.5
              type: 'suite'
              ...
            1..1
            # tests 3
            # suites 1
            # pass 1
            # fail 1
            # skipped 1
            """
        )
        oracle = H.make_suite(
            package="node-pos",
            source="oracle",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "src/a.fab::test",
                    "outer",
                    "passing outer case",
                    "passed",
                    stdout_trace=("outer:setup_all", "outer:case_pass", "outer:teardown_all"),
                ),
                _make_oracle_case("src/a.fab::test", "outer", "failing case", "failed", reason="assertion failed"),
                _make_oracle_case(
                    "src/a.fab::test",
                    "outer",
                    "skipped with reason",
                    "skipped",
                    reason="faber: omitte - waiting on runtime capability",
                ),
            ),
        )
        candidate = H.parse_node_test_tap(tap, "", 1, package="node-pos")
        self.assertEqual(candidate.discovered_count, 3)
        self.assertEqual(H.compare_suites(oracle, candidate), [])

    def test_swift_testing_parser_and_parity(self) -> None:
        swift_out = textwrap.dedent(
            """\
            Building for debugging...
            Build complete! (0.2s)
            ◇ Suite "outer" started.
            ◇ Test "passing outer case" started.
            outer:setup_all
            outer:case_pass
            outer:teardown_all
            ✔ Test "passing outer case" passed after 0.001 seconds.
            ◇ Test "failing case" started.
            ✘ Test "failing case" recorded an issue at LifecycleTests.swift:12:5: Expectation failed
            ✘ Test "failing case" failed after 0.001 seconds with 1 issue.
            ➜ Test "skipped with reason" skipped: "waiting on runtime capability"
            ✔ Suite "outer" passed after 0.003 seconds.
            """
        )
        oracle = H.make_suite(
            package="swift-pos",
            source="oracle",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "src/a.fab::test",
                    "outer",
                    "passing outer case",
                    "passed",
                    stdout_trace=("outer:setup_all", "outer:case_pass", "outer:teardown_all"),
                ),
                _make_oracle_case("src/a.fab::test", "outer", "failing case", "failed", reason="assertion failed"),
                _make_oracle_case(
                    "src/a.fab::test",
                    "outer",
                    "skipped with reason",
                    "skipped",
                    reason="faber: omitte - waiting on runtime capability",
                ),
            ),
        )
        candidate = H.parse_swift_test_output(swift_out, "", 1, package="swift-pos")
        self.assertEqual(candidate.discovered_count, 3)
        self.assertEqual(H.compare_suites(oracle, candidate), [])

    def test_c_refusal_visible_and_fails_non_refusal_package(self) -> None:
        normal_oracle = H.make_suite(
            package="core-discovery",
            source="oracle",
            exit_code=0,
            cases=(_make_oracle_case("src/vault.fab::test", "s", "c", "passed"),),
        )
        c_cand = H.parse_c_refusal("", "", 1, package="core-discovery")
        self.assertTrue(c_cand.emit_refused)
        self.assertIn("unexpected_emit_refusal", _gates(H.compare_suites(normal_oracle, c_cand)))

    def test_refusal_case_accepts_explicit_refused_verdict_with_named_reason(self) -> None:
        oracle = H.make_suite(
            package="refusal-flaky",
            source="oracle",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "src/flaky.fab::test",
                    "refusal flaky",
                    "flaky retries are refused by name",
                    "failed",
                    reason="faber: fragilis is rejected — flaky retries are not executed",
                    classification="refuse",
                ),
            ),
        )
        candidate = H.make_suite(
            package="refusal-flaky",
            source="rust",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "src/flaky.fab::test",
                    "refusal flaky",
                    "flaky retries are refused by name",
                    "refused",
                    reason="faber: fragilis is rejected by target emitter",
                ),
            ),
        )
        self.assertEqual(H.compare_suites(oracle, candidate), [])


class NegativeParityGatesTest(unittest.TestCase):
    def test_zero_discovery_with_exit_zero_fails_for_all_five_runners(self) -> None:
        oracle = H.make_suite(
            package="core-discovery",
            source="oracle",
            exit_code=0,
            cases=(
                _make_oracle_case("src/a.fab::test", "s", "case one", "passed"),
                _make_oracle_case("src/a.fab::test", "s", "case two", "passed"),
            ),
        )
        samples = [
            ("rust", "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored\n", ""),
            ("python", "", "Ran 0 tests in 0.000s\n\nOK\n"),
            ("go", '{"Action":"output","Package":"p","Output":"?   \\tp\\t[no test files]\\n"}\n', ""),
            ("ts", "TAP version 13\n1..0\n# tests 0\n", ""),
            ("swift", "Test run with 0 tests passed after 0.001 seconds.\n", ""),
        ]
        for target, out, err in samples:
            with self.subTest(target=target):
                cand = H.parse_native_output(target, out, err, 0, package="core-discovery")
                self.assertEqual(cand.discovered_count, 0)
                gates = _gates(H.compare_suites(oracle, cand))
                self.assertIn("zero_discovery", gates)
                self.assertIn("missing_case", gates)

    def test_under_discovery_with_exit_zero_fails(self) -> None:
        oracle = H.make_suite(
            package="core-discovery",
            source="oracle",
            exit_code=0,
            cases=(
                _make_oracle_case("src/a.fab::test", "s", "case one", "passed"),
                _make_oracle_case("src/a.fab::test", "s", "case two", "passed"),
                _make_oracle_case("src/a.fab::test", "s", "case three", "passed"),
            ),
        )
        cand = H.make_suite(
            package="core-discovery",
            source="rust",
            exit_code=0,
            cases=(_make_oracle_case("src/a.fab::test", "s", "case one", "passed"),),
        )
        gates = _gates(H.compare_suites(oracle, cand))
        self.assertIn("under_discovery", gates)
        self.assertIn("missing_case", gates)
        self.assertIn("counts_mismatch", gates)

    def test_unexpected_pass_on_erratur_fails(self) -> None:
        oracle = H.make_suite(
            package="intentional-failure",
            source="oracle",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "src/failures.fab::test",
                    "intentional failures",
                    "unexpected pass on expect_failure must fail",
                    "failed",
                    reason="faber: erratur expected the test body to fail, but it completed cleanly",
                    classification="xpass-fail",
                ),
            ),
        )
        # Native runner erroneously reports the unexpected pass as `passed` with exit 0.
        cand = H.make_suite(
            package="intentional-failure",
            source="rust",
            exit_code=0,
            cases=(
                _make_oracle_case(
                    "src/failures.fab::test",
                    "intentional failures",
                    "unexpected pass on expect_failure must fail",
                    "passed",
                ),
            ),
        )
        gates = _gates(H.compare_suites(oracle, cand))
        self.assertIn("verdict_mismatch", gates)
        self.assertIn("exit_status", gates)
        self.assertIn("counts_mismatch", gates)

    def test_cargo_should_panic_unexpected_pass_normalizes_to_failed(self) -> None:
        cargo_out = textwrap.dedent(
            """\
            running 1 test
            test failures::xpass - should panic ... FAILED

            failures:

            ---- failures::xpass stdout ----
            note: test did not panic as expected

            failures:
                failures::xpass

            test result: FAILED. 0 passed; 1 failed; 0 ignored
            """
        )
        suite = H.parse_cargo_output(cargo_out, "", 1, package="intentional-failure")
        self.assertEqual(suite.cases[0].verdict, "failed")
        self.assertIn("did not panic", suite.cases[0].reason or "")

    def test_mismatched_hook_trace_order_and_unconditional_teardown_fail(self) -> None:
        oracle = H.make_suite(
            package="hooks-trace",
            source="oracle",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "src/lifecycle.fab::test",
                    "outer/inner",
                    "nested case runs full hook chain",
                    "passed",
                    stdout_trace=(
                        "outer:setup_all",
                        "inner:setup_all",
                        "inner:setup_each",
                        "inner:case",
                        "outer:teardown_all",
                        "inner:teardown_each",
                        "inner:teardown_all",
                    ),
                ),
                _make_oracle_case(
                    "src/lifecycle.fab::test",
                    "outer",
                    "failing case skips teardown",
                    "failed",
                    reason="assertion failed",
                    stdout_trace=(
                        "outer:setup_all",
                        "outer:setup_each",
                        "outer:case_fail_before",
                    ),
                ),
            ),
        )
        cand = H.make_suite(
            package="hooks-trace",
            source="ts",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "src/lifecycle.fab::test",
                    "outer/inner",
                    "nested case runs full hook chain",
                    "passed",
                    # Wrong: reversed teardown order!
                    stdout_trace=(
                        "outer:setup_all",
                        "inner:setup_all",
                        "inner:setup_each",
                        "inner:case",
                        "inner:teardown_each",
                        "inner:teardown_all",
                        "outer:teardown_all",
                    ),
                ),
                _make_oracle_case(
                    "src/lifecycle.fab::test",
                    "outer",
                    "failing case skips teardown",
                    "failed",
                    reason="assertion failed",
                    # Wrong: accidental `finally` ran teardown on failure!
                    stdout_trace=(
                        "outer:setup_all",
                        "outer:setup_each",
                        "outer:case_fail_before",
                        "outer:teardown_each",
                        "outer:teardown_all",
                    ),
                ),
            ),
        )
        findings = H.compare_suites(oracle, cand)
        trace_findings = [f for f in findings if f.gate == "trace_mismatch"]
        self.assertEqual(len(trace_findings), 2)

    def test_silently_dropped_flaky_and_measure_cases_fail(self) -> None:
        for pkg, unit, name, reason in (
            (
                "refusal-flaky",
                "src/flaky.fab::test",
                "flaky retries are refused by name",
                "faber: fragilis is rejected — flaky retries are not executed",
            ),
            (
                "refusal-bench",
                "src/bench.fab::test",
                "benchmarks are refused by name",
                "faber: metior is rejected — benchmarks are not executed by faber test",
            ),
        ):
            with self.subTest(pkg=pkg):
                oracle = H.make_suite(
                    package=pkg,
                    source="oracle",
                    exit_code=1,
                    cases=(
                        _make_oracle_case(
                            unit, pkg, name, "failed", reason=reason, classification="refuse"
                        ),
                    ),
                )
                # Silently dropped (zero discovered, exit 0)
                dropped = H.make_suite(package=pkg, source="rust", exit_code=0, cases=())
                gates = _gates(H.compare_suites(oracle, dropped))
                self.assertIn("zero_discovery", gates)
                self.assertIn("missing_case", gates)
                self.assertIn("exit_status", gates)

                # Collapsed into pass
                collapsed = H.make_suite(
                    package=pkg,
                    source="rust",
                    exit_code=0,
                    cases=(_make_oracle_case(unit, pkg, name, "passed"),),
                )
                c_gates = _gates(H.compare_suites(oracle, collapsed))
                self.assertIn("verdict_mismatch", c_gates)
                self.assertIn("exit_status", c_gates)

    def test_missing_or_empty_skip_and_refusal_reasons_fail(self) -> None:
        oracle = H.make_suite(
            package="modifiers",
            source="oracle",
            exit_code=0,
            cases=(
                _make_oracle_case(
                    "src/modifiers.fab::test",
                    "modifiers",
                    "skipped with reason",
                    "skipped",
                    reason="faber: omitte - waiting on runtime capability",
                ),
            ),
        )
        cand = H.make_suite(
            package="modifiers",
            source="python",
            exit_code=0,
            cases=(
                _make_oracle_case(
                    "src/modifiers.fab::test",
                    "modifiers",
                    "skipped with reason",
                    "skipped",
                    reason="   ",
                ),
            ),
        )
        self.assertIn("empty_reason", _gates(H.compare_suites(oracle, cand)))

        ref_oracle = H.make_suite(
            package="refusal-flaky",
            source="oracle",
            exit_code=1,
            cases=(
                _make_oracle_case(
                    "src/flaky.fab::test",
                    "refusal flaky",
                    "flaky retries are refused by name",
                    "failed",
                    reason="faber: fragilis is rejected — flaky retries are not executed",
                    classification="refuse",
                ),
            ),
        )
        wrong_reason = H.make_suite(
            package="refusal-flaky",
            source="rust",
            exit_code=1,
            emit_refused=True,
            refusal_reason="faber: metior is rejected",
            cases=(),
            discovered_count=0,
        )
        self.assertIn("reason_mismatch", _gates(H.compare_suites(ref_oracle, wrong_reason)))

    def test_mismatched_exit_status_fails(self) -> None:
        oracle = H.make_suite(
            package="core-discovery",
            source="oracle",
            exit_code=0,
            cases=(_make_oracle_case("src/a.fab::test", "s", "ok", "passed"),),
        )
        cand = H.make_suite(
            package="core-discovery",
            source="go",
            exit_code=1,
            cases=(_make_oracle_case("src/a.fab::test", "s", "ok", "passed"),),
        )
        self.assertIn("exit_status", _gates(H.compare_suites(oracle, cand)))

    def test_unexpected_extra_case_fails(self) -> None:
        oracle = H.make_suite(
            package="focus-only",
            source="oracle",
            exit_code=0,
            cases=(_make_oracle_case("src/alpha.fab::test", "alpha", "focused", "passed"),),
        )
        cand = H.make_suite(
            package="focus-only",
            source="go",
            exit_code=0,
            cases=(
                _make_oracle_case("src/alpha.fab::test", "alpha", "focused", "passed"),
                _make_oracle_case("src/beta.fab::test", "beta", "unfocused leaked", "passed"),
            ),
        )
        gates = _gates(H.compare_suites(oracle, cand))
        self.assertIn("unexpected_case", gates)
        self.assertIn("counts_mismatch", gates)

    def test_emit_refusal_parser_rejects_bare_path_crash(self) -> None:
        crash_stderr = "thread 'main' panicked reading fixtures/test-emission/refusal-flaky/src/flaky.fab"
        self.assertIsNone(H._parse_emit_refusal_message(crash_stderr, ""))
        crash_bench = "IO error opening fixtures/test-emission/refusal-bench/src/bench.fab"
        self.assertIsNone(H._parse_emit_refusal_message(crash_bench, ""))
        self.assertEqual(
            H._parse_emit_refusal_message(
                "faber: fragilis is rejected — flaky retries are not executed", ""
            ),
            "faber: fragilis is rejected — flaky retries are not executed",
        )
        self.assertEqual(
            H._parse_emit_refusal_message(
                "", '{"status": "refused", "reason": "faber: metior is rejected"}'
            ),
            "faber: metior is rejected",
        )


class CliIntegrationTest(unittest.TestCase):
    def test_cli_compare_and_run_with_mock_faber(self) -> None:
        with tempfile.TemporaryDirectory(prefix="parity-cli-") as tmp:
            root = Path(tmp)
            mock_faber = root / "mock-faber"
            mock_faber.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import json, pathlib, sys
                    args = sys.argv[1:]
                    if args[0] == "test" and "--json" in args:
                        pkg = pathlib.Path(args[-1])
                        print(json.dumps({
                            "success": True,
                            "passed": 1,
                            "failed": 0,
                            "blocked": 0,
                            "skipped": 0,
                            "cases": [{
                                "unit": f"{pkg}/src/a.fab::test",
                                "suite": "suite",
                                "name": "works",
                                "path": f"{pkg}/src/a.fab::test::suite/works",
                                "status": "passed",
                                "duration_ms": 1,
                                "reason": None,
                                "gap": None,
                            }],
                            "census": {"blocked": [], "gaps": []},
                        }))
                        sys.exit(0)
                    if args[0] == "build" and "--with-tests" in args:
                        out_dir = pathlib.Path(args[args.index("--out-dir") + 1])
                        out_dir.mkdir(parents=True, exist_ok=True)
                        (out_dir / "test_mock.py").write_text(
                            "import unittest\\n"
                            "class suite(unittest.TestCase):\\n"
                            "    def test_works(self):\\n"
                            "        '''works'''\\n"
                            "        self.assertEqual(1, 1)\\n"
                        )
                        sys.exit(0)
                    sys.stderr.write(f"unexpected args: {args}\\n")
                    sys.exit(2)
                    """
                ),
                encoding="utf-8",
            )
            os.chmod(mock_faber, stat.S_IRWXU)

            pkg_dir = root / "demo"
            pkg_dir.mkdir()
            manifest = root / "manifest.toml"
            manifest.write_text(
                textwrap.dedent(
                    """\
                    schema_version = 1
                    [[packages]]
                    name = "demo"
                    path = "demo"
                    kind = "lib"
                    check_exit = 0
                    test_exit = 0
                    expected_counts = { passed = 1, failed = 0, blocked = 0, skipped = 0, success = true }
                    [[packages.cases]]
                    unit = "src/a.fab::test"
                    suite = "suite"
                    name = "works"
                    classification = "pass"
                    json_status = "passed"
                    """
                ),
                encoding="utf-8",
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(HARNESS_PATH),
                    "run",
                    "--target",
                    "python",
                    "--faber",
                    str(mock_faber),
                    "--manifest",
                    str(manifest),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["packages"][0]["candidate"]["discovered_count"], 1)

            # Also exercise `parse` + `compare` subcommands.
            oracle_path = root / "oracle.json"
            oracle_path.write_text(json.dumps(payload["packages"][0]["oracle"]), encoding="utf-8")
            raw_tap = root / "out.tap"
            raw_tap.write_text(
                "TAP version 13\n# Subtest: suite\n    ok 1 - works\n    1..1\nok 1 - suite\n  ---\n  type: 'suite'\n  ...\n1..1\n# tests 1\n",
                encoding="utf-8",
            )
            cmp_proc = subprocess.run(
                [
                    sys.executable,
                    str(HARNESS_PATH),
                    "compare",
                    "--oracle",
                    str(oracle_path),
                    "--target",
                    "ts",
                    "--native-output",
                    str(raw_tap),
                    "--native-exit",
                    "0",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cmp_proc.returncode, 0, cmp_proc.stdout + cmp_proc.stderr)


if __name__ == "__main__":
    unittest.main()
