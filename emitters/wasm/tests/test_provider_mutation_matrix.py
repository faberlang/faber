#!/usr/bin/env python3
"""Companion test suite for `provider_mutation_matrix.py` (#315 / #302 / #297).

Covers:
  - Hard refusal of `full` carriage on large profiles (m36, m80) in API and CLI
  - Resolved-source-identity comparison (permuted `module-{i}.fab` indices do NOT
    cause false diffs; duplicate `source` entries fail closed)
  - Non-collapse of equal basenames (`src/alpha/helper.fab` vs `src/beta/helper.fab`)
  - Assertion logic for noop, leaf_edit, external_badge_edit, declaration_reorder,
    aliases, and equal_basenames
  - Sequential mutation replay compatibility for `diamond_scenario_steps()` and
    `equal_basenames_scenario_steps()` on freshly generated fixtures
  - End-to-end matrix execution against the lane-built or configured `faber` binary
    (verifying exact changed sets, `reduced` vs `full` boundary, and JSON schema)
  - End-to-end `oracle_clean_vs_reuse.py` replay when a matched plugin is available
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_hir_scale as bench  # noqa: E402
import oracle_clean_vs_reuse as oracle  # noqa: E402
import provider_mutation_matrix as matrix  # noqa: E402


def _default_faber() -> str | None:
    env = os.environ.get("FABER")
    if env:
        return env
    lane_debug = REPO_ROOT / "target" / "debug" / "faber-full"
    if lane_debug.exists():
        return str(lane_debug)
    installed = pathlib.Path.home() / ".faber" / "bin" / "faber"
    if installed.exists():
        return str(installed)
    return None


def _default_plugin() -> str | None:
    env = os.environ.get("FABER_EMIT_WASM_BIN") or os.environ.get("WASM_PLUGIN")
    if env:
        return env
    installed = pathlib.Path.home() / ".faber" / "emitters" / "faber-emit-wasm"
    if installed.exists():
        return str(installed)
    return None


def _write_fake_capture(
    root: pathlib.Path,
    modules: list[tuple[str, str, str, list[dict[str, str]]]],
    *,
    entry: str = "src/main.fab",
) -> pathlib.Path:
    """Write a synthetic transport dir from `(source, document, body, imports)` tuples."""
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for source, doc_name, body, imports in modules:
        (root / doc_name).write_text(body, encoding="utf-8")
        records.append(
            {
                "source": source,
                "segments": source.removesuffix(".fab").split("/"),
                "document": doc_name,
                "imports": imports,
                "providers": [],
            }
        )
    pkg = {
        "version": 1,
        "manifest": None,
        "entry": entry,
        "modules": records,
        "device": None,
    }
    (root / "package.json").write_text(json.dumps(pkg), encoding="utf-8")
    return root


class GuardAndParsingTests(unittest.TestCase):
    def test_refuses_full_carriage_on_m36_and_m80(self) -> None:
        m36 = matrix.parse_profile("16:4:535")
        m80 = matrix.parse_profile("38:5:535")
        self.assertEqual(m36.local_modules, 36)
        self.assertEqual(m80.local_modules, 80)

        for profile in (m36, m80):
            with self.assertRaises(matrix.FullCarriageRefusedError):
                matrix.enforce_full_carriage_guard(profile, ("full",))
            with self.assertRaises(matrix.FullCarriageRefusedError):
                matrix.enforce_full_carriage_guard(profile, ("reduced", "full"))
            # Reduced-only MUST be allowed on large profiles.
            matrix.enforce_full_carriage_guard(profile, ("reduced",))

    def test_allows_full_carriage_on_m8(self) -> None:
        m8 = matrix.parse_profile("2:2:16")
        self.assertEqual(m8.local_modules, 8)
        matrix.enforce_full_carriage_guard(m8, ("reduced", "full"))

    def test_cli_exits_nonzero_on_m36_and_m80_full(self) -> None:
        script = str(HERE / "provider_mutation_matrix.py")
        for spec in ("16:4:535", "38:5:535"):
            proc = subprocess.run(
                [sys.executable, "-B", script, "--profile", spec, "--modes", "reduced,full"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn("Refusing full local provider carriage", proc.stderr)

    def test_parse_modes_validation(self) -> None:
        self.assertEqual(matrix.parse_modes("reduced, full, reduced"), ("reduced", "full"))
        with self.assertRaises(ValueError):
            matrix.parse_modes("baseline")
        with self.assertRaises(ValueError):
            matrix.parse_modes("  ")


class IdentityComparisonTests(unittest.TestCase):
    def test_ignores_transport_document_index_permutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cap_a = _write_fake_capture(
                root / "a",
                [
                    ("src/alpha/helper.fab", "module-0.fab", "+++ sexp hir\n(unit alpha)\n", []),
                    ("src/beta/helper.fab", "module-1.fab", "+++ sexp hir\n(unit beta)\n", []),
                    ("src/main.fab", "module-2.fab", "+++ sexp hir\n(unit main)\n", []),
                ],
            )
            # Swap module-0.fab and module-1.fab indices while keeping content by `source` identical.
            cap_b = _write_fake_capture(
                root / "b",
                [
                    ("src/beta/helper.fab", "module-0.fab", "+++ sexp hir\n(unit beta)\n", []),
                    ("src/alpha/helper.fab", "module-1.fab", "+++ sexp hir\n(unit alpha)\n", []),
                    ("src/main.fab", "module-2.fab", "+++ sexp hir\n(unit main)\n", []),
                ],
            )
            snap_a = matrix.load_capture_dir(cap_a, mode="reduced")
            snap_b = matrix.load_capture_dir(cap_b, mode="reduced")
            diff = matrix.compare_captures(snap_a, snap_b)
            self.assertEqual(diff.changed_count, 0)
            self.assertEqual(diff.unchanged_count, 3)
            self.assertEqual(diff.added_sources, ())
            self.assertEqual(diff.removed_sources, ())

    def test_equal_basenames_never_collapse_in_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base = _write_fake_capture(
                root / "base",
                [
                    ("src/alpha/helper.fab", "module-0.fab", "+++ sexp hir\n(val 101)\n", []),
                    (
                        "src/alpha/caller.fab",
                        "module-1.fab",
                        "+++ sexp hir\n(caller alpha)\n",
                        [{"binding": "h", "source": "src/alpha/helper.fab"}],
                    ),
                    ("src/beta/helper.fab", "module-2.fab", "+++ sexp hir\n(val 202)\n", []),
                    (
                        "src/beta/caller.fab",
                        "module-3.fab",
                        "+++ sexp hir\n(caller beta)\n",
                        [{"binding": "h", "source": "src/beta/helper.fab"}],
                    ),
                    ("src/main.fab", "module-4.fab", "+++ sexp hir\n(main)\n", []),
                ],
            )
            mut = _write_fake_capture(
                root / "mut",
                [
                    ("src/alpha/helper.fab", "module-0.fab", "+++ sexp hir\n(val 109)\n", []),
                    (
                        "src/alpha/caller.fab",
                        "module-1.fab",
                        "+++ sexp hir\n(caller alpha)\n",
                        [{"binding": "h", "source": "src/alpha/helper.fab"}],
                    ),
                    ("src/beta/helper.fab", "module-2.fab", "+++ sexp hir\n(val 202)\n", []),
                    (
                        "src/beta/caller.fab",
                        "module-3.fab",
                        "+++ sexp hir\n(caller beta)\n",
                        [{"binding": "h", "source": "src/beta/helper.fab"}],
                    ),
                    ("src/main.fab", "module-4.fab", "+++ sexp hir\n(main)\n", []),
                ],
            )
            snap_base = matrix.load_capture_dir(base, mode="reduced")
            snap_mut = matrix.load_capture_dir(mut, mode="reduced")
            diff = matrix.compare_captures(snap_base, snap_mut)
            self.assertEqual(diff.changed_sources, ("src/alpha/helper.fab",))
            self.assertIn("src/beta/helper.fab", diff.unchanged_sources)
            self.assertIn("src/beta/caller.fab", diff.unchanged_sources)

            scenario = next(
                s for s in matrix.equal_basenames_scenarios() if s.name == "equal_basenames_edit_alpha"
            )
            assertions, _notes = matrix._evaluate_scenario_assertions(
                scenario, "reduced", snap_base, snap_mut, diff
            )
            self.assertTrue(all(assertions.values()), assertions)

    def test_duplicate_source_identity_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cap = _write_fake_capture(
                pathlib.Path(tmp) / "dup",
                [
                    ("src/same.fab", "module-0.fab", "a", []),
                    ("src/same.fab", "module-1.fab", "b", []),
                ],
            )
            with self.assertRaises(ValueError):
                matrix.load_capture_dir(cap, mode="reduced")

    def test_temp_root_normalization_flags_leak_without_false_diff(self) -> None:
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            r1, r2 = pathlib.Path(t1), pathlib.Path(t2)
            p1 = oracle.build_prefix_map([(r1 / "pkg", "<PACKAGE_DIR>")])
            p2 = oracle.build_prefix_map([(r2 / "pkg", "<PACKAGE_DIR>")])
            c1 = _write_fake_capture(
                r1 / "cap",
                [("src/node.fab", "module-0.fab", f'(row "{r1}/pkg/src/helper.fab")\n', [])],
                entry="src/node.fab",
            )
            c2 = _write_fake_capture(
                r2 / "cap",
                [("src/node.fab", "module-0.fab", f'(row "{r2}/pkg/src/helper.fab")\n', [])],
                entry="src/node.fab",
            )
            s1 = matrix.load_capture_dir(c1, mode="reduced", prefix_map=p1)
            s2 = matrix.load_capture_dir(c2, mode="reduced", prefix_map=p2)
            self.assertTrue(s1.documents["src/node.fab"].contains_temp_root)
            self.assertTrue(s2.documents["src/node.fab"].contains_temp_root)
            self.assertEqual(matrix.compare_captures(s1, s2).changed_count, 0)


class ScenarioMutationTests(unittest.TestCase):
    def test_diamond_standalone_and_sequential_mutations_apply_cleanly(self) -> None:
        profile = matrix.parse_profile("2:2:16")
        # Standalone scenarios
        for scenario in matrix.diamond_scenarios(profile):
            with tempfile.TemporaryDirectory() as tmp:
                vendor, consumer, _ = bench.build_diamond_fixture(pathlib.Path(tmp), profile)
                for mut in scenario.mutations:
                    oracle.apply_mutation(consumer, vendor, mut)
        # Sequential oracle replay steps
        with tempfile.TemporaryDirectory() as tmp:
            vendor, consumer, _ = bench.build_diamond_fixture(pathlib.Path(tmp), profile)
            for step in matrix.diamond_scenario_steps(profile):
                for mut in step.mutations:
                    oracle.apply_mutation(consumer, vendor, mut)

    def test_equal_basenames_standalone_and_sequential_mutations_apply_cleanly(self) -> None:
        for scenario in matrix.equal_basenames_scenarios():
            with tempfile.TemporaryDirectory() as tmp:
                vendor, consumer, _ = matrix.build_equal_basenames_fixture(pathlib.Path(tmp))
                for mut in scenario.mutations:
                    oracle.apply_mutation(consumer, vendor, mut)
        with tempfile.TemporaryDirectory() as tmp:
            vendor, consumer, _ = matrix.build_equal_basenames_fixture(pathlib.Path(tmp))
            for step in matrix.equal_basenames_scenario_steps():
                for mut in step.mutations:
                    oracle.apply_mutation(consumer, vendor, mut)


class LiveMatrixIntegrationTests(unittest.TestCase):
    def test_live_m8_and_equal_basenames_matrix(self) -> None:
        faber_bin = _default_faber()
        if faber_bin is None:
            self.skipTest("no faber binary available")
        plugin_bin = _default_plugin()
        _, _, _, plugin_caps = matrix._probe_versions(faber_bin, plugin_bin)
        host_schema = matrix._detect_host_hir_schema(faber_bin, plugin_caps)
        supports_reduced = host_schema is not None and host_schema >= 168

        report = matrix.run_matrix(
            faber_bin=faber_bin,
            plugin_bin=plugin_bin,
            profile=matrix.parse_profile("2:2:16"),
            modes=("reduced", "full"),
            require_reduced_effect=supports_reduced,
        )
        self.assertEqual(report["profile"]["local_modules"], 8)
        self.assertEqual(report["modes"], ["reduced", "full"])
        self.assertIn("commit", report["tested_revision"])

        by_key = {(s["fixture"], s["name"], s["mode"]): s for s in report["scenarios"]}
        self.assertEqual(by_key[("diamond", "noop", "reduced")]["changed_count"], 0)
        self.assertEqual(by_key[("diamond", "noop", "full")]["changed_count"], 0)
        self.assertEqual(by_key[("equal_basenames", "equal_basenames_noop", "reduced")]["changed_count"], 0)
        self.assertEqual(by_key[("equal_basenames", "equal_basenames_noop", "full")]["changed_count"], 0)

        # In full mode, alpha edit touches alpha/helper + alpha/caller + main (never beta/*).
        self.assertEqual(
            set(by_key[("equal_basenames", "equal_basenames_edit_alpha", "full")]["changed_sources"]),
            {"src/alpha/helper.fab", "src/alpha/caller.fab", "src/main.fab"},
        )
        self.assertEqual(
            set(by_key[("equal_basenames", "equal_basenames_edit_beta", "full")]["changed_sources"]),
            {"src/beta/helper.fab", "src/beta/caller.fab", "src/main.fab"},
        )

        if supports_reduced:
            self.assertTrue(report["passed"], matrix.format_report_summary(report))
            self.assertTrue(report["reduced_carriage_effective"])
            self.assertEqual(
                by_key[("diamond", "leaf_edit", "reduced")]["changed_sources"],
                ["src/core/leaf.fab"],
            )
            self.assertEqual(
                by_key[("diamond", "leaf_edit", "full")]["changed_count"],
                8,
            )
            self.assertEqual(
                by_key[("diamond", "external_badge_edit", "reduced")]["changed_count"],
                4,
            )
            self.assertEqual(
                by_key[("diamond", "external_badge_edit", "full")]["changed_count"],
                4,
            )
            self.assertEqual(
                by_key[("equal_basenames", "equal_basenames_edit_alpha", "reduced")]["changed_sources"],
                ["src/alpha/helper.fab"],
            )
            self.assertEqual(
                by_key[("equal_basenames", "equal_basenames_edit_beta", "reduced")]["changed_sources"],
                ["src/beta/helper.fab"],
            )

    def test_live_oracle_replay_matches_if_matched_plugin(self) -> None:
        faber_bin = _default_faber()
        plugin_bin = _default_plugin()
        if faber_bin is None or plugin_bin is None:
            self.skipTest("faber or faber-emit-wasm binary unavailable")
        _, _, plugin_resolved, plugin_caps = matrix._probe_versions(faber_bin, plugin_bin)
        host_schema = matrix._detect_host_hir_schema(faber_bin, plugin_caps)
        plugin_schema = (plugin_caps or {}).get("schema_versions", {}).get("hir")
        if host_schema is not None and plugin_schema is not None and host_schema != plugin_schema:
            self.skipTest(f"mismatched HIR schemas (host={host_schema}, plugin={plugin_schema})")

        cfg = oracle.OracleConfig(
            faber_bin=faber_bin,
            plugin_bin=plugin_resolved,
            target="wasm",
            timeout_s=120.0,
        )
        d_rep = matrix.run_oracle_replay("diamond", cfg)
        self.assertTrue(d_rep.passed, oracle.format_report_summary(d_rep))
        e_rep = matrix.run_oracle_replay("equal_basenames", cfg)
        self.assertTrue(e_rep.passed, oracle.format_report_summary(e_rep))


if __name__ == "__main__":
    unittest.main()
