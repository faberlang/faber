#!/usr/bin/env python3
"""Unit tests for `bench_wasm_output_and_fragments_l4.py`."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_hir_scale as base  # noqa: E402
import bench_wasm_output_and_fragments_l4 as l4  # noqa: E402


class TestBenchWasmOutputAndFragmentsL4(unittest.TestCase):
    def test_edit_expectations_match_diamond_fixture_math(self) -> None:
        profile = base.Profile(fan_out=2, cross_links=2, body_lines=8)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, pkg, baseline = base.build_diamond_fixture(root, profile)
            exps = l4.compute_edit_expectations(profile, baseline)

            self.assertEqual(exps["clean"].expected_checksum, baseline.expected_checksum)
            self.assertEqual(exps["warm_noop"].expected_checksum, baseline.expected_checksum)
            self.assertEqual(exps["revert"].expected_checksum, baseline.expected_checksum)
            self.assertEqual(exps["revert_warm"].expected_checksum, baseline.expected_checksum)

            # Leaf delta for fan_out=2 is 4 + 4*2 = 12 (4 in main + 4 per branch).
            self.assertEqual(exps["leaf_body_edit"].expected_checksum, baseline.expected_checksum + 12)
            self.assertEqual(
                int(exps["leaf_body_edit"].expected_answers["dia:core_util"]),
                int(baseline.expected_answers["dia:core_util"]) + 1,
            )
            self.assertEqual(
                int(exps["leaf_body_edit"].expected_answers["dia:alt_util"]),
                int(baseline.expected_answers["dia:alt_util"]) + 1,
            )
            self.assertEqual(
                int(exps["leaf_body_edit"].expected_answers["dia:branch_0"]),
                int(baseline.expected_answers["dia:branch_0"]) + 4,
            )
            self.assertEqual(
                int(exps["leaf_body_edit"].expected_answers["dia:branch_mid"]),
                int(baseline.expected_answers["dia:branch_mid"]) + 4,
            )

            # Mid delta is +100 on branch_mid (which is branch 1 == last for fan_out=2).
            self.assertEqual(exps["mid_body_edit"].expected_checksum, exps["leaf_body_edit"].expected_checksum + 100)
            self.assertEqual(
                int(exps["mid_body_edit"].expected_answers["dia:branch_mid"]),
                int(exps["leaf_body_edit"].expected_answers["dia:branch_mid"]) + 100,
            )
            self.assertEqual(
                int(exps["mid_body_edit"].expected_answers["dia:branch_1"]),
                int(exps["leaf_body_edit"].expected_answers["dia:branch_1"]) + 100,
            )

            # Root delta is +17 on main checksum only.
            self.assertEqual(exps["root_body_edit"].expected_checksum, exps["mid_body_edit"].expected_checksum + 17)
            self.assertEqual(exps["root_body_edit"].expected_answers, exps["mid_body_edit"].expected_answers)

            # Apply edits and ensure target files mutate cleanly.
            self.assertEqual(l4.apply_diamond_body_edit(pkg, profile, "leaf_body_edit"), "src/core/leaf.fab")
            self.assertIn("leaf_work(x) + 12", (pkg / "src/core/leaf.fab").read_text(encoding="utf-8"))
            self.assertEqual(
                l4.apply_diamond_body_edit(pkg, profile, "mid_body_edit"),
                "src/mid/branch_1/helper.fab",
            )
            self.assertIn("613 + helper_leaf.leaf_base(0)", (pkg / "src/mid/branch_1/helper.fab").read_text(encoding="utf-8"))
            self.assertEqual(l4.apply_diamond_body_edit(pkg, profile, "root_body_edit"), "src/main.fab")
            self.assertIn("mut int total ← 17", (pkg / "src/main.fab").read_text(encoding="utf-8"))

    def test_invariants_l1_hit_passes_and_fails_on_plugin_launch(self) -> None:
        good_phase = {
            "preflight": {"analyses": 0, "modules_analyzed": 0},
            "prepare": {"hir_snapshots_encoded": 0},
            "transport": {"document_writes": 0},
            "plugin": {"launches": 0},
            "ir_cache": {"enabled": True, "exact_hits": 1, "blobs_written": 0},
        }
        store = {"pins": 0, "exists": 1}
        ok = l4.evaluate_l4_invariants(
            "warm_noop",
            good_phase,
            None,
            store,
            expected_modules=8,
            expected_wasm_sha256="abc",
            actual_wasm_sha256="abc",
            returncode=0,
        )
        self.assertTrue(all(ok.values()), ok)

        bad_phase = json.loads(json.dumps(good_phase))
        bad_phase["plugin"]["launches"] = 1
        bad = l4.evaluate_l4_invariants(
            "warm_noop",
            bad_phase,
            None,
            store,
            expected_modules=8,
            expected_wasm_sha256="abc",
            actual_wasm_sha256="abc",
            returncode=0,
        )
        self.assertFalse(bad["zero_plugin_launches"])

    def test_invariants_l3_edit_and_revert(self) -> None:
        phase = {
            "preflight": {"analyses": 1, "modules_analyzed": 1, "modules_skipped_frontend": 7, "modules_reloaded_lazy": 0},
            "prepare": {"hir_snapshots_encoded": 1},
            "transport": {"document_writes": 8},
            "plugin": {"launches": 1},
            "ir_cache": {"enabled": True, "exact_hits": 0, "generations_published": 1, "blobs_written": 2},
        }
        frag_edit = {
            "hits": 7,
            "misses": 1,
            "corrupt_fallbacks": 0,
            "skipped_funcs": 14,
            "lowered_funcs": 2,
        }
        ok_edit = l4.evaluate_l4_invariants(
            "leaf_body_edit",
            phase,
            frag_edit,
            {"pins": 0, "exists": 1},
            expected_modules=8,
            expected_wasm_sha256="def",
            actual_wasm_sha256="def",
            returncode=0,
        )
        self.assertTrue(all(ok_edit.values()), ok_edit)

        frag_revert = {
            "hits": 8,
            "misses": 0,
            "corrupt_fallbacks": 0,
            "skipped_funcs": 16,
            "lowered_funcs": 0,
        }
        ok_rev = l4.evaluate_l4_invariants(
            "revert",
            phase,
            frag_revert,
            {"pins": 0, "exists": 1},
            expected_modules=8,
            expected_wasm_sha256="abc",
            actual_wasm_sha256="abc",
            returncode=0,
        )
        self.assertTrue(all(ok_rev.values()), ok_rev)

        frag_bad = dict(frag_revert, corrupt_fallbacks=1)
        bad_rev = l4.evaluate_l4_invariants(
            "revert",
            phase,
            frag_bad,
            {"pins": 0, "exists": 1},
            expected_modules=8,
            expected_wasm_sha256="abc",
            actual_wasm_sha256="abc",
            returncode=0,
        )
        self.assertFalse(bad_rev["frag_zero_corrupt"])

    def test_snapshot_store_breakdown_and_fragment_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = pathlib.Path(tmp) / "pkg"
            root = pkg / "target" / "faber" / "ir" / "v1"
            (root / "blobs" / "aa").mkdir(parents=True)
            (root / "outputs" / "index").mkdir(parents=True)
            (root / "wasm-fragments" / "deadbeef").mkdir(parents=True)
            (root / "pins").mkdir(parents=True)
            (root / "blobs" / "aa" / "b1").write_bytes(b"12345")
            (root / "outputs" / "index" / "o1.json").write_bytes(b"{}")
            (root / "wasm-fragments" / "deadbeef" / "f1.fwlf").write_bytes(b"FWLF")
            (root / "head.json").write_bytes(b"{}")

            bd = l4.snapshot_store_breakdown(pkg)
            self.assertEqual(bd["exists"], 1)
            self.assertEqual(bd["blobs_bytes"], 5)
            self.assertEqual(bd["outputs_bytes"], 2)
            self.assertEqual(bd["wasm_fragments_bytes"], 4)
            self.assertEqual(bd["total_bytes"], 13)
            self.assertEqual(bd["pins"], 0)

            stats_path = pathlib.Path(tmp) / "stats.json"
            self.assertIsNone(l4.parse_fragment_stats(stats_path))
            stats_path.write_text('{"schema":1,"hits":7,"misses":1}\n', encoding="utf-8")
            self.assertEqual(l4.parse_fragment_stats(stats_path)["hits"], 7)

    def test_render_markdown_contains_all_scenarios(self) -> None:
        summaries = {}
        for sc in l4.SCENARIO_ORDER:
            summaries[sc] = {
                "median_s": 0.123,
                "raw_elapsed_s": [0.123, 0.124],
                "peak_pgid_rss_mib": 10.0,
                "parent_peak_rss_mib": 9.0,
                "child_peak_rss_mib": 1.0,
                "max_swap_delta_mib": 0.0,
                "plugin_launches": 0 if sc in l4.L1_HIT_SCENARIOS else 1,
                "modules_analyzed": 0,
                "modules_skipped_frontend": 0,
                "modules_reloaded_lazy": 0,
                "hir_snapshots_encoded": 0,
                "transport_document_writes": 0,
                "fragment_stats": None,
                "wasm_sha256": "abcdef0123456789",
                "all_invariants_passed": True,
                "all_runtime_verified": True,
            }
        md = l4.render_markdown(
            {
                "profiles": [
                    {
                        "profile": {"label": "m8-x2-b535"},
                        "fixture": {"local_modules": 8},
                        "summaries": summaries,
                    }
                ]
            }
        )
        for sc in l4.SCENARIO_ORDER:
            self.assertIn(f"`{sc}`", md)
        self.assertIn("PASS", md)


if __name__ == "__main__":
    unittest.main()
