#!/usr/bin/env python3
"""Unit tests for the B6 cold-build ablation benchmark harness (`bench_cold_ablation.py`)."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_cold_ablation as b6  # noqa: E402


class BenchColdAblationTest(unittest.TestCase):
    def test_ablation_modes_cover_baseline_each_single_and_all(self) -> None:
        self.assertEqual(len(b6.ABLATION_MODES), 6)
        self.assertEqual(
            [m.name for m in b6.ABLATION_MODES],
            [
                "baseline",
                "b2_compact",
                "b3_streaming",
                "b4_preflight",
                "b5_rational",
                "all_combined",
            ],
        )
        base_mode = b6.MODE_BY_NAME["baseline"]
        self.assertEqual(
            base_mode.disable_env(),
            {
                b6.DISABLE_STREAM_ENV: "1",
                b6.DISABLE_PREFLIGHT_ENV: "1",
                b6.DISABLE_RATIONAL_ENV: "1",
            },
        )
        all_mode = b6.MODE_BY_NAME["all_combined"]
        self.assertEqual(all_mode.disable_env(), {})
        self.assertTrue(all_mode.compact_hir)

    def test_interleaved_schedule_rotates_every_repeat(self) -> None:
        modes = list(b6.ABLATION_MODES)
        sched = b6.interleaved_schedule(modes, 5)
        self.assertEqual(len(sched), 30)
        first_in_repeat = [sched[r * len(modes)][1].name for r in range(5)]
        self.assertEqual(len(set(first_in_repeat)), 5)
        for rep in range(5):
            rep_modes = [m.name for r, m in sched if r == rep]
            self.assertEqual(sorted(rep_modes), sorted(m.name for m in modes))

    def test_interleaved_schedule_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            b6.interleaved_schedule(list(b6.ABLATION_MODES), 0)
        with self.assertRaises(ValueError):
            b6.interleaved_schedule([], 3)

    def test_build_plugin_caps_preserves_reduced_carriage(self) -> None:
        raw = {
            "protocol_version": 1,
            "target": "wasm",
            "package_omit_local_providers": True,
            "package_compact_hir": True,
            "schema_versions": {"hir": 169},
        }
        pretty = b6.build_plugin_caps(raw, compact_hir=False)
        self.assertTrue(pretty["package_omit_local_providers"])
        self.assertNotIn("package_compact_hir", pretty)

        compact = b6.build_plugin_caps(raw, compact_hir=True, schema_override=167)
        self.assertTrue(compact["package_omit_local_providers"])
        self.assertTrue(compact["package_compact_hir"])
        self.assertEqual(compact["schema_versions"]["hir"], 167)
        self.assertEqual(raw["schema_versions"]["hir"], 169)

        with self.assertRaises(RuntimeError):
            b6.build_plugin_caps({"schema_versions": {"hir": 169}}, compact_hir=True)

    def test_make_mode_env_sets_and_clears_toggles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp) / "home"
            pc = pathlib.Path(tmp) / "pc.json"
            env_base = b6.make_mode_env(home, b6.MODE_BY_NAME["baseline"], pc)
            self.assertEqual(env_base["HOME"], str(home))
            self.assertEqual(env_base[b6.DISABLE_STREAM_ENV], "1")
            self.assertEqual(env_base[b6.DISABLE_PREFLIGHT_ENV], "1")
            self.assertEqual(env_base[b6.DISABLE_RATIONAL_ENV], "1")
            self.assertEqual(env_base[b6.PHASE_COUNTS_ENV], str(pc))

            env_all = b6.make_mode_env(home, b6.MODE_BY_NAME["all_combined"], pc)
            self.assertNotIn(b6.DISABLE_STREAM_ENV, env_all)
            self.assertNotIn(b6.DISABLE_PREFLIGHT_ENV, env_all)
            self.assertNotIn(b6.DISABLE_RATIONAL_ENV, env_all)

    def test_verify_phase_counts_contract(self) -> None:
        def make_counts(
            *,
            pre: int,
            prep: int,
            decodes: int,
            validations: int,
            peak: int,
            total: int,
        ) -> dict:
            return {
                "preflight": {"analyses": pre},
                "prepare": {"analyses": prep},
                "decodes": {
                    "hir_document_decodes": decodes,
                    "hir_artifact_validations": validations,
                },
                "transport": {
                    "peak_pending_document_bytes": peak,
                    "transport_bytes_written": total,
                },
            }

        b6.verify_phase_counts_contract(
            b6.MODE_BY_NAME["baseline"],
            make_counts(pre=1, prep=1, decodes=8, validations=0, peak=1000, total=1004),
            8,
        )
        b6.verify_phase_counts_contract(
            b6.MODE_BY_NAME["b3_streaming"],
            make_counts(pre=1, prep=1, decodes=8, validations=0, peak=200, total=1004),
            8,
        )
        b6.verify_phase_counts_contract(
            b6.MODE_BY_NAME["b4_preflight"],
            make_counts(pre=1, prep=0, decodes=8, validations=0, peak=1000, total=1004),
            8,
        )
        b6.verify_phase_counts_contract(
            b6.MODE_BY_NAME["b5_rational"],
            make_counts(pre=1, prep=1, decodes=0, validations=8, peak=1000, total=1004),
            8,
        )
        b6.verify_phase_counts_contract(
            b6.MODE_BY_NAME["all_combined"],
            make_counts(pre=1, prep=0, decodes=0, validations=8, peak=200, total=1004),
            8,
        )

        with self.assertRaises(AssertionError):
            b6.verify_phase_counts_contract(
                b6.MODE_BY_NAME["b4_preflight"],
                make_counts(pre=1, prep=1, decodes=8, validations=0, peak=1000, total=1004),
                8,
            )
        with self.assertRaises(AssertionError):
            b6.verify_phase_counts_contract(
                b6.MODE_BY_NAME["b5_rational"],
                make_counts(pre=1, prep=1, decodes=8, validations=0, peak=1000, total=1004),
                8,
            )
        with self.assertRaises(AssertionError):
            b6.verify_phase_counts_contract(
                b6.MODE_BY_NAME["b3_streaming"],
                make_counts(pre=1, prep=1, decodes=8, validations=0, peak=1004, total=1004),
                8,
            )


if __name__ == "__main__":
    unittest.main()
