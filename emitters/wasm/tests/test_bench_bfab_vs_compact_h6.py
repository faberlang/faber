#!/usr/bin/env python3
"""Unit tests for the H6 BFAB v1 vs compact text decision harness (`bench_bfab_vs_compact_h6.py`)."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_bfab_vs_compact_h6 as h6  # noqa: E402


class BenchBfabVsCompactH6Test(unittest.TestCase):
    def test_interleaved_schedule_alternates_start_order(self) -> None:
        sched = h6.interleaved_schedule(list(h6.MODES), 4)
        self.assertEqual(len(sched), 8)
        starts = [sched[r * 2][1].name for r in range(4)]
        self.assertEqual(starts, ["compact", "bfab_v1", "compact", "bfab_v1"])
        for rep in range(4):
            names = {m.name for r, m in sched if r == rep}
            self.assertEqual(names, {"compact", "bfab_v1"})

    def test_interleaved_schedule_rejects_invalid_args(self) -> None:
        with self.assertRaises(ValueError):
            h6.interleaved_schedule(list(h6.MODES), 0)
        with self.assertRaises(ValueError):
            h6.interleaved_schedule([], 2)

    def test_validate_capabilities_enforces_required_flags(self) -> None:
        good = {
            "package_omit_local_providers": True,
            "package_compact_hir": True,
            "package_bfab_versions": [1],
            "schema_versions": {"hir": 169},
        }
        h6.validate_capabilities(good)

        for key in ("package_omit_local_providers", "package_compact_hir"):
            bad = dict(good)
            bad[key] = False
            with self.assertRaises(RuntimeError):
                h6.validate_capabilities(bad)

        bad_bfab = dict(good, package_bfab_versions=[2])
        with self.assertRaises(RuntimeError):
            h6.validate_capabilities(bad_bfab)

        bad_schema = dict(good, schema_versions={})
        with self.assertRaises(RuntimeError):
            h6.validate_capabilities(bad_schema)

    def test_make_mode_env_toggles_bfab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp) / "home"
            pc = pathlib.Path(tmp) / "pc.json"

            env_c = h6.make_mode_env(home, h6.MODE_BY_NAME["compact"], pc)
            self.assertEqual(env_c["HOME"], str(home))
            self.assertNotIn(h6.EXPERIMENTAL_BFAB_ENV, env_c)
            self.assertEqual(env_c[h6.PHASE_COUNTS_ENV], str(pc))

            env_b = h6.make_mode_env(home, h6.MODE_BY_NAME["bfab_v1"], pc)
            self.assertEqual(env_b[h6.EXPERIMENTAL_BFAB_ENV], "1")

    def test_verify_transport_encoding_accepts_valid_and_rejects_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cdir = root / "compact"
            cdir.mkdir()
            (cdir / "module-0.fab").write_text("+++ sexp hir\n(artifact)\n", encoding="utf-8")
            (cdir / "package.json").write_text(
                json.dumps({"version": 1, "entry": "main.fab", "modules": [{"source": "main.fab", "document": "module-0.fab"}]}),
                encoding="utf-8",
            )
            cinfo = h6.verify_transport_encoding(cdir, h6.MODE_BY_NAME["compact"])
            self.assertEqual(cinfo["hir_encoding"], "text")
            self.assertEqual(cinfo["document_count"], 1)
            with self.assertRaises(AssertionError):
                h6.verify_transport_encoding(cdir, h6.MODE_BY_NAME["bfab_v1"])

            bdir = root / "bfab"
            bdir.mkdir()
            (bdir / "module-0.bfab").write_bytes(b"BFAB\x01\x00\x00\x00")
            (bdir / "package.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "hir_encoding": "bfab",
                        "hir_bfab_version": 1,
                        "entry": "main.fab",
                        "modules": [{"source": "main.fab", "document": "module-0.bfab"}],
                    }
                ),
                encoding="utf-8",
            )
            binfo = h6.verify_transport_encoding(bdir, h6.MODE_BY_NAME["bfab_v1"])
            self.assertEqual(binfo["hir_encoding"], "bfab")
            self.assertEqual(binfo["hir_bfab_version"], 1)
            with self.assertRaises(AssertionError):
                h6.verify_transport_encoding(bdir, h6.MODE_BY_NAME["compact"])

    def test_verify_cold_phase_counts(self) -> None:
        good = {
            "preflight": {"analyses": 1},
            "prepare": {"analyses": 0, "hir_snapshots_encoded": 8},
            "decodes": {"hir_document_decodes": 0},
            "plugin": {"capability_probes": 1, "launches": 1},
        }
        h6.verify_cold_phase_counts(h6.MODE_BY_NAME["compact"], good, 8)
        h6.verify_cold_phase_counts(h6.MODE_BY_NAME["bfab_v1"], good, 8)

        bad = dict(good, prepare={"analyses": 1, "hir_snapshots_encoded": 8})
        with self.assertRaises(AssertionError):
            h6.verify_cold_phase_counts(h6.MODE_BY_NAME["bfab_v1"], bad, 8)

    def test_evaluate_decision_rejects_unverified_or_enabled_cold_cache(self) -> None:
        for report in ({}, {"cold_ir_cache_mode": "enabled"}, {"cold_ir_cache_mode": None}):
            with self.subTest(report=report), self.assertRaisesRegex(ValueError, "IR cache disabled"):
                h6.evaluate_decision(report)

    def test_evaluate_decision_ship_revise_stop(self) -> None:
        def mk_report(wall_ratio: float, rss_ratio: float, size_ratio: float, parity: bool = True) -> dict:
            return {
                "cold_ir_cache_mode": "disabled",
                "targets": [
                    {
                        "name": "m80-x5-b535",
                        "modules": 80,
                        "ratios": {
                            "e2e_wall_bfab_to_compact": wall_ratio,
                            "e2e_conc_rss_bfab_to_compact": rss_ratio,
                            "transport_bfab_to_compact": size_ratio,
                        },
                        "parity": {
                            "all_modes_byte_identical": parity,
                            "runtime_all_ok": parity,
                        },
                    }
                ]
            }

        ship = h6.evaluate_decision(mk_report(0.85, 1.02, 0.33))
        self.assertEqual(ship["verdict"], "SHIP")
        self.assertTrue(ship["wall_win"])
        self.assertFalse(ship["rss_reentry_ok"])
        self.assertIn("prerequisite", ship["h7_implication"])

        ship_rss = h6.evaluate_decision(mk_report(1.01, 0.88, 0.33))
        self.assertEqual(ship_rss["verdict"], "SHIP")
        self.assertFalse(ship_rss["wall_win"])
        self.assertTrue(ship_rss["rss_reentry_ok"])
        self.assertTrue(ship_rss["rss_win"])

        revise = h6.evaluate_decision(mk_report(1.35, 0.99, 0.33))
        self.assertEqual(revise["verdict"], "REVISE")
        self.assertFalse(revise["wall_win"])
        self.assertTrue(revise["rss_reentry_ok"])
        self.assertIn("NOT needed", revise["h7_implication"])
        self.assertIn("meets the O4 concurrent peak RSS bar", revise["reasons"][0])
        self.assertIn("does not beat compact text on end-to-end wall time", revise["reasons"][0])
        self.assertNotIn(
            "does not beat compact text on end-to-end wall time or concurrent peak RSS",
            revise["reasons"][0],
        )

        revise_rss = h6.evaluate_decision(mk_report(1.35, 1.05, 0.33))
        self.assertEqual(revise_rss["verdict"], "REVISE")
        self.assertFalse(revise_rss["rss_reentry_ok"])
        self.assertIn(
            "does not beat compact text on end-to-end wall time or concurrent peak RSS",
            revise_rss["reasons"][0],
        )

        stop_size = h6.evaluate_decision(mk_report(1.10, 1.05, 0.80))
        self.assertEqual(stop_size["verdict"], "STOP")
        self.assertFalse(stop_size["rss_reentry_ok"])

        stop_parity = h6.evaluate_decision(mk_report(0.70, 0.70, 0.30, parity=False))
        self.assertEqual(stop_parity["verdict"], "STOP")


if __name__ == "__main__":
    unittest.main()
