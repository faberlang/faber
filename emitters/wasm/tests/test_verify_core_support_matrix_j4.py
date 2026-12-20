#!/usr/bin/env python3
"""Unit tests for `verify_core_support_matrix_j4.py` pure helpers and invariant checks."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_core_support_matrix_j4 as j4  # noqa: E402


def _base_phase_counts(
    *,
    enabled: bool = True,
    exact_hits: int = 0,
    exact_misses: int = 1,
    analyzed: int = 0,
    skipped: int = 0,
    reloaded: int = 0,
    fallbacks: int = 0,
    decodes: int = 0,
    encoded: int = 0,
    reused: int = 0,
    published: int = 0,
    blobs_written: int = 0,
    last_miss: str | None = None,
    doc_writes: int = 8,
) -> dict:
    return {
        "preflight": {
            "analyses": 1 if (analyzed or skipped or reloaded) else 0,
            "modules_analyzed": analyzed,
            "modules_skipped_frontend": skipped,
            "modules_reloaded_lazy": reloaded,
            "lazy_reload_fallbacks": fallbacks,
        },
        "prepare": {
            "analyses": 0,
            "modules_analyzed": 0,
            "hir_snapshots_encoded": encoded,
            "hir_provider_snapshots_encoded": 0,
        },
        "decodes": {
            "hir_document_decodes": decodes,
            "hir_artifact_validations": 0,
        },
        "transport": {
            "document_writes": doc_writes,
            "manifest_writes": 1,
            "transport_bytes_written": 2048,
            "persisted_writes": 1,
        },
        "plugin": {"launches": 1},
        "ir_cache": {
            "enabled": enabled,
            "exact_hits": exact_hits,
            "exact_misses": exact_misses,
            "generations_published": published,
            "blobs_written": blobs_written,
            "blobs_deduped": 0,
            "blobs_replaced_corrupt": 0,
            "transport_modules_reused": reused,
            "last_miss_reason": last_miss,
        },
    }


def _store_delta(*, total_after: int = 1000, added: int = 0, rewritten: int = 0, pins: int = 0, head_changed: bool = False) -> dict:
    return {
        "blobs_before": 9,
        "blobs_after": 9 + added,
        "blobs_added": added,
        "blobs_removed": 0,
        "blobs_modified_or_rewritten": rewritten,
        "blob_bytes_added": 0,
        "blob_bytes_rewritten": 0,
        "pins_after": pins,
        "head_changed": head_changed,
        "store_total_bytes_after": total_after,
    }


class TestSourceImmutability(unittest.TestCase):
    def test_unchanged_and_modified_sources_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = pathlib.Path(tmp) / "pkg"
            (pkg / "src").mkdir(parents=True)
            (pkg / "target").mkdir(parents=True)
            src = pkg / "src" / "main.fab"
            src.write_text("main {}\n", encoding="utf-8")
            # Files under target/ must be ignored.
            (pkg / "target" / "ignored.fab").write_text("main {}\n", encoding="utf-8")

            s1 = j4.snapshot_source_hashes([pkg])
            self.assertEqual(list(s1.keys()), ["pkg/src/main.fab"])

            ok, diffs = j4.verify_sources_unchanged(s1, j4.snapshot_source_hashes([pkg]))
            self.assertTrue(ok)
            self.assertEqual(diffs, [])

            src.write_text("main { }\n", encoding="utf-8")
            ok2, diffs2 = j4.verify_sources_unchanged(s1, j4.snapshot_source_hashes([pkg]))
            self.assertFalse(ok2)
            self.assertEqual(len(diffs2), 1)
            self.assertIn("modified: pkg/src/main.fab", diffs2[0])

            extra = pkg / "src" / "extra.fab"
            extra.write_text("fn f() → int { return 1 }\n", encoding="utf-8")
            ok3, diffs3 = j4.verify_sources_unchanged(s1, j4.snapshot_source_hashes([pkg]))
            self.assertFalse(ok3)
            self.assertTrue(any("added: pkg/src/extra.fab" in d for d in diffs3))


class TestScenarioInvariants(unittest.TestCase):
    def test_clean_cold_warm_bypass(self) -> None:
        clean = j4.evaluate_scenario_invariants(
            "clean",
            _base_phase_counts(enabled=False, analyzed=8, exact_misses=0),
            _store_delta(total_after=0),
            expected_modules=8,
            expected_wasm_sha256="aaa",
            actual_wasm_sha256="aaa",
            returncode=0,
        )
        self.assertTrue(all(clean.values()), clean)

        cold = j4.evaluate_scenario_invariants(
            "cold",
            _base_phase_counts(enabled=True, analyzed=8, encoded=8, published=1),
            _store_delta(total_after=5000, added=9),
            expected_modules=8,
            expected_wasm_sha256="aaa",
            actual_wasm_sha256="aaa",
            returncode=0,
        )
        self.assertTrue(all(cold.values()), cold)

        warm = j4.evaluate_scenario_invariants(
            "warm_noop",
            _base_phase_counts(enabled=True, exact_hits=1, exact_misses=0),
            _store_delta(total_after=5000),
            expected_modules=8,
            expected_wasm_sha256="aaa",
            actual_wasm_sha256="aaa",
            returncode=0,
        )
        self.assertTrue(all(warm.values()), warm)

        bypass = j4.evaluate_scenario_invariants(
            "bypass",
            _base_phase_counts(enabled=False, analyzed=8, last_miss="bypassed"),
            _store_delta(total_after=5000),
            expected_modules=8,
            expected_wasm_sha256="aaa",
            actual_wasm_sha256="aaa",
            returncode=0,
        )
        self.assertTrue(all(bypass.values()), bypass)

    def test_f2_leaf_and_f6_mid_and_root_edits(self) -> None:
        leaf = j4.evaluate_scenario_invariants(
            "leaf_body_edit",
            _base_phase_counts(analyzed=1, skipped=7, reloaded=0, decodes=0, encoded=1, reused=7),
            _store_delta(total_after=5200, added=2),
            expected_modules=8,
            expected_wasm_sha256="bbb",
            actual_wasm_sha256="bbb",
            returncode=0,
        )
        self.assertTrue(all(leaf.values()), leaf)

        mid = j4.evaluate_scenario_invariants(
            "mid_helper_edit",
            _base_phase_counts(analyzed=1, skipped=6, reloaded=1, decodes=1, encoded=1, reused=7),
            _store_delta(total_after=5200, added=2),
            expected_modules=8,
            expected_wasm_sha256="ccc",
            actual_wasm_sha256="ccc",
            returncode=0,
        )
        self.assertTrue(all(mid.values()), mid)

        root = j4.evaluate_scenario_invariants(
            "root_edit",
            _base_phase_counts(analyzed=1, skipped=0, reloaded=7, decodes=7, encoded=1, reused=7),
            _store_delta(total_after=5200, added=2),
            expected_modules=8,
            expected_wasm_sha256="ddd",
            actual_wasm_sha256="ddd",
            returncode=0,
        )
        self.assertTrue(all(root.values()), root)

    def test_catches_unexpected_reload_or_source_mutation(self) -> None:
        bad_leaf = j4.evaluate_scenario_invariants(
            "leaf_body_edit",
            _base_phase_counts(analyzed=1, skipped=6, reloaded=1, decodes=1, encoded=1, reused=7),
            _store_delta(total_after=5200, pins=1),
            expected_modules=8,
            expected_wasm_sha256="bbb",
            actual_wasm_sha256="mismatch",
            returncode=0,
            sources_unchanged=False,
        )
        self.assertFalse(bad_leaf["skipped_rest"])
        self.assertFalse(bad_leaf["zero_lazy_reloads"])
        self.assertFalse(bad_leaf["zero_hir_decodes"])
        self.assertFalse(bad_leaf["zero_lingering_pins"])
        self.assertFalse(bad_leaf["wasm_sha256_matches_clean"])
        self.assertFalse(bad_leaf["sources_unchanged"])

    def test_interface_and_external_fallback_checks(self) -> None:
        sig = j4.evaluate_scenario_invariants(
            "interface_signature_edit",
            _base_phase_counts(analyzed=8, skipped=0, reloaded=0),
            _store_delta(total_after=5000),
            expected_modules=8,
            expected_wasm_sha256=None,
            actual_wasm_sha256=None,
            returncode=65,
            expected_returncode=65,
        )
        self.assertTrue(all(sig.values()), sig)

        ext = j4.evaluate_scenario_invariants(
            "external_edit",
            _base_phase_counts(analyzed=8, skipped=0, reloaded=0, encoded=4, reused=4),
            _store_delta(total_after=6000, added=5),
            expected_modules=8,
            expected_wasm_sha256="eee",
            actual_wasm_sha256="eee",
            returncode=0,
        )
        self.assertTrue(all(ext.values()), ext)


class TestSummaryAndMarkdownFormatting(unittest.TestCase):
    def test_summarize_and_format_markdown(self) -> None:
        run_a = {
            "metrics": {
                "elapsed_s": 0.4,
                "concurrent_peak_rss_bytes": 100 * 1024 * 1024,
                "concurrent_peak_parent_rss_bytes": 60 * 1024 * 1024,
                "concurrent_peak_child_rss_bytes": 40 * 1024 * 1024,
                "swap_delta_mib": 0.0,
                "returncode": 0,
            },
            "store_delta": {"store_total_bytes_after": 4096},
            "wasm_bytes": 1024,
            "wasm_sha256": "deadbeef1234",
            "invariants": {"ok": True},
            "runtime_verified": True,
            "phase_counts": _base_phase_counts(analyzed=1, skipped=7, encoded=1, reused=7),
        }
        summary = j4.summarize_scenario_runs("leaf_body_edit", [run_a])
        self.assertTrue(summary["all_invariants_passed"])
        self.assertAlmostEqual(summary["concurrent_peak_rss_mib"]["median"], 100.0, places=3)

        report = {
            "git": {"commit": "abcdef012345", "dirty": False},
            "tools": {
                "faber_version": "faber 1.40.0",
                "faber_sha256_short": "111111111111",
                "plugin_sha256_short": "222222222222",
                "host_hir_schema": 169,
            },
            "host": {"os": "Darwin 27.2.0", "arch": "arm64", "cpu": "Apple M5 Max", "ram_gib": 128.0},
            "passed": True,
            "command_probes": [
                {
                    "case": "build_wasm_pkg_opt_in",
                    "command": "build",
                    "mode": "wasm package",
                    "support": "Supported",
                    "cache_hit": True,
                    "store_created": True,
                    "returncode": 0,
                    "sources_unchanged": True,
                    "detail": "ok",
                }
            ],
            "incremental_matrix": [
                {
                    "label": "m8-x2-b16",
                    "expected_modules": 8,
                    "repeats": 1,
                    "summary": {"leaf_body_edit": summary},
                }
            ],
            "real_packages": [],
            "feature_fixtures": [],
        }
        md = j4.format_markdown_summary(report)
        self.assertIn("build_wasm_pkg_opt_in", md)
        self.assertIn("leaf_body_edit", md)
        self.assertIn("4,096", md)


if __name__ == "__main__":
    unittest.main()
