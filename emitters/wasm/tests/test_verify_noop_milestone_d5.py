#!/usr/bin/env python3
"""Unit tests for `verify_noop_milestone_d5.py` pure helpers and invariant checks."""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_noop_milestone_d5 as d5  # noqa: E402


def _good_phase_counts(expected_modules: int = 8) -> dict:
    return {
        "preflight": {"analyses": 0, "modules_analyzed": 0},
        "prepare": {
            "analyses": 0,
            "modules_analyzed": 0,
            "hir_snapshots_encoded": 0,
            "hir_provider_snapshots_encoded": 0,
        },
        "decodes": {
            "hir_document_decodes": 0,
            "hir_artifact_validations": 0,
        },
        "transport": {
            "document_writes": expected_modules,
            "manifest_writes": 1,
            "transport_bytes_written": 4096,
            "persisted_writes": 1,
        },
        "plugin": {"launches": 1},
        "ir_cache": {
            "enabled": True,
            "exact_hits": 1,
            "exact_misses": 0,
            "generations_published": 0,
            "blobs_written": 0,
            "blobs_deduped": 0,
            "blobs_replaced_corrupt": 0,
        },
    }


def _good_store_delta() -> dict:
    return {
        "blobs_before": 9,
        "blobs_after": 9,
        "blobs_added": 0,
        "blobs_removed": 0,
        "blobs_modified_or_rewritten": 0,
        "blob_bytes_added": 0,
        "blob_bytes_rewritten": 0,
        "pins_after": 0,
        "head_changed": False,
        "store_total_bytes_after": 12345,
    }


class TestSnapshotAndDiff(unittest.TestCase):
    def test_missing_store_snapshot_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = d5.snapshot_cache_store(pathlib.Path(tmp))
            self.assertFalse(snap.exists)
            self.assertEqual(snap.blobs, {})
            self.assertEqual(snap.total_bytes, 0)
            self.assertFalse(snap.head_present)
            self.assertIsNone(snap.head_sha256)

    def test_identical_store_reports_zero_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = pathlib.Path(tmp)
            blob = pkg / d5.CACHE_REL_ROOT / "blobs" / "aa" / "deadbeef.sexp"
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"(module-hir)")
            head = pkg / d5.CACHE_REL_ROOT / "head.json"
            head.write_text('{"schema_version":1}', encoding="utf-8")

            s1 = d5.snapshot_cache_store(pkg)
            s2 = d5.snapshot_cache_store(pkg)
            delta = d5.diff_store_snapshots(s1, s2)
            self.assertEqual(delta["blobs_added"], 0)
            self.assertEqual(delta["blobs_removed"], 0)
            self.assertEqual(delta["blobs_modified_or_rewritten"], 0)
            self.assertEqual(delta["blob_bytes_added"], 0)
            self.assertEqual(delta["blob_bytes_rewritten"], 0)
            self.assertFalse(delta["head_changed"])

    def test_detects_added_and_same_content_rewritten_blob(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = pathlib.Path(tmp)
            b1 = pkg / d5.CACHE_REL_ROOT / "blobs" / "aa" / "one.sexp"
            b1.parent.mkdir(parents=True)
            b1.write_bytes(b"hello")
            s1 = d5.snapshot_cache_store(pkg)

            # Rewrite identical bytes with a different mtime_ns.
            st = b1.stat()
            b1.write_bytes(b"hello")
            os.utime(b1, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
            b2 = pkg / d5.CACHE_REL_ROOT / "blobs" / "bb" / "two.sexp"
            b2.parent.mkdir(parents=True)
            b2.write_bytes(b"world!")
            s2 = d5.snapshot_cache_store(pkg)

            delta = d5.diff_store_snapshots(s1, s2)
            self.assertEqual(delta["blobs_added"], 1)
            self.assertEqual(delta["blob_bytes_added"], 6)
            self.assertEqual(delta["blobs_modified_or_rewritten"], 1)
            self.assertEqual(delta["blob_bytes_rewritten"], 5)


class TestWarmNoopInvariants(unittest.TestCase):
    def test_passing_warm_noop(self) -> None:
        checks = d5.evaluate_warm_noop_invariants(
            _good_phase_counts(8),
            _good_store_delta(),
            expected_modules=8,
            expected_wasm_sha256="abc",
            actual_wasm_sha256="abc",
        )
        self.assertTrue(all(checks.values()), checks)

    def test_catches_nonzero_analysis_encode_and_blob_writes(self) -> None:
        pc = _good_phase_counts(8)
        pc["preflight"]["analyses"] = 1
        pc["prepare"]["hir_snapshots_encoded"] = 1
        pc["ir_cache"]["blobs_written"] = 1
        sd = _good_store_delta()
        sd["blobs_modified_or_rewritten"] = 1
        sd["pins_after"] = 1
        pc["transport"]["document_writes"] = 0

        checks = d5.evaluate_warm_noop_invariants(
            pc,
            sd,
            expected_modules=8,
            expected_wasm_sha256="abc",
            actual_wasm_sha256="def",
        )
        self.assertFalse(checks["zero_preflight_analyses"])
        self.assertFalse(checks["zero_hir_encodes"])
        self.assertFalse(checks["zero_cache_blobs_written_counter"])
        self.assertFalse(checks["zero_cache_blobs_rewritten_disk"])
        self.assertFalse(checks["zero_lingering_pins"])
        self.assertFalse(checks["transport_staging_counted_separately"])
        self.assertFalse(checks["wasm_sha256_matches_clean"])


class TestSanitizePaths(unittest.TestCase):
    def test_replaces_nested_paths(self) -> None:
        data = {
            "cmd": ["/secret/repo/bin/faber", "build"],
            "nested": [{"home": "/secret/home/.faber"}],
            "count": 4,
        }
        out = d5.sanitize_report_paths(
            data,
            [("/secret/repo", "<REPO>"), ("/secret/home", "<HOME>")],
        )
        self.assertEqual(out["cmd"][0], "<REPO>/bin/faber")
        self.assertEqual(out["nested"][0]["home"], "<HOME>/.faber")
        self.assertEqual(out["count"], 4)


if __name__ == "__main__":
    unittest.main()
