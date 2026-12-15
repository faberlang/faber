#!/usr/bin/env python3
"""Fixture tests for the class-aware compatibility measurement diff.

The scratch regression probe deliberately flips one capable compatibility row
 to incapable. It must fail and name that exact row; capability growth is
recorded as additive drift rows, which the freshness gate fails by default
(recorded only under an explicit ``--accept``).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("compare-compat-json.py")


def load_comparator():
    spec = importlib.util.spec_from_file_location("compare_compat_json", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_compat(
    root: Path, *, capable: int = 1, analyzable: int = 1, target: str = "rust"
) -> Path:
    path = root / "compat" / f"{target}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "artifact": "faber-compat-measurement",
                "target": target,
                "lane": "hir",
                "generatedBy": "fixture",
                "summary": {"capable": capable, "analyzable": analyzable},
                "terms": [
                    {
                        "term": "stable",
                        "rule": "keyword",
                        "capable": capable,
                        "analyzable": analyzable,
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def write_conversion(root: Path, tier: str) -> Path:
    path = root / "conversio" / "rust.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {name: int(name == tier) for name in ("dedicated", "fallback", "rejected", "not-emitted")}
    path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "artifact": "faber-conversio-measurement",
                "target": "rust",
                "lane": "hir",
                "generatedBy": "fixture",
                "summary": summary,
                "cells": [{"src": "source", "tgt": "target", "tier": tier, "measured": True}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


class CompatMeasurementDiffTest(unittest.TestCase):
    def setUp(self) -> None:
        self.comparator = load_comparator()
        self.tmp = tempfile.TemporaryDirectory(prefix="compat-json-diff-")
        self.root = Path(self.tmp.name)
        self.baseline = self.root / "baseline"
        self.candidate = self.root / "candidate"
        write_compat(self.baseline)
        write_compat(self.candidate)
        write_conversion(self.baseline, "fallback")
        write_conversion(self.candidate, "fallback")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_identical_roots_are_clean(self) -> None:
        result = self.comparator.compare_roots(self.baseline, self.candidate)
        self.assertEqual(result.regressions, [])
        self.assertEqual(result.additions, [])

    def test_reference_count_growth_is_recorded_and_passes(self) -> None:
        write_compat(self.candidate, capable=2, analyzable=2)
        result = self.comparator.compare_roots(self.baseline, self.candidate)
        self.assertEqual(result.regressions, [])
        self.assertTrue(any("capable 1 -> 2" in row for row in result.additions))

    def test_scratch_probe_flips_capable_row_and_fails_closed(self) -> None:
        # Injected regression proof: the capable `stable` row becomes
        # incapable.  The detector must fail and identify this exact entry.
        write_compat(self.candidate, capable=0, analyzable=1)
        result = self.comparator.compare_roots(self.baseline, self.candidate)
        self.assertTrue(result.regressions)
        self.assertTrue(
            any(
                "compat/rust.json term=stable" in row and "capable 1 -> 0" in row
                for row in result.regressions
            ),
            result.regressions,
        )
        print("scratch regression probe: compat/rust.json term=stable capable 1 -> 0")

    def test_conversion_tier_growth_is_additive(self) -> None:
        write_conversion(self.candidate, "dedicated")
        result = self.comparator.compare_roots(self.baseline, self.candidate)
        self.assertEqual(result.regressions, [])
        self.assertTrue(
            any("conversio/rust.json cell=source->target tier fallback -> dedicated" in row
                for row in result.additions),
            result.additions,
        )

    def test_conversion_tier_regression_names_exact_cell(self) -> None:
        write_conversion(self.baseline, "dedicated")
        write_conversion(self.candidate, "rejected")
        result = self.comparator.compare_roots(self.baseline, self.candidate)
        self.assertTrue(
            any(
                "conversio/rust.json cell=source->target" in row
                and "tier dedicated -> rejected" in row
                for row in result.regressions
            ),
            result.regressions,
        )

    def test_only_compares_exactly_the_named_files(self) -> None:
        # A checkout that measures a subset of the columns has no candidate for
        # the others; naming the subset keeps them out of the comparison.
        write_compat(self.baseline, target="go")
        baseline = self.baseline / "compat"
        candidate = self.candidate / "compat"
        everything = self.comparator.compare_roots(baseline, candidate)
        self.assertEqual(everything.regressions, ["go.json: measurement artifact removed"])
        subset = self.comparator.compare_roots(baseline, candidate, {"rust"})
        self.assertEqual(subset.regressions, [])
        self.assertEqual(subset.additions, [])

    def test_only_still_fails_a_named_file_the_candidate_lacks(self) -> None:
        write_compat(self.baseline, target="go")
        result = self.comparator.compare_roots(
            self.baseline / "compat", self.candidate / "compat", {"rust", "go"}
        )
        self.assertEqual(result.regressions, ["go.json: measurement artifact removed"])

    def test_only_catches_a_regression_in_a_named_file(self) -> None:
        write_compat(self.candidate, capable=0, analyzable=1)
        result = self.comparator.compare_roots(
            self.baseline / "compat", self.candidate / "compat", {"rust"}
        )
        self.assertTrue(any("rust.json term=stable" in row for row in result.regressions))

    def test_cli_names_injected_regression(self) -> None:
        write_compat(self.candidate, capable=0, analyzable=1)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(self.baseline), str(self.candidate)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("compat/rust.json term=stable", result.stderr)
        self.assertIn("capable 1 -> 0", result.stderr)


if __name__ == "__main__":
    unittest.main()
