#!/usr/bin/env python3
"""Synthetic-log tests for the Norma/Rust proof; never invoke Cargo or Faber."""

from __future__ import annotations

import copy
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("prove-norma-rust")
LOADER = importlib.machinery.SourceFileLoader("prove_norma_rust", str(SCRIPT))
SPEC = importlib.util.spec_from_loader(LOADER.name, LOADER)
PROOF = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(PROOF)
IDS = {*PROOF.SORTED_MAP_CASES, "pure/example"}


def case_rows() -> list[dict]:
    return [{"type": "case", "target": "rust", "case": case_id,
             "status": "pass", "phase": "run", "exit": 0} for case_id in sorted(IDS)]


def complete_log(cases: list[dict]) -> list[dict]:
    summary = {"type": "summary", "target": "rust", "cases": len(cases),
               "status": "pass", "build": {"exit": 0, "finished": True,
                                            "timed_out": False, "unbuilt_cases": []}}
    summary.update({counter: sum(row["status"] == status for row in cases)
                    for status, counter in PROOF.COUNTERS.items()})
    if summary["failed"]:
        summary["status"] = "fail"
    return [*cases, summary]


class NormaRustProofTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.log = self.root / "rust.stdout"

    def verify(self, rows: list[dict]) -> tuple[dict, list[dict]]:
        self.log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return PROOF.verify_log(self.log, IDS)

    def test_complete_zero_failure_run_includes_both_sorted_maps(self) -> None:
        summary, cases = self.verify(complete_log(case_rows()))
        self.assertEqual(summary["failed"], 0)
        self.assertEqual({row["case"] for row in cases}, set(PROOF.SORTED_MAP_CASES))

    def test_filtered_run_is_not_a_complete_proof(self) -> None:
        with self.assertRaisesRegex(ValueError, "complete Norma suite"):
            self.verify(complete_log(case_rows()[:2]))

    def test_failure_elsewhere_in_norma_prevents_proof(self) -> None:
        cases = case_rows()
        cases[0]["status"] = "fail"
        with self.assertRaisesRegex(ValueError, "failed: 0"):
            self.verify(complete_log(cases))

    def test_sorted_maps_must_be_normal_run_passes(self) -> None:
        for field, value in (("status", "refused"), ("status", "not-applicable"),
                             ("status", "refused"), ("phase", "check"), ("exit", 1)):
            with self.subTest(field=field, value=value):
                cases = case_rows()
                row = next(row for row in cases if row["case"] == PROOF.SORTED_MAP_CASES[0])
                row[field] = value
                with self.assertRaisesRegex(ValueError, "build, run and match stdout"):
                    self.verify(complete_log(cases))

    def test_duplicate_unexpected_or_wrong_target_rows_are_rejected(self) -> None:
        rows = complete_log(case_rows())
        invalid = [rows[:-1] + [rows[0], rows[-1]]]
        wrong_id = copy.deepcopy(rows)
        wrong_id[0]["case"] = "norma/unexpected"
        invalid.append(wrong_id)
        wrong_target = copy.deepcopy(rows)
        wrong_target[0]["target"] = "runner"
        invalid.append(wrong_target)
        for log in invalid:
            with self.subTest(log=log), self.assertRaises(ValueError):
                self.verify(log)

    def test_missing_duplicate_nonfinal_or_inconsistent_summary_is_rejected(self) -> None:
        rows = complete_log(case_rows())
        invalid = [[], rows[:-1], [*rows, rows[-1]], [rows[-1], *rows[:-1]]]
        for field, value in (("cases", 0), ("passed", 0), ("failed", None), ("status", "fail")):
            changed = copy.deepcopy(rows)
            changed[-1][field] = value
            invalid.append(changed)
        for log in invalid:
            with self.subTest(log=log), self.assertRaises(ValueError):
                self.verify(log)

    def test_unsuccessful_corpus_build_is_rejected(self) -> None:
        for field, value in (("exit", 1), ("finished", False), ("timed_out", True),
                             ("unbuilt_cases", [PROOF.SORTED_MAP_CASES[0]])):
            rows = complete_log(case_rows())
            rows[-1]["build"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Rust build"):
                self.verify(rows)

    def test_malformed_json_is_not_ignored(self) -> None:
        self.log.write_text("not JSON\n")
        with self.assertRaises(ValueError):
            PROOF.verify_log(self.log, IDS)

    def test_live_inventory_retains_both_sorted_map_stdout_checks(self) -> None:
        self.assertTrue(set(PROOF.SORTED_MAP_CASES) <= PROOF.inventory(PROOF.ROOT))

    def test_inventory_rejects_weakened_sorted_map_expectations(self) -> None:
        suite = self.root / PROOF.SUITE
        entries = []
        for case_id in PROOF.SORTED_MAP_CASES:
            package = suite / case_id
            (package / "src").mkdir(parents=True)
            (package / "faber.toml").write_text('[package]\nname = "x"\n')
            entry = package / "src/main.fab"
            entry.write_text("+++ text stdout\nok\n\n+++ faber\nprint 1\n")
            entries.append(entry)
        self.assertEqual(PROOF.inventory(self.root), set(PROOF.SORTED_MAP_CASES))
        original = entries[0].read_text()
        for changed in ("+++ toml\n[case.expect]\ncheck_only = true\n\n" + original,
                        '+++ toml\n[case.targets.rust]\noutcome = "known-fail"\n\n' + original,
                        "print 1\n"):
            entries[0].write_text(changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                PROOF.inventory(self.root)

    def fake_run(self, root: Path, out: Path, argv: list[str], name: str) -> dict:
        (out / f"{name}.stdout").write_text(
            "".join(json.dumps(row) + "\n" for row in complete_log(case_rows()))
            if name == "rust" else "synthetic build log\n")
        (out / f"{name}.stderr").write_text("")
        return {"argv": argv, "exit": 0}

    def test_driver_records_revision_commands_and_log_hashes(self) -> None:
        out = self.root / "target" / "proof"
        with patch.object(PROOF, "snapshot", return_value="a" * 40), \
                patch.object(PROOF, "inventory", return_value=IDS), \
                patch.object(PROOF, "run_logged", side_effect=self.fake_run) as run:
            receipt = PROOF.prove(self.root, out)
        data = json.loads(receipt.read_text())
        self.assertEqual(data["revision"], "a" * 40)
        self.assertEqual(data["summary"]["failed"], 0)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(data["commands"][0]["argv"],
                         ["cargo", "build", "-p", "faber", "--target-dir", "target"])
        self.assertEqual(data["commands"][1]["argv"],
                         ["target/debug/faber", "corpus", "corpus/norma", "--target", "rust"])
        self.assertEqual(set(data["sha256"]),
                         {"build.stdout", "build.stderr", "rust.stdout", "rust.stderr"})
        self.assertEqual(data["sha256"]["rust.stdout"],
                         PROOF.hashlib.sha256((out / "rust.stdout").read_bytes()).hexdigest())

    def test_changed_revision_or_failed_command_cannot_write_receipt(self) -> None:
        for failed_command in (False, True):
            out = self.root / "target" / str(failed_command)
            with patch.object(PROOF, "snapshot", side_effect=["a" * 40, "b" * 40]), \
                    patch.object(PROOF, "inventory", return_value=IDS), \
                    patch.object(PROOF, "run_logged", side_effect=(
                        ValueError("build failed") if failed_command else self.fake_run)):
                with self.assertRaises(ValueError):
                    PROOF.prove(self.root, out)
            self.assertFalse((out / "proof.json").exists())

    def test_output_must_be_new_and_inside_target(self) -> None:
        with patch.object(PROOF, "snapshot", return_value="a" * 40), \
                patch.object(PROOF, "inventory", return_value=IDS), \
                patch.object(PROOF, "run_logged") as run:
            for out in (self.root / "proof", self.root / "target"):
                with self.subTest(out=out), self.assertRaises(ValueError):
                    PROOF.prove(self.root, out)
            out = self.root / "target" / "proof"
            out.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                PROOF.prove(self.root, out)
            run.assert_not_called()

    def test_dirty_checkout_is_rejected(self) -> None:
        with patch.object(PROOF.subprocess, "check_output", return_value=" M Cargo.toml\n"):
            with self.assertRaisesRegex(ValueError, "clean checkout"):
                PROOF.snapshot(self.root)


if __name__ == "__main__":
    unittest.main()
