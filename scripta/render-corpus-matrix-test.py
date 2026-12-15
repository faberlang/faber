#!/usr/bin/env python3
"""Fixture test for the corpus disclosure-matrix renderer (run by
check-static-gates).

Pins the renderer's contract on small fixture logs: columns headed by each
log's summary target, cells with compact passed/refused/
not-applicable/failed counts, failed cells linking a per-subject detail
block whose lines carry case id, phase, reason tag and the bare `findings:`
hint, deterministic output, and refusal (not silence) on a log with no
summary, a malformed line, or a duplicate target column.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTA = Path(__file__).resolve().parent
RENDERER = SCRIPTA / "render-corpus-matrix.py"
STATIC_GATES = SCRIPTA / "check-static-gates"


def write_log(directory: Path, name: str, rows: list[dict], summary: dict) -> Path:
    path = directory / name
    lines = [json.dumps(row) for row in rows]
    lines.append(json.dumps(summary))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def case(case_id: str, status: str, **extra: object) -> dict:
    row: dict[str, object] = {
        "schema": 1,
        "type": "case",
        "case": case_id,
        "target": "x",
        "status": status,
    }
    row.update(extra)
    return row


def summary(target: str, **counts: int) -> dict:
    row: dict[str, object] = {
        "schema": 1,
        "type": "summary",
        "target": target,
        "cases": sum(counts.values()),
        "status": "fail" if counts.get("failed") else "pass",
    }
    renamed = {
        "passed": counts.get("passed", 0),
        "refused": counts.get("refused", 0),
        "not_applicable": counts.get("not_applicable", 0),
        "failed": counts.get("failed", 0),
    }
    row.update(renamed)
    return row


class FixtureLogs(unittest.TestCase):
    """Two small logs: the shapes the renderer must disclose honestly."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.runner = write_log(
            root,
            "runner.jsonl",
            [
                case("alpha/a-passes", "pass"),
                case("alpha/b-rejects", "refused"),
                case("beta/c-fails", "fail", reason="exit mismatch: expected exit code 0, got 1"),
                case("beta/d-passes", "pass"),
            ],
            summary("runner", passed=2, rejected=1, failed=1),
        )
        cls.clif = write_log(
            root,
            "clif-jit.jsonl",
            [
                case("alpha/a-passes", "pass"),
                case("beta/c-fails", "refused"),
                case("beta/d-passes", "pass"),
                case(
                    "gamma/e-fails",
                    "fail",
                    phase="run",
                    reason="known failure diagnostic changed",
                ),
            ],
            summary("clif-jit", passed=2, expected_failures=1, failed=1),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def render(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(RENDERER), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def rendered(self, *logs: Path) -> str:
        result = self.render(*[str(path) for path in logs])
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout


class DisclosureMatrix(FixtureLogs):
    def test_stage_one_wired_like_render_matrices(self):
        commands = [
            line.strip().removeprefix("gate ")  # check-static-gates runs each gate as `gate <command>`
            for line in STATIC_GATES.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        ]
        self.assertIn("python3 scripta/render-corpus-matrix-test.py", commands)

    def test_columns_headed_by_summary_targets(self):
        table = self.rendered(self.runner, self.clif)
        self.assertIn("| subject | `runner` | `clif-jit` |", table)

    def test_cells_carry_compact_counts(self):
        table = self.rendered(self.runner, self.clif)
        self.assertIn("| `alpha` | 1p 1r | 1p |", table)
        self.assertIn("| `beta` | 1p [1f](#beta) | 1p 1r |", table)
        self.assertIn("| `gamma` | — | [1f](#gamma) |", table)

    def test_totals_row_sums_each_log(self):
        table = self.rendered(self.runner, self.clif)
        self.assertIn(
            "| **total** | **2p 1r [1f](#failed-cases)** | "
            "**2p 1r [1f](#failed-cases)** |",
            table,
        )

    def test_failed_detail_lists_id_phase_reason_and_findings_hint(self):
        table = self.rendered(self.runner, self.clif)
        self.assertIn("### beta", table)
        self.assertIn(
            "- `runner` · `beta/c-fails` · phase - · "
            "exit mismatch: expected exit code 0, got 1 · findings:",
            table,
        )
        self.assertIn(
            "- `clif-jit` · `gamma/e-fails` · phase run · "
            "known failure diagnostic changed · findings:",
            table,
        )
        self.assertNotIn("alpha/", table.split("## Failed cases", 1)[1])

    def test_subjects_sorted_and_column_order_follows_arguments(self):
        forward = self.rendered(self.runner, self.clif)
        backward = self.rendered(self.clif, self.runner)
        matrix = forward.split("## Matrix", 1)[1].split("## Failed cases", 1)[0]
        subjects = [
            line.split("|")[1].strip()
            for line in matrix.splitlines()
            if line.startswith("| `")
        ]
        self.assertEqual(subjects, sorted(subjects))
        self.assertIn("| subject | `clif-jit` | `runner` |", backward)

    def test_deterministic_output(self):
        first = self.rendered(self.runner, self.clif)
        second = self.rendered(self.runner, self.clif)
        self.assertEqual(first, second)

    def test_out_flag_writes_the_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "matrix.md"
            result = self.render(
                str(self.runner), str(self.clif), "--out", str(out)
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            text = out.read_text(encoding="utf-8")
            self.assertIn("# Corpus disclosure matrix", text)
            self.assertEqual(result.stdout, "")

    def test_log_without_summary_is_refused_by_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated.jsonl"
            path.write_text(
                json.dumps(case("alpha/a-passes", "pass")) + "\n",
                encoding="utf-8",
            )
            result = self.render(str(path))
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"{path}: no summary object", result.stderr)

    def test_malformed_line_is_refused_with_file_and_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.jsonl"
            path.write_text(
                json.dumps(case("alpha/a-passes", "pass"))
                + "\n{not json}\n",
                encoding="utf-8",
            )
            result = self.render(str(path))
            self.assertEqual(result.returncode, 1)
            self.assertIn(f"{path}:2: not JSON", result.stderr)

    def test_duplicate_target_column_is_refused(self):
        result = self.render(str(self.runner), str(self.runner))
        self.assertEqual(result.returncode, 1)
        self.assertIn("target `runner` appears twice", result.stderr)

    def test_summary_disagreeing_with_rows_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_log(
                Path(tmp),
                "drift.jsonl",
                [case("alpha/a-passes", "pass")],
                summary("runner", passed=7),
            )
            result = self.render(str(path))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(
                "summary disagrees with its rows (pass: rows 1 vs summary 7)",
                result.stderr,
            )
            self.assertIn("| `alpha` | 1p |", result.stdout)

    def test_no_logs_prints_usage(self):
        result = self.render()
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage: python3 scripta/render-corpus-matrix.py", result.stderr)


if __name__ == "__main__":
    unittest.main()
