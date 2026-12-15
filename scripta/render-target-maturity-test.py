#!/usr/bin/env python3
"""Regression coverage for the target-maturity comparison oracle."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("render-target-maturity.py")
SPEC = importlib.util.spec_from_file_location("render_target_maturity", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
maturity = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = maturity
SPEC.loader.exec_module(maturity)


def main() -> int:
    program = Path("sample.fab")
    calls = []

    def fake_run(argv, cwd, timeout=60):
        calls.append(list(argv))
        if "emit" in argv:
            return 0, b"generated source"
        return 0, b"output"

    with tempfile.TemporaryDirectory(prefix="maturity-oracle-test-") as temp:
        with mock.patch.object(maturity, "_run", side_effect=fake_run):
            assert maturity.measure_one(
                Path("/tools/faber"), "haskell", program, Path(temp) / "work")

    oracle_args = ("run", "--device", "interpreter")
    expected_argv = ["/tools/faber", *oracle_args, str(program)]
    assert calls[-1] == expected_argv, f"oracle invocation was {calls[-1]!r}"

    with (
        mock.patch.object(maturity, "lane_counts", return_value={
            "passed": 1, "total": 1, "cases": 1, "refused": 0, "library": 0,
        }),
        mock.patch.object(maturity, "measured", side_effect=lambda _results, target: {
            "emit": 1, "programs": 1, "match": 1,
        }),
    ):
        table = maturity.render(Path("unused"))

    command = "`faber " + " ".join(oracle_args) + "`"
    oracle_rows = [line for line in table.splitlines() if "the oracle" in line]
    assert len(oracle_rows) == 1 and command in oracle_rows[0], oracle_rows
    print("oracle route: invocation and rendered table row agree")

    # The reference lane is `faber corpus --target interpreter`: its log is
    # corpus-interpreter.jsonl and the comparison set is read from it.
    assert "interpreter" in maturity.LANES and "runner" not in maturity.LANES
    with tempfile.TemporaryDirectory(prefix="maturity-lane-test-") as temp:
        results = Path(temp)
        case = maturity.ROOT / "corpus" / "reference" / "sample" / "main.fab"
        record = {"type": "case", "status": "pass", "case": str(case.relative_to(maturity.ROOT))}
        (results / "corpus-interpreter.jsonl").write_text(
            json.dumps(record) + "\n")
        with mock.patch.object(Path, "is_file", return_value=True):
            programs = maturity.runner_passing_programs(results)
        assert programs == [case], programs
    print("interpreter lane: comparison set reads corpus-interpreter.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
