#!/usr/bin/env python3
"""Agreement evidence for the chemical-diffusion sim lane.

Produces the three pieces of agreement evidence the report needs:

1. baseline vs the independent binary64 acceptance reference
   (`corpus/acceptance/chemical-diffusion/reference/model.py`), every case,
   both shapes, at 40 and 1000 steps: max absolute deviation per species and
   count of violations of the frozen comparison tolerance
   `abs(actual - reference) <= 2e-5 + 2e-5 * abs(reference)`.
2. Faber routes vs the baseline: runs the program at the corpus-max
   configuration (`coupled 1000 0.1 medium`) on the rust-release route and
   the two interpreter routes, parses each CSV, and compares against the
   baseline numba f64 fields; also checks the Faber routes are byte-identical
   to each other.
3. smoke-oracle byte-exactness on every route: extracts the `+++ text stdout`
   section from `../smoke/src/main.fab` and diffs it against the stdout of
   the smoke run on the reference device, the cpu device, and the release
   rust smoke binary.

Never commits anything; prints evidence to stdout.

usage: agree.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parent
SIM = REFERENCE.parent
REPO = SIM.parents[2]
FABER = REPO / "target" / "debug" / "faber"
ACCEPTANCE = REPO / "corpus" / "acceptance" / "chemical-diffusion" / "reference"
SMOKE = SIM / "smoke"
RUST_RELEASE = SIM / "target" / "release" / "chemical-diffusion"
RUST_RELEASE_SMOKE = SMOKE / "target" / "release" / "chemical-diffusion-smoke"

TOL_ABS = 2e-5
TOL_REL = 2e-5


def contract_violations(actual: np.ndarray, reference: np.ndarray) -> int:
    return int((np.abs(actual - reference) > (TOL_ABS + TOL_REL * np.abs(reference))).sum())


def check_baseline_vs_reference() -> None:
    sys.path.insert(0, str(ACCEPTANCE))
    sys.path.insert(0, str(REFERENCE))
    import model  # the independent binary64 acceptance reference
    import chem_baseline as cb

    print("== baseline (numba f64) vs acceptance binary64 reference ==")
    worst_u = worst_v = 0.0
    total_violations = 0
    for case in ("coupled", "diffusion", "equilibrium", "reaction"):
        for rows, cols in ((17, 19), (33, 35)):
            for steps in (40, 1000):
                ru, rv = model.simulate(case=case, rows=rows, cols=cols, steps=steps, dt=0.1)
                bu, bv = cb.simulator("numba")(case, rows, cols, steps, 0.1, np.float64)
                du = float(np.max(np.abs(np.asarray(bu).ravel() - np.asarray(ru))))
                dv = float(np.max(np.abs(np.asarray(bv).ravel() - np.asarray(rv))))
                violations = contract_violations(np.asarray(bu).ravel(), np.asarray(ru)) + contract_violations(
                    np.asarray(bv).ravel(), np.asarray(rv)
                )
                total_violations += violations
                worst_u, worst_v = max(worst_u, du), max(worst_v, dv)
                if du > 1e-10 or dv > 1e-10 or violations:
                    print("  %-12s %2dx%-2d %4d steps  max|du|=%.3e max|dv|=%.3e violations=%d" % (case, rows, cols, steps, du, dv, violations))
    print(
        "  worst max|du|=%.3e worst max|dv|=%.3e over 16 configs; contract-tolerance violations: %d"
        % (worst_u, worst_v, total_violations)
    )


def parse_fab_csv(path: Path) -> tuple:
    u, v = [], []
    with path.open() as fh:
        next(fh)
        for line in fh:
            parts = line.strip().split(",")
            u.append(float(parts[3]))
            v.append(float(parts[4]))
    return np.array(u), np.array(v)


def check_faber_vs_baseline() -> None:
    sys.path.insert(0, str(REFERENCE))
    import chem_baseline as cb

    print("== Faber routes vs baseline (numba f64), coupled 1000 0.1 medium ==")
    baseline = cb.simulator("numba")("coupled", 33, 35, 1000, 0.1, np.float64)
    bu = np.asarray(baseline[0]).ravel()
    bv = np.asarray(baseline[1]).ravel()

    argv_tail = ["coupled", "1000", "0.1", "medium"]
    routes = {
        "rust-release": [str(RUST_RELEASE), *argv_tail],
        "runner-cpu-4": [str(FABER), "run", "--device", "cpu", "--threads", "4", str(SIM), "--", *argv_tail],
        "runner-reference": [str(FABER), "run", "--device", "interpreter", str(SIM), "--", *argv_tail],
    }
    outputs = {}
    for label, argv in routes.items():
        proc = subprocess.run(argv, cwd=REPO, capture_output=True, text=True, check=True)
        outputs[label] = proc.stdout
        csv = REPO / (".agree-tmp-%s.csv" % label)
        csv.write_text(proc.stdout)
        fu, fv = parse_fab_csv(csv)
        du = float(np.max(np.abs(fu - bu)))
        dv = float(np.max(np.abs(fv - bv)))
        violations = contract_violations(fu, bu) + contract_violations(fv, bv)
        csv.unlink()
        print(
            "  %-18s max|du|=%.3e max|dv|=%.3e contract-tolerance violations: %d"
            % (label, du, dv, violations)
        )
    labels = list(outputs)
    byte_identical = all(outputs[labels[0]] == outputs[label] for label in labels[1:])
    print("  Faber routes byte-identical to each other (full CSV): %s" % byte_identical)


def smoke_oracle() -> str:
    text = (SMOKE / "src" / "main.fab").read_text(encoding="utf-8")
    match = re.search(r"\+\+\+ text stdout\n(.*?)(?=^\+\+\+|\Z)", text, re.MULTILINE | re.DOTALL)
    return match.group(1).rstrip("\n")


def check_smoke_oracle_bytes() -> None:
    print("== smoke +++ text stdout oracle, byte-exact per route ==")
    oracle = smoke_oracle()
    routes = {
        "runner-reference": [str(FABER), "run", "--device", "interpreter", str(SMOKE)],
        "runner-cpu-2": [str(FABER), "run", "--device", "cpu", "--threads", "2", str(SMOKE)],
        "rust-release": [str(RUST_RELEASE_SMOKE)],
    }
    for label, argv in routes.items():
        proc = subprocess.run(argv, cwd=REPO, capture_output=True, text=True, check=True)
        stdout = proc.stdout.rstrip("\n")
        print("  %-18s byte-exact: %s" % (label, stdout == oracle))


def main() -> int:
    check_baseline_vs_reference()
    check_faber_vs_baseline()
    check_smoke_oracle_bytes()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
