#!/usr/bin/env python3
"""Timing harness for the chemical-diffusion Python-family baseline.

Times the same sim process (initialize, `--steps` Lie-split steps, validate)
in-process for each baseline variant. Warmup (including the one-time Numba
JIT compile) runs first and is discarded; then `--reps` repetitions yield
median and p10/p90 wall times. Serialism is verified per the campaign rule:
the harness reports process CPU time alongside wall time, and a run whose
CPU time materially exceeds its wall time is flagged (hidden threading).

Output goes to stdout only: timing numbers are report material and never
commit. Refuses to run on battery power.

usage: bench_baseline.py [--steps 1000] [--reps 15] [--dt 0.1]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import chem_baseline as cb


def require_ac_power() -> None:
    state = subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True, check=True
    ).stdout
    if "AC Power" not in state:
        raise SystemExit("refusing to measure on battery power (ruling: never quote battery numbers)")


def bench(fn, reps: int) -> list:
    fn()  # warmup, discarded (includes numba JIT on first use)
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        c0 = time.process_time()
        fn()
        samples.append((time.perf_counter() - t0, time.process_time() - c0))
    return samples


def report(label: str, samples: list, reps: int) -> None:
    walls = sorted(s[0] for s in samples)
    cpus = sorted(s[1] for s in samples)
    median = walls[reps // 2]
    cpu_median = cpus[reps // 2]
    flag = ""
    if cpu_median > median * 1.25 + 1e-4:
        flag = "  SERIALISM-WARN: cpu time exceeds wall time"
    print(
        "%-28s wall median %8.3f ms  p10 %8.3f  p90 %8.3f  (cpu median %8.3f ms)%s"
        % (label, median * 1e3, walls[0] * 1e3, walls[-1] * 1e3, cpu_median * 1e3, flag)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", default="coupled", choices=cb.CASES)
    parser.add_argument("--rows", type=int, default=33)
    parser.add_argument("--cols", type=int, default=35)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--reps", type=int, default=15)
    args = parser.parse_args()

    require_ac_power()

    print(
        "baseline bench: %s %dx%d, %d steps, dt=%g, %d reps (warmup discarded)"
        % (args.case, args.rows, args.cols, args.steps, args.dt, args.reps)
    )

    numba = cb.simulator("numba")
    jit_t0 = time.perf_counter()
    numba(args.case, args.rows, args.cols, 1, args.dt, np.float64)
    print("numba one-time JIT compile+first call: %.2f s (excluded from samples)" % (time.perf_counter() - jit_t0))

    for impl in ("numpy", "numba"):
        for dtype_name, dtype in (("f64", np.float64), ("f32", np.float32)):
            sim = cb.simulator(impl)
            samples = bench(
                lambda: sim(args.case, args.rows, args.cols, args.steps, args.dt, dtype),
                args.reps,
            )
            report("%s %s %d steps" % (impl, dtype_name, args.steps), samples, args.reps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
