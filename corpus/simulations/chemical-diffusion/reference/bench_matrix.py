#!/usr/bin/env python3
"""Phase-2 route matrix for the chemical-diffusion sim.

Times, per configuration and route, the same process as `bench_routes.py`,
extended with the CPU-device partition splits, the Metal route (whole
process compiled: `--device metal --strict-engine`), and the phase-2
refinement rungs. Serial-Numba f64 reference columns come from the same
implementation as `converge.py` (threshold-scaled seeds on the refined
rungs).

Timing is contamination-tolerant by policy: no quiet window is guaranteed.
The harness records the power source, the load average and its own co-running
work claim; run it on AC power, and prefer reading routes A/B within this
one window over comparing against numbers from other windows. Battery
refuses to run. Timing goes to stdout only; nothing commits.

usage:
  bench_matrix.py [--configs medium,small,refine1,refine2] [--reps 9]
"""
from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parent
SIM = REFERENCE.parent
REPO = SIM.parents[2]
FABER = REPO / "target" / "debug" / "faber"
RUST_RELEASE = SIM / "target" / "release" / "chemical-diffusion"

CONFIGS = {
    "small": ("coupled", 40, 0.1, "small"),
    "medium": ("coupled", 1000, 0.1, "medium"),
    "refine1": ("coupled", 160, 0.025, "refine1"),
    "refine2": ("coupled", 640, 0.00625, "refine2"),
}


def require_ac_power() -> None:
    state = subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True, check=True
    ).stdout
    if "AC Power" not in state:
        raise SystemExit("refusing to measure on battery power (ruling: never quote battery numbers)")


def load_average() -> str:
    text = subprocess.run(["uptime"], capture_output=True, text=True, check=True).stdout
    return text.split("load averages:")[-1].strip()


def time_command(argv: list, reps: int) -> list:
    samples = []
    for index in range(reps + 1):  # first repetition is warmup, discarded
        start = time.perf_counter()
        subprocess.run(
            argv, cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        wall = time.perf_counter() - start
        if index > 0:
            samples.append(wall)
    return samples


def report(label: str, samples: list) -> None:
    walls = sorted(samples)
    median = statistics.median(walls)
    p10 = walls[max(0, int(len(walls) * 0.1) - 1)]
    p90 = walls[min(len(walls) - 1, int(len(walls) * 0.9))]
    print(
        "%-30s wall median %10.1f ms  p10 %10.1f  p90 %10.1f"
        % (label, median * 1e3, p10 * 1e3, p90 * 1e3)
    )
    sys.stdout.flush()


def numba_columns(case: str, rows: int, cols: int, steps: int, dt: float) -> None:
    sys.path.insert(0, str(REFERENCE))
    import converge as cv

    rung = next(
        (entry for entry in cv.LADDER if entry[0] == rows and entry[1] == cols),
        None,
    )
    if rung is None:
        # The frozen phase-1 shapes: unscaled seed thresholds.
        center_cells, corner_cells = 2, 1
    else:
        center_cells, corner_cells = rung[4], rung[5]
    simulate = cv._make_numba_sim()
    simulate(case, rows, cols, 1, dt, center_cells, corner_cells)  # JIT warmup
    samples = []
    for index in range(5):
        start = time.perf_counter()
        cpu0 = time.process_time()
        simulate(case, rows, cols, steps, dt, center_cells, corner_cells)
        wall = time.perf_counter() - start
        cpu = time.process_time() - cpu0
        if index > 0:
            samples.append((wall, cpu))
    walls = sorted(w for w, _ in samples)
    cpus = sorted(c for _, c in samples)
    flag = ""
    if cpus[len(cpus) // 2] > walls[len(walls) // 2] * 1.25:
        flag = "  SERIALISM-WARN"
    print(
        "%-30s wall median %10.1f ms  p10 %10.1f  p90 %10.1f  (cpu %10.1f)%s"
        % (
            "numba f64 serial (bar)",
            walls[len(walls) // 2] * 1e3,
            walls[0] * 1e3,
            walls[-1] * 1e3,
            cpus[len(cpus) // 2] * 1e3,
            flag,
        )
    )
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", default="medium,small,refine1,refine2")
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument(
        "--skip", default="", help="comma-separated route prefixes to skip"
    )
    args = parser.parse_args()
    require_ac_power()
    skip = tuple(filter(None, args.skip.split(",")))

    def skipped(label: str) -> bool:
        return any(label.startswith(prefix) for prefix in skip)

    print(
        "matrix bench: configs=%s reps=%d (+1 warmup discarded), AC pinned,"
        " load %s" % (args.configs, args.reps, load_average())
    )
    for path in (FABER, RUST_RELEASE):
        if not path.is_file():
            raise SystemExit("missing %s (build it first)" % path)

    for name in args.configs.split(","):
        case, steps, dt, shape = CONFIGS[name]
        rows = {"small": 17, "medium": 33, "refine1": 66, "refine2": 132}[shape]
        cols = {"small": 19, "medium": 35, "refine1": 70, "refine2": 140}[shape]
        tail = [case, str(steps), repr(dt), shape]
        print("-- %s: %s %s %s (%dx%d cells) --" % (name, case, steps, dt, rows, cols))
        numba_columns(case, rows, cols, steps, dt)
        if not skipped("runner-reference"):
            report("runner-reference", time_command(
                [str(FABER), "run", "--device", "reference", str(SIM), "--", *tail],
                args.reps if rows * cols <= 70 * 66 else 3,
            ))
        for threads in (1, 2, 4):
            for partitions in (1, 3):
                label = "runner-cpu-t%d-p%d" % (threads, partitions)
                if skipped(label):
                    continue
                report(label, time_command(
                    [str(FABER), "run", "--device", "cpu", "--threads", str(threads),
                     "--partitions", str(partitions), "--strict-engine", str(SIM), "--", *tail],
                    args.reps,
                ))
        if not skipped("rust-release"):
            report("rust-release", time_command([str(RUST_RELEASE), *tail], args.reps))
        if not skipped("metal"):
            report("metal-strict", time_command(
                [str(FABER), "run", "--device", "metal", "--strict-engine", str(SIM), "--", *tail],
                args.reps,
            ))
    print("window closed, load %s" % load_average())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
