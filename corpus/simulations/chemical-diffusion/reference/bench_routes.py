#!/usr/bin/env python3
"""Timing harness for the Faber routes of the chemical-diffusion sim process.

Times the package program (`../`, invoked with CASE STEPS DT SHAPE, stdout to
/dev/null) as a fresh process per repetition, route by route:

- runner-reference: `faber run --device interpreter ...` — the sequential MIR
  runner. This is the interpreter route (the oracle device); it is NEVER a
  compiled-speed claim.
- runner-cpu-<N>: `faber run --device cpu --threads N ...` — the interpreter
  driving kernels through the CPU lane device session. Also the interpreter
  route.
- rust-release: the prebuilt `--release` emitted-source binary
  (`faber build -t rust --release ../` must have been run first). The only
  compiled Faber route measured here.

Warmup runs are discarded; `--reps` repetitions give median and p10/p90 of
process wall time (including process startup, the honest cost of using the
route). Output to stdout only — timing numbers are report material and never
commit. Refuses to run on battery power.

usage: bench_routes.py [--steps 1000] [--reps 9] [--threads 1 2 4 8]
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent
SIM = REFERENCE.parent
REPO = SIM.parents[2]
FABER = REPO / "target" / "debug" / "faber"
RUST_RELEASE = SIM / "target" / "release" / "chemical-diffusion"


def require_ac_power() -> None:
    state = subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True, check=True
    ).stdout
    if "AC Power" not in state:
        raise SystemExit("refusing to measure on battery power (ruling: never quote battery numbers)")


def time_command(argv: list, cwd: Path, reps: int) -> list:
    samples = []
    for _ in range(reps + 1):  # first repetition is warmup, discarded
        t0 = time.perf_counter()
        subprocess.run(
            argv, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        samples.append(time.perf_counter() - t0)
    return samples[1:]


def report(label: str, samples: list) -> None:
    walls = sorted(samples)
    median = statistics.median(walls)
    p10 = walls[max(0, int(len(walls) * 0.1) - 1)]
    p90 = walls[min(len(walls) - 1, int(len(walls) * 0.9))]
    print("%-24s wall median %8.1f ms  p10 %8.1f  p90 %8.1f" % (label, median * 1e3, p10 * 1e3, p90 * 1e3))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", default="coupled")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--shape", default="medium", choices=("small", "medium"))
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--threads", type=int, nargs="+", default=(1, 2, 4, 8))
    args = parser.parse_args()

    require_ac_power()

    for path in (FABER, RUST_RELEASE):
        if not path.is_file():
            raise SystemExit("missing %s (build it first)" % path)

    argv_tail = [args.case, str(args.steps), repr(args.dt), args.shape]
    print(
        "route bench: %s %s %dx%s, %d reps +1 warmup (discarded), stdout to /dev/null"
        % (args.case, args.steps, 33 if args.shape == "medium" else 17, 35 if args.shape == "medium" else 19, args.reps)
    )

    report("runner-reference", time_command(
        [str(FABER), "run", "--device", "interpreter", str(SIM), "--", *argv_tail], REPO, args.reps))
    for threads in args.threads:
        report("runner-cpu-%d" % threads, time_command(
            [str(FABER), "run", "--device", "cpu", "--threads", str(threads), str(SIM), "--", *argv_tail],
            REPO, args.reps))
    report("rust-release", time_command(
        [str(RUST_RELEASE), *argv_tail], REPO, args.reps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
