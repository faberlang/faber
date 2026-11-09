#!/usr/bin/env python3
"""Interleaved route timing for the fusion-containment magna orbit workload.

Times the SAME simulation process (particles, first_id, batches=1, 1000-step
cap, dt=0.05) across routes, in fresh processes, round-robin interleaved with
the starting route rotated per round so no route owns the warmest window.
Warmup runs are discarded. Reports per-route wall medians with p10/p90 over
the retained repetitions, plus kernel/device time where a route reports it
(Faber device routes through --stats-file; the Python family through its
in-process timer around the kernel).

Routes (labels are load-bearing; the runner route is an interpreter):
  faber-metal      release faber run magna.fab --device metal
  faber-cpu        release faber run magna.fab --device cpu --threads N
  faber-reference  release faber run magna.fab --device reference
                   (the MIR interpreter, sequential — never quote as
                   compiled Faber speed)
  numba-par        orbit_baseline.py numba --threads N   (prange)
  numba-single     orbit_baseline.py numba --single
  numpy-vector     orbit_baseline.py vector
  faber-rust       optional: a prebuilt rust-target binary of magna.fab
                   (--rust-bin PATH, args "particles first_id")

Measurement rules (campaign README): ratios never gate anything; AC power
pinned (the power source is recorded per invocation and battery rows are
never quoted); one quiet window; every run is a fresh process.

Timing OUTPUT never commits: stdout (JSON) and per-run captures go to
--out (a fresh directory outside the repository; the harness refuses a path
inside the working tree).

Usage (from the repository root):
  reference/bench_routes.py --faber target/release/faber \
      --python /path/to/venv/bin/python --out /tmp/fusion-bench-N \
      [--particles 1048576] [--reps 3] [--routes faber-metal,numba-par,...]
      [--threads 18] [--cpu-threads 8] [--rust-bin /path/to/magna-bin]
"""

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]  # the worktree root containing corpus/
MAGNA = HERE.parent / "src" / "magna.fab"
ALL_ROUTES = ("faber-metal", "faber-cpu", "faber-reference",
              "numba-par", "numba-single", "numpy-vector")


def core_counts():
    cores = subprocess.run(
        ["sysctl", "-n", "hw.perflevel0.logicalcpu", "hw.perflevel1.logicalcpu"],
        capture_output=True, text=True).stdout.split()
    return int(cores[0]), int(cores[1])


def power_source():
    text = subprocess.run(["pmset", "-g", "ps"], capture_output=True, text=True).stdout
    if "AC Power" in text:
        return "AC"
    if "Battery Power" in text:
        return "battery"
    return "unknown"


def faber_version(faber):
    out = subprocess.run([str(faber), "--version"], capture_output=True, text=True)
    return out.stdout.strip() or out.stderr.strip()


def run_one(name, cmd, timeout, out_dir, tag):
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        # A timeout is data, not a crash: record the cap kill and move on.
        wall = time.monotonic() - started
        (out_dir / f"{tag}.stderr").write_text(f"timeout after {timeout} s\n")
        return {"route": name, "tag": tag, "wall_s": wall, "returncode": None,
                "timeout_killed": True, "command": [str(c) for c in cmd]}
    wall = time.monotonic() - started
    record = {"route": name, "tag": tag, "wall_s": wall,
              "returncode": proc.returncode, "command": [str(c) for c in cmd]}
    (out_dir / f"{tag}.stdout").write_text(proc.stdout)
    (out_dir / f"{tag}.stderr").write_text(proc.stderr)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")
             or ln.startswith("summary")]
    record["stdout_record"] = lines[-1] if lines else None
    if proc.returncode != 0:
        record["stderr_tail"] = proc.stderr[-500:]
    return record


def route_run(route, args, out_dir, tag, stats_path):
    faber, particles, first_id = args.faber, args.particles, args.first_id
    if route in ("faber-metal", "faber-cpu", "faber-reference"):
        cmd = [str(faber), "run", str(MAGNA), "--device", route.split("-")[1],
               "--strict-engine", "--stats-file", str(stats_path)]
        if route == "faber-cpu":
            cmd += ["--threads", str(args.cpu_threads)]
        cmd += ["--", str(particles), "1", str(first_id)]
        rec = run_one(route, cmd, args.timeout, out_dir, tag)
        if route != "faber-reference" and stats_path.exists():
            device = json.loads(stats_path.read_text()).get("device", {})
            runtime = device.get("runtime") or {}
            rec["gpu_busy_s"] = device.get("gpu_busy_ns", 0) / 1e9
            # Report the device-specific counter that matches the route; the
            # aggregate remains available as a consistency check.
            rec["cpu_launches"] = runtime.get("cpu_launch_count", 0)
            rec["gpu_launches"] = runtime.get("gpu_launch_count", 0)
            rec["launches"] = rec["cpu_launches"] if route == "faber-cpu" else rec["gpu_launches"]
            rec["total_launches"] = runtime.get("launch_count", 0)
            if rec["total_launches"] != rec["cpu_launches"] + rec["gpu_launches"]:
                raise RuntimeError("runtime CPU/GPU launch totals are inconsistent")
            rec["submits"] = runtime.get("command_submit_count", 0)
            rec["waits"] = runtime.get("blocking_wait_count", 0)
        return rec
    py = str(args.python)
    base = [py, str(HERE / "orbit_baseline.py")]
    if route == "numba-par":
        return run_one(route, base + ["numba", str(particles), str(first_id),
                                      "--threads", str(args.threads), "--warmup", "0"],
                       args.timeout, out_dir, tag)
    if route == "numba-single":
        return run_one(route, base + ["numba", str(particles), str(first_id),
                                      "--single", "--warmup", "0"],
                       args.timeout, out_dir, tag)
    if route == "numpy-vector":
        return run_one(route, base + ["vector", str(particles), str(first_id)],
                       args.timeout, out_dir, tag)
    raise ValueError(route)


def rust_run(args, out_dir, tag):
    cmd = [str(args.rust_bin), str(args.particles), "1", str(args.first_id)]
    return run_one("faber-rust", cmd, args.timeout, out_dir, tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faber", type=Path, required=True, help="release faber binary")
    ap.add_argument("--python", type=Path, required=True,
                    help="python interpreter of the pinned numpy/numba venv")
    ap.add_argument("--out", type=Path, required=True,
                    help="output directory OUTSIDE the repository (refuses in-tree)")
    ap.add_argument("--particles", type=int, default=1048576)
    ap.add_argument("--first-id", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--routes", default=",".join(ALL_ROUTES))
    ap.add_argument("--threads", type=int, default=None,
                    help="numba thread pool (default: all logical cores)")
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--rust-bin", type=Path, default=None,
                    help="prebuilt rust-target magna binary (args: particles first_id)")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()
    # Resolve user-supplied paths against the launch directory once, so every
    # subprocess sees absolute paths no matter which cwd the harness uses.
    # absolute() and never resolve(): the venv python is a symlink to the base
    # interpreter, and resolving it loses the venv's site-packages.
    args.faber = args.faber.absolute()
    args.python = args.python.absolute()
    if args.rust_bin:
        args.rust_bin = args.rust_bin.absolute()

    root = Path.cwd().resolve()
    out = args.out.resolve()
    if root in out.parents or root == out:
        raise SystemExit("--out must be outside the repository: run outcomes never commit")
    out.mkdir(parents=True, exist_ok=True)

    routes = [r for r in args.routes.split(",") if r]
    unknown = [r for r in routes if r not in ALL_ROUTES and r != "faber-rust"]
    if unknown:
        raise SystemExit(f"unknown routes: {', '.join(unknown)}")
    if "faber-rust" in routes and not (args.rust_bin and args.rust_bin.is_file()):
        raise SystemExit("--routes faber-rust needs --rust-bin pointing at the built binary")

    threads = args.threads
    if threads is None:
        threads = platform.processor() and subprocess.run(
            ["sysctl", "-n", "hw.logicalcpu"], capture_output=True, text=True).stdout.strip()
    p_cores, e_cores = core_counts()

    receipt = {
        "workload": {"particles": args.particles, "batches": 1,
                     "first_id": args.first_id, "steps_cap": 1000, "dt": 0.05},
        "host": {"machine": platform.machine(), "system": platform.platform(),
                 "p_cores": p_cores, "e_cores": e_cores,
                 "logical_cores": p_cores + e_cores,
                 "power_source": power_source()},
        "versions": {"python": subprocess.run(
            [str(args.python), "-c", "import sys;print(sys.version.split()[0])"],
            capture_output=True, text=True).stdout.strip(),
            "numpy": subprocess.run(
                [str(args.python), "-c", "import numpy;print(numpy.__version__)"],
                capture_output=True, text=True).stdout.strip(),
            "numba": subprocess.run(
                [str(args.python), "-c", "import numba;print(numba.__version__)"],
                capture_output=True, text=True).stdout.strip(),
            "faber": faber_version(args.faber),
            "numba_threads": int(threads),
            "cpu_device_threads": args.cpu_threads},
        "routes": routes,
        "runs": [],
    }
    if args.rust_bin:
        receipt["versions"]["rust_bin"] = str(args.rust_bin)
        receipt["versions"]["rustc"] = subprocess.run(
            ["rustc", "--version"], capture_output=True, text=True).stdout.strip()

    # Warmup: one discarded run per route, rotated like the timed rounds.
    order = list(routes)
    for rnd in range(args.warmup):
        for route in order:
            print(f"warmup (discarded): {route}", file=sys.stderr, flush=True)
            if route == "faber-rust":
                rust_run(args, out, f"warm-{rnd}-{route}")
            else:
                route_run(route, args, out, f"warm-{rnd}-{route}",
                          out / "warm-stats.json")

    for rnd in range(args.reps):
        for route in order:
            tag = f"{rnd}-{route}"
            print(f"run: {tag}", file=sys.stderr, flush=True)
            if route == "faber-rust":
                rec = rust_run(args, out, tag)
            else:
                rec = route_run(route, args, out, tag, out / f"{tag}-stats.json")
            receipt["runs"].append(rec)
        order = order[1:] + order[:1]  # rotate the starting route each round

    by_route = {}
    for rec in receipt["runs"]:
        by_route.setdefault(rec["route"], []).append(rec)
    summary_rows = []
    for route, runs in by_route.items():
        killed = [r for r in runs if r.get("timeout_killed")]
        done = [r for r in runs if not r.get("timeout_killed")]
        row = {"route": route, "reps": len(runs),
               "timeout_killed_count": len(killed)}
        if done:
            walls = sorted(r["wall_s"] for r in done)
            row.update({
                "median_wall_s": statistics.median(walls),
                "p10_wall_s": walls[max(0, int(0.1 * len(walls)) - 1)],
                "p90_wall_s": walls[min(len(walls) - 1, int(0.9 * len(walls)))],
                "min_wall_s": walls[0], "max_wall_s": walls[-1],
                "walls": walls})
        if killed:
            row["timeout_killed_walls"] = [r["wall_s"] for r in killed]
        summary_rows.append(row)
        kernel = [r.get("kernel_s") or r.get("device_execution_s")
                  or r.get("gpu_busy_s") for r in runs]
        if any(k is not None and k > 0 for k in kernel):
            row["kernel_s_samples"] = [k for k in kernel if k is not None]
        summary_rows.append(row)
    receipt["summary"] = summary_rows
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
