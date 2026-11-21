"""Timing harness for the drone-mission baselines (and, optionally, the Faber routes).

Prints medians with p10/p90 over repetitions after discarded warmup, plus the
environment (interpreter, numpy, numba, rustc, thread counts). Numbers are
report material only — this harness commits, its output never does.

Rules honored here (campaign measurement rules):
  * refuses to run on battery power (darwin: `pmset -g batt`);
  * one process per variant family, warmup discarded, same scope per row;
  * interpreter routes are timed and explicitly labeled as interpreters;
  * ratios are evidence, never gates.

usage:
  python3 bench.py [--reps 15] [--warmup 3] [--faber PATH] [--threads "1,8,18"]
      [--include-numpy-process] [--receipt-dir DIR] [--kernel-reps 12] [--wall-reps 5]

Without --faber, only the baseline variants are timed. With --faber, the golden
process is measured on the interpreter runner and the release Rust artifact;
the sweep grid and batched bisection are measured on CPU, available Metal, and
the interpreter device. The reference device is timed only under an explicit
interpreter label. Pass the worktree-built compiler in release mode
(`target/release/faber`): everything timed goes through it, and the emitted
Rust artifact is built `--release`.

With --receipt-dir, sweep routes preserve their raw timer samples, whole-process
walls and (cpu/metal) --stats-file counters as receipt files. The interpreter
grid is expensive, so it uses three samples per mode; the reference route is
always labeled as the interpreter, never as a native route.
"""
from __future__ import annotations

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def refuse_battery():
    if sys.platform == "darwin":
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        if "AC Power" not in out:
            sys.exit("refusing to measure on battery power (numbers are never quoted from battery)")


def stat_row(times_ms):
    times = sorted(times_ms)
    n = len(times)
    def pct(p):
        # nearest-rank percentile on the sorted sample
        k = max(1, min(n, round(p * n)))
        return times[k - 1]
    return {"median": statistics.median(times), "p10": pct(0.10), "p90": pct(0.90), "n": n}


def time_sync(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    rows = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        rows.append((time.perf_counter() - t0) * 1000.0)
    return stat_row(rows)


def cpu_seconds(fn, reps, warmup):
    """CPU time of the calling process around fn, for the prange serialism
    check: parallel work shows wall << cpu across calls."""
    for _ in range(warmup):
        fn()
    best_wall = []
    cpu = 0.0
    for _ in range(reps):
        t0 = time.process_time()
        w0 = time.perf_counter()
        fn()
        best_wall.append((time.perf_counter() - w0) * 1000.0)
        cpu += (time.process_time() - t0) * 1000.0
    return stat_row(best_wall), cpu / reps


def print_row(label, row, note=""):
    print(f"{label:44s} median {row['median']:9.2f} ms  p10 {row['p10']:9.2f}  p90 {row['p90']:9.2f}  (n={row['n']}){note}")


def faber_seconds(faber, argv, reps, warmup, cwd):
    """Whole-process wall of `faber ...` runs; also returns sweep samples."""
    for _ in range(warmup):
        subprocess.run(argv, cwd=cwd, capture_output=True, check=True)
    walls, kernel = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        p = subprocess.run(argv, cwd=cwd, capture_output=True, check=True)
        walls.append((time.perf_counter() - t0) * 1000.0)
        for line in p.stdout.decode().splitlines():
            parts = line.split(",")
            if parts and parts[0] in ("sweep", "bisect"):
                kernel.append(float(parts[2]) * 1000.0)
    return stat_row(walls), (stat_row(kernel) if kernel else None)


def sweep_samples(stdout):
    """The sweep's self-reported `== time` samples (seconds -> ms)."""
    rows = []
    for line in stdout.decode().splitlines():
        parts = line.split(",")
        if parts and parts[0] in ("sweep", "bisect"):
            rows.append(float(parts[2]) * 1000.0)
    return rows


def host_state_line():
    load = os.getloadavg()
    power = "ac"
    if sys.platform == "darwin":
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        power = "ac" if "AC Power" in out else "battery"
    return f"load {load[0]:.2f}/{load[1]:.2f}/{load[2]:.2f}  power {power}  t {time.strftime('%H:%M:%S')}"


def faber_sweep_route_receipts(faber, device, threads, mode, kernel_reps, wall_reps, cwd, receipt_dir):
    """One route x mode of the sweep, as receipt files.

    Warmup is one whole process (reps 1, discarded). Whole-process walls come
    from `wall_reps` processes of one launch each; kernel samples come from
    one process of `kernel_reps` in-process launches (the sweep's own `== time`
    scope around the launch and its first readback). CPU/Metal also carry
    --stats-file; the reference device is explicitly labeled as the interpreter.
    """
    tag = f"{device}-{threads if threads else 'x'}-mode{mode}"
    base = [faber, "run", "--device", device]
    if threads:
        base += ["--threads", threads]
    stats = None
    if device in ("cpu", "metal"):
        stats = str(Path(receipt_dir) / f"{tag}-stats.json")
        base += ["--stats-file", stats]
    sweep = str(Path(cwd) / "src" / "sweep.fab")
    warm_argv = base + [sweep, "--", str(mode), "1"]
    subprocess.run(warm_argv, cwd=cwd, capture_output=True, check=True)
    walls, samples = [], []
    for _ in range(wall_reps):
        t0 = time.perf_counter()
        p = subprocess.run(warm_argv, cwd=cwd, capture_output=True, check=True)
        walls.append((time.perf_counter() - t0) * 1000.0)
        samples.extend(sweep_samples(p.stdout))
    reps_argv = base + [sweep, "--", str(mode), str(kernel_reps)]
    p = subprocess.run(reps_argv, cwd=cwd, capture_output=True, check=True)
    samples.extend(sweep_samples(p.stdout))
    (Path(receipt_dir) / f"{tag}-kernel-samples.txt").write_text(
        "\n".join(f"{v:.6f}" for v in samples) + "\n")
    (Path(receipt_dir) / f"{tag}-walls.txt").write_text(
        "\n".join(f"{v:.6f}" for v in walls) + "\n")
    return stat_row(walls), stat_row(samples)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--faber")
    ap.add_argument("--threads", default="1,8,18", help="cpu-device thread counts for the sweep")
    ap.add_argument("--include-numpy-process", action="store_true",
                    help="time mission_numpy.run_process (minutes; it is the losing variant)")
    ap.add_argument("--receipt-dir", help="preserve raw timer samples, walls and stats per sweep route")
    ap.add_argument("--kernel-reps", type=int, default=12,
                    help="in-process launch repetitions per sweep route and mode")
    ap.add_argument("--wall-reps", type=int, default=5,
                    help="whole-process wall samples per sweep route and mode")
    a = ap.parse_args()
    refuse_battery()

    import numpy as np
    import numba
    import mission_numba
    import sweep_numba
    import sweep_numpy

    print("== environment")
    print(f"python {sys.version.split()[0]}  numpy {np.__version__}  numba {numba.__version__}"
          f"  numba threads {numba.config.NUMBA_NUM_THREADS}")
    try:
        rc = subprocess.run(["rustc", "--version"], capture_output=True, text=True)
        print(rc.stdout.strip())
    except OSError:
        print("rustc: not on PATH")
    print(f"machine {os.uname().nodename} {os.uname().machine}  cpus {os.cpu_count()}")

    prm = sweep_numba.param_table()
    ph = sweep_numba.phase_table()
    ocv_soc, ocv_volts = sweep_numba.ocv_tables()
    env = sweep_numba.env_table()

    print("== process A: golden mission process (trace + summary + rules)")
    row, cpu = cpu_seconds(mission_numba.run_process, a.reps, a.warmup)
    print_row("mission_numba (typed loops, serial)", row,
              f"  cpu/call {cpu:.1f} ms")
    if a.include_numpy_process:
        import mission_numpy
        row, cpu = cpu_seconds(mission_numpy.run_process, max(3, a.reps // 5), 1)
        print_row("mission_numpy (lockstep batches)", row, f"  cpu/call {cpu:.1f} ms")

    print("== process B: sweep grid launch (972 scenarios, one launch)")
    row, cpu = cpu_seconds(lambda: sweep_numba.launch_grid_once(prm, ph, ocv_soc, ocv_volts, env),
                           a.reps, a.warmup)
    print_row("sweep_numba grid (prange scenarios)", row,
              f"  cpu/call {cpu:.1f} ms (wall<<cpu means real parallelism)")
    row = time_sync(lambda: sweep_numpy.grid_output(), a.reps, a.warmup)
    print_row("sweep_numpy grid (lockstep batches)", row)

    print("== process B: batched bisection (12 searches)")
    row, cpu = cpu_seconds(lambda: sweep_numba.launch_bisect_once(prm, ph, ocv_soc, ocv_volts, env),
                           a.reps, a.warmup)
    print_row("sweep_numba bisect (prange probes)", row, f"  cpu/call {cpu:.1f} ms")

    if a.faber:
        faber = str(Path(a.faber).resolve())
        sim_root = HERE.parent
        print("== faber routes: golden process (interpreter + release Rust)")
        runner_row, _ = faber_seconds(
            faber, [faber, "run", "--device", "interpreter", str(sim_root)],
            a.reps, a.warmup, str(sim_root))
        print_row("runner route (interpreter, whole process)", runner_row)

        with tempfile.TemporaryDirectory(prefix="drone-bench-") as tmp:
            # Release mode for anything timed: the emitted artifact is built
            # --release, and the timing rows say so.
            built = subprocess.run([faber, "build", "-t", "rust", "--release", "-o", tmp, str(sim_root)],
                                   capture_output=True, text=True, cwd=tmp)
            exe = Path(built.stdout.strip()) if built.returncode == 0 and built.stdout.strip() else None
            if exe is None or not exe.is_file():
                print("rust route: build failed; skipping")
            else:
                for _ in range(a.warmup):
                    subprocess.run([str(exe)], capture_output=True, check=True)
                rows = []
                for _ in range(a.reps):
                    t0 = time.perf_counter()
                    subprocess.run([str(exe)], capture_output=True, check=True)
                    rows.append((time.perf_counter() - t0) * 1000.0)
                print_row("rust route (emitted binary, whole process)", stat_row(rows),
                          "  release profile")

        print("== faber routes: sweep grid + batched bisection")
        modes = ((0, "grid"), (1, "bisect"))
        sweep = str(sim_root / "src" / "sweep.fab")
        if a.receipt_dir:
            receipt = Path(a.receipt_dir)
            receipt.mkdir(parents=True, exist_ok=True)
            (receipt / "host.txt").write_text(
                f"faber {subprocess.run([faber, '--version'], capture_output=True, text=True).stdout.strip()}\n"
                f"start {host_state_line()}\n")
            for threads in a.threads.split(","):
                for mode, label in modes:
                    walls, kernel = faber_sweep_route_receipts(
                        faber, "cpu", threads, mode, a.kernel_reps, a.wall_reps,
                        str(sim_root), str(receipt))
                    print_row(f"cpu device, --threads {threads}, mode {mode} ({label})", kernel,
                              f"  wall median {walls['median']:.1f} ms")

            # The interpreter grid takes tens of seconds per sample; keep its
            # receipt compact but collect both kernel and whole-process walls.
            reference_reps = 3
            for mode, label in modes:
                walls, kernel = faber_sweep_route_receipts(
                    faber, "reference", None, mode, reference_reps, reference_reps,
                    str(sim_root), str(receipt))
                print_row(f"reference route (interpreter device), mode {mode} ({label})", kernel,
                          f"  wall median {walls['median']:.1f} ms")

            metal_ok = bool(shutil.which("system_profiler")) and subprocess.run(
                ["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True).stdout
            if metal_ok:
                try:
                    for mode, label in modes:
                        walls, kernel = faber_sweep_route_receipts(
                            faber, "metal", None, mode, a.kernel_reps, a.wall_reps,
                            str(sim_root), str(receipt))
                        print_row(f"metal device, mode {mode} ({label})", kernel,
                                  f"  wall median {walls['median']:.1f} ms")
                except subprocess.CalledProcessError:
                    print("metal device: unavailable on this host")
            (receipt / "host.txt").open("a").write(f"end {host_state_line()}\n")
        else:
            for threads in a.threads.split(","):
                for mode, label in modes:
                    row, kernel = faber_seconds(
                        faber, [faber, "run", "--device", "cpu", "--threads", threads,
                                sweep, "--", str(mode), "1"],
                        a.reps, a.warmup, str(sim_root))
                    note = f"  kernel median {kernel['median']:.2f} ms" if kernel else ""
                    print_row(f"cpu device, --threads {threads}, mode {mode} ({label})", row, note)

            reference_reps = max(3, a.reps // 5)
            for mode, label in modes:
                row, kernel = faber_seconds(
                    faber, [faber, "run", "--device", "interpreter", sweep,
                            "--", str(mode), "1"],
                    reference_reps, 1, str(sim_root))
                note = f"  kernel median {kernel['median']:.2f} ms" if kernel else ""
                print_row(f"reference route (interpreter device), mode {mode} ({label})", row, note)

            metal_ok = bool(shutil.which("system_profiler")) and subprocess.run(
                ["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True).stdout
            if metal_ok:
                try:
                    for mode, label in modes:
                        row, kernel = faber_seconds(
                            faber, [faber, "run", "--device", "metal", sweep,
                                    "--", str(mode), "1"],
                            a.reps, a.warmup, str(sim_root))
                        note = f"  kernel median {kernel['median']:.2f} ms" if kernel else ""
                        print_row(f"metal device, mode {mode} ({label})", row, note)
                except subprocess.CalledProcessError:
                    print("metal device: unavailable on this host")


if __name__ == "__main__":
    main()
