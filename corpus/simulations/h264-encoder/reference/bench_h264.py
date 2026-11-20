"""Timing and agreement harness for the h264-encoder simulation lane.

Times the same encode process across the routes available on this base and
checks cross-route agreement at each measured size:

  - python-ref : pure-Python port (h264_reference.encode)
  - numba      : Numba njit port (h264_numba.encode) — compile excluded
  - faber-runner: the release-built worktree compiler interpreting the
                 serial host path (reference/faber-bench) — context only,
                 always labeled the interpreter route, never compiled speed
  - faber-native: the rust-target release build of this package's own
                 conversation path (workers 1 and 4), built by this tree's
                 faber; its program prints an encode-only timer

Output is a report artifact (stdout); nothing is written into the repository.
Ratios never gate anything — evidence only. Run on AC power.

Usage: bench_h264.py [--quick]
"""

import argparse
import json
import re
import subprocess
import sys
import time

import numpy as np

import clipgen
import h264_reference as ref

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))  # radix repo root
FABER = os.path.join(ROOT, "target", "release", "faber")  # release-built worktree faber (timing rule 5)
BENCH_PKG = "corpus/simulations/h264-encoder/reference/faber-bench"
NATIVE_BIN = os.path.join(ROOT, "corpus", "simulations", "h264-encoder",
                          "target", "release", "h264-encoder")

SIZES = [
    ("corpus-fixture-16x16x2", 16, 16, 2),
    ("measurement-256x128x12", 256, 128, 12),
]
QP = 28


def fingerprints(data):
    """Length, byte sum and position-weighted sum for cross-route agreement."""
    total = 0
    weighted = 0
    for i, b in enumerate(data):
        total += b
        weighted += i * b
    return len(data), total, weighted


def check_power():
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    if "Now drawing from 'AC Power'" not in out:
        print("REFUSING TO RUN: not on AC power")
        print(out)
        sys.exit(2)


def environment():
    import platform
    import numba

    loadavg = subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout.strip()
    git = subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True,
                         cwd=ROOT).stdout.strip()
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "numba": numba.__version__,
        "machine": platform.machine(),
        "cpu_count": __import__("os").cpu_count(),
        "loadavg": loadavg,
        "radix_commit": git,
    }


def time_python_ref(clip, width, height, frames, reps):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ref.encode(clip, width, height, frames, QP)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def time_numba(clip_np, width, height, frames, reps):
    import h264_numba as nb

    nb.encode(clipgen.make_clip(16, 16, 1), 16, 16, 1, QP)  # compile warmup, excluded
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        nb.encode(clip_np, width, height, frames, QP)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def run_faber_runner(width, height, frames):
    argv = [FABER, "run", "--device", "interpreter", BENCH_PKG,
            "--", str(width), str(height), str(frames), str(QP)]
    t0 = time.perf_counter()
    proc = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT)
    wall = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"faber runner failed: {proc.stderr[-400:]}")
    fields = {}
    for line in proc.stdout.splitlines():
        parts = line.split(",")
        if parts[0] == "h264-bench":
            fields[parts[1]] = int(parts[2])
    return {
        "encode_ms": fields["encode-nanoseconds"] / 1e6,
        "wall_ms": wall,
        "fp": (fields["stream-bytes"], fields["stream-sum"], fields["stream-weighted"],
               fields["recon-bytes"], fields["recon-sum"], fields["recon-weighted"],
               fields["moving"]),
    }


def run_faber_native(clip, width, height, frames, workers):
    """Run the native rust-target binary; returns encode_ms, wall_ms, bytes."""
    import os
    import tempfile

    frame_size = width * height * 3 // 2
    if len(clip) != frame_size * frames:
        raise ValueError("native clip size mismatch")
    with tempfile.TemporaryDirectory(prefix="h264-native-") as work:
        input_path = os.path.join(work, "input.yuv")
        stream_path = os.path.join(work, "out.264")
        recon_path = os.path.join(work, "recon.yuv")
        with open(input_path, "wb") as f:
            f.write(clip)
        argv = [NATIVE_BIN, input_path, stream_path, recon_path,
                str(width), str(height), str(frames), str(QP), str(workers)]
        t0 = time.perf_counter()
        proc = subprocess.run(argv, capture_output=True, text=True)
        wall = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"native encoder failed: {proc.stderr[-400:]}")
        encode_s = float(re.search(r"encode_seconds ([0-9.]+)", proc.stdout).group(1))
        with open(stream_path, "rb") as f:
            stream = f.read()
        with open(recon_path, "rb") as f:
            recon = f.read()
    return {
        "encode_ms": encode_s * 1000.0,
        "wall_ms": wall,
        "stream": stream,
        "recon": recon,
    }


def summarize(name, times):
    arr = np.array(times)
    return {
        "variant": name,
        "reps": len(times),
        "median_ms": float(np.median(arr)),
        "p10_ms": float(np.percentile(arr, 10)),
        "p90_ms": float(np.percentile(arr, 90)),
        "min_ms": float(arr.min()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer repetitions")
    parser.add_argument("--only", default=None,
                        help="comma-separated size-name filter (dry runs)")
    args = parser.parse_args()

    check_power()
    env = environment()
    print("## environment")
    print(json.dumps(env, indent=2))

    for name, width, height, frames in SIZES:
        if args.only and name not in args.only.split(","):
            continue
        print(f"\n## size {name} (qp {QP})")
        clip = clipgen.make_clip(width, height, frames)
        clip_np = np.frombuffer(clip, dtype=np.uint8)

        # --- agreement first: every route must produce identical bytes ---
        stream_py, recon_py, moving_py = ref.encode(clip, width, height, frames, QP)
        py_fp = fingerprints(stream_py) + fingerprints(recon_py) + (moving_py,)

        import h264_numba as nb
        stream_nb, recon_nb, moving_nb = nb.encode(clip_np, width, height, frames, QP)
        nb_fp = fingerprints(stream_nb) + fingerprints(recon_nb) + (moving_nb,)

        faber = run_faber_runner(width, height, frames)
        agree = (py_fp == nb_fp == faber["fp"])

        if not os.path.exists(NATIVE_BIN):
            print(f"native binary missing: {NATIVE_BIN}")
            sys.exit(2)
        native1 = run_faber_native(clip, width, height, frames, 1)
        native4 = run_faber_native(clip, width, height, frames, 4)
        native_ok = (native1["stream"] == native4["stream"] == stream_py
                     and native1["recon"] == native4["recon"] == recon_py)
        agree_all = agree and native_ok
        print(f"agreement python==numba==faber-runner: {agree}")
        print(f"agreement native workers 1 and 4 byte-exact vs python: {native_ok}")
        print(f"  stream {py_fp[0]} bytes, recon {py_fp[3]} bytes, moving {moving_py}")
        if not agree_all:
            print("  python ", py_fp)
            print("  numba  ", nb_fp)
            print("  faber  ", faber["fp"])
            sys.exit(1)

        # --- timing ---
        reps_ref = 5 if args.quick else 7
        reps_nb = 9 if args.quick else 15
        reps_rb = 5 if args.quick else 7
        # calibrate the pure-Python rep cost; keep it under ~40 s total
        t0 = time.perf_counter()
        ref.encode(clip, width, height, frames, QP)
        one = time.perf_counter() - t0
        while one * reps_ref > 40.0 and reps_ref > 1:
            reps_ref -= 1
        print(f"timing ({time.strftime('%H:%M:%S')})")
        rows = []
        rows.append(summarize("python-ref",
                              time_python_ref(clip, width, height, frames, reps_ref)))
        rows.append(summarize("numba-njit",
                              time_numba(clip_np, width, height, frames, reps_nb)))
        runner_times = []
        runner_walls = []
        for _ in range(reps_rb):
            r = run_faber_runner(width, height, frames)
            runner_times.append(r["encode_ms"])
            runner_walls.append(r["wall_ms"])
        rows.append(summarize("faber-runner-interpreter-serial", runner_times))

        native1_times = []
        native4_times = []
        for _ in range(reps_nb):
            native1_times.append(run_faber_native(clip, width, height, frames, 1)["encode_ms"])
            native4_times.append(run_faber_native(clip, width, height, frames, 4)["encode_ms"])
        rows.append(summarize("faber-native-rust-workers-1", native1_times))
        rows.append(summarize("faber-native-rust-workers-4", native4_times))

        print("| variant | reps | median ms | p10 ms | p90 ms |")
        print("| --- | --- | --- | --- | --- |")
        for row in rows:
            print(f"| {row['variant']} | {row['reps']} | "
                  f"{row['median_ms']:.3f} | {row['p10_ms']:.3f} | {row['p90_ms']:.3f} |")
        rw = np.array(runner_walls)
        print(f"\nfaber-runner process wall (incl. ~startup): median {np.median(rw):.1f} ms "
              f"p10 {np.percentile(rw, 10):.1f} p90 {np.percentile(rw, 90):.1f}")
        print(f"loadavg now: {environment()['loadavg']}")


if __name__ == "__main__":
    main()
