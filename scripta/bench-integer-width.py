#!/usr/bin/env python3
"""Opt-in native integer-width benchmark. Compilation and JIT are outside timing."""

import argparse
import hashlib
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "corpus/bench/integer-width"
EXPECTED = {
    "assert-u32": "",
    "assert-u64": "",
    "print-u32": "1000006",
    "print-u64": "1000006",
    "print-u128": "1000006",
    "control-u32": "500006500000",
    "control-u64": "500006500000",
    "control-u64-identity": "499999500000",
    "control-wide-return": "500006500000",
}


def check_output(output, expected):
    if output.strip() != expected:
        raise ValueError(f"expected {expected!r}, received {output!r}")


def summarize(samples):
    """Discard the first process run as warmup."""
    measured = samples[1:]
    return {
        "samples_ms": samples,
        "median_ms": statistics.median(measured),
        "spread_ms": max(measured) - min(measured),
    }


def round_order(names, index):
    offset = index % len(names)
    return names[offset:] + names[:offset]


def run(command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def benchmark(compiler, directory, runs, jit):
    names = list(EXPECTED)
    binaries = {}
    for name in names:
        source = FIXTURES / f"{name}.fab"
        if jit:
            check_output(run([compiler, "run", "-t", "clif-jit", str(source)]), EXPECTED[name])
        output = run([compiler, "build", "-t", "clif", str(source), "-o", str(directory / name)])
        executable = Path(output.strip().splitlines()[-1])
        if not executable.is_file():
            raise ValueError(f"build did not report an executable: {output!r}")
        binaries[name] = executable
    samples = {name: [] for name in names}
    for index in range(runs + 1):
        for name in round_order(names, index):
            start = time.perf_counter()
            output = run([str(binaries[name])])
            elapsed = (time.perf_counter() - start) * 1000
            check_output(output, EXPECTED[name])
            samples[name].append(elapsed)
    return {name: summarize(values) for name, values in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, type=Path)
    parser.add_argument("--revision", required=True, help="compiler source revision or build identity")
    parser.add_argument("--runs", type=int, default=5, help="measured runs after one warmup")
    parser.add_argument("--jit", action="store_true", help="also verify each fixture with JIT before timing")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    compiler = str(args.compiler.resolve())
    with tempfile.TemporaryDirectory(prefix="faber-integer-width-") as directory:
        results = benchmark(compiler, Path(directory), args.runs, args.jit)
    print(json.dumps({
        "compiler_revision": args.revision,
        "compiler_version": run([compiler, "--version"]).strip(),
        "compiler_sha256": hashlib.sha256(Path(compiler).read_bytes()).hexdigest(),
        "measured_runs": args.runs,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
