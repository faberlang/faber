#!/usr/bin/env python3
"""Compare two native integer-width builds in interleaved process rounds."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import tempfile
import time
from pathlib import Path

spec = importlib.util.spec_from_file_location("integer_width", Path(__file__).with_name("bench-integer-width.py"))
width = importlib.util.module_from_spec(spec)
spec.loader.exec_module(width)


def order(names, index):
    """Rotate fixtures and alternate compiler order to reduce temporal bias."""
    return [(name, label) for i, name in enumerate(width.round_order(names, index))
            for label in (("before", "after") if (index + i) % 2 == 0 else ("after", "before"))]


def compare(compilers, directory, runs):
    names = list(width.EXPECTED)
    binaries = {}
    for label, compiler in compilers.items():
        for name in names:
            source = width.FIXTURES / f"{name}.fab"
            width.check_output(width.run([compiler, "run", "-t", "clif-jit", str(source)]), width.EXPECTED[name])
            output = width.run([compiler, "build", "-t", "clif", str(source), "-o", str(directory / label / name)])
            binary = Path(output.strip().splitlines()[-1])
            if not binary.is_file():
                raise ValueError("build did not produce an executable")
            binaries[name, label] = binary
    samples = {(name, label): [] for name in names for label in compilers}
    for index in range(runs + 1):
        for name, label in order(names, index):
            start = time.perf_counter()
            output = width.run([str(binaries[name, label])])
            elapsed = (time.perf_counter() - start) * 1000
            width.check_output(output, width.EXPECTED[name])
            samples[name, label].append(elapsed)
    return {name: {label: width.summarize(samples[name, label]) for label in compilers} for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("before", "after"):
        parser.add_argument(f"--{label}", type=Path, required=True)
        parser.add_argument(f"--{label}-revision", required=True)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    compilers = {label: str(getattr(args, label).resolve()) for label in ("before", "after")}
    with tempfile.TemporaryDirectory(prefix="faber-integer-compare-") as directory:
        results = compare(compilers, Path(directory), args.runs)
    identities = {label: {
        "revision": getattr(args, f"{label}_revision"),
        "version": width.run([compiler, "--version"]).strip(),
        "sha256": hashlib.sha256(Path(compiler).read_bytes()).hexdigest(),
    } for label, compiler in compilers.items()}
    print(json.dumps({"compilers": identities, "measured_runs": args.runs, "results": results}, indent=2))


if __name__ == "__main__":
    main()
