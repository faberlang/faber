#!/usr/bin/env python3
"""Render the target-maturity table from corpus measurements.

The table in the public README and in the website's compiling page is
measured, not written. This script runs the corpus lanes of the release
suites (corpus/reference, corpus/product and corpus/simulations: one
`faber corpus` per suite and target, combined into one log per lane), measures the two
targets that have no corpus lane (C and Haskell: emit, build, run, compare
with the runner), and rewrites every file named on the command line between
the two marker comments:

    <!-- target-maturity:begin -->
    <!-- target-maturity:end -->

Usage (from the radix root, with a built debug `faber`):

  scripta/render-target-maturity.py --measure --results DIR FILE...
  scripta/render-target-maturity.py --programs --results DIR FILE...   # lanes already in DIR
  scripta/render-target-maturity.py --results DIR FILE...    # reuse earlier results
  scripta/render-target-maturity.py --results DIR --check FILE...

`--measure` takes about ten minutes on a quiet machine (the lanes run one at
a time, as the corpus suite requires). Results land in DIR as
`corpus-<lane>.jsonl` (the `faber corpus` JSON lines) and `measured-<t>.json`.
A lane count is `passed / (passed + refused + failed)` from the lane's
summary record; refusals (reported by construct name) are
not in the denominator.

A packet's `faber corpus` lane output (`g6-<lane>.jsonl` from the release dry-run
scripts) can be copied to `DIR/corpus-<lane>.jsonl` and used with `--programs`.

Run it at the final source, after the compat measurement JSON is committed,
and re-render the website's copy with the same results directory so the two
tables agree.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("corpus/reference", "corpus/product")
COUNTS = ("cases", "passed", "refused", "not_applicable", "failed")
BEGIN = "<!-- target-maturity:begin -->"
END = "<!-- target-maturity:end -->"
LANES = [
    "interpreter", "roundtrip", "rust", "ts", "go", "python",
    "sexp", "wasm", "swift", "clif",
]
JOBS = 4  # the laptop's cargo/job cap
C_FLAGS = [
    "-std=c11", "-pedantic", "-Wall", "-Wextra", "-Werror", "-Wno-unused-variable",
    "-fsanitize=undefined,address", "-fno-sanitize-recover=all",
]
ORACLE_ARGS = ("run", "--device", "interpreter")


def lane_counts(results: Path, lane: str) -> dict:
    """The lane's summary record, plus the applicable-case count."""
    path = results / f"corpus-{lane}.jsonl"
    summary = None
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record.get("type") == "summary":
            summary = record
    if summary is None:
        raise SystemExit(f"{path}: no summary record (the lane did not finish)")
    if summary["failed"]:
        raise SystemExit(f"{path}: lane `{lane}` reports failed: {summary['failed']}")
    total = summary["passed"] + summary["refused"] + summary["failed"]
    # A library-shaped case has no entry function; the runner lane judges it by
    # `check --lower` (checks and lowers to valid MIR) and marks its record phase "lower".
    library = sum(
        1 for line in path.read_text().splitlines()
        if (r := json.loads(line)).get("type") == "case"
        and r.get("status") == "pass" and r.get("phase") == "lower"
    )
    return {"passed": summary["passed"], "total": total, "cases": summary["cases"],
            "refused": summary["refused"], "library": library}


def run_lane(faber: Path, results: Path, lane: str) -> None:
    """Run every release suite on `lane` into one log: case ids become paths from the
    radix root, and one summary record sums the suites' counts. A suite whose every
    case is not-applicable on the lane contributes its counts and nothing else."""
    err = results / f"corpus-{lane}.err"
    rows: list[str] = []
    total = {key: 0 for key in COUNTS}
    with err.open("w") as e:
        for suite in SUITES:
            run = subprocess.run(
                [str(faber), "corpus", suite, "--target", lane],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=e, cwd=ROOT, text=True,
            )
            summary = None
            for line in run.stdout.splitlines():
                record = json.loads(line)
                if record.get("type") == "summary":
                    summary = record
                elif record.get("type") == "case":
                    record["case"] = f"{suite}/{record['case']}"
                    rows.append(json.dumps(record))
            if summary is None:
                raise SystemExit(f"lane `{lane}` on {suite} exited {run.returncode} with no summary; see {err}")
            if run.returncode != 0 and summary.get("status") != "no-applicable-cases" and not summary.get("failed"):
                raise SystemExit(f"lane `{lane}` on {suite} exited {run.returncode}; see {err}")
            for key in COUNTS:
                total[key] += summary.get(key, 0)
    rows.append(json.dumps({"type": "summary", "target": lane, **total}))
    (results / f"corpus-{lane}.jsonl").write_text("".join(row + "\n" for row in rows))


def runner_passing_programs(results: Path) -> list[Path]:
    """Single-file corpus programs the runner executes and passes: the comparison set.

    A library-shaped case the runner only lowers (phase "lower") has no output to
    compare, so it is not in the set.
    """
    programs = []
    for line in (results / "corpus-interpreter.jsonl").read_text().splitlines():
        record = json.loads(line)
        if (record.get("type") == "case" and record["status"] == "pass"
                and record.get("phase") != "lower"):
            case = ROOT / record["case"]
            if case.suffix == ".fab" and case.is_file():
                programs.append(case)
    return sorted(programs)


def _run(argv, cwd, timeout=60):
    try:
        done = subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True, cwd=cwd, timeout=timeout,
            env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"},
        )
        return done.returncode, done.stdout
    except subprocess.TimeoutExpired:
        return 124, b""


def measure_one(faber: Path, target: str, program: Path, work: Path):
    """Return None if the program does not emit, else True/False for a match."""
    rc, emitted = _run([str(faber), "emit", "-t", target, str(program)], program.parent)
    if rc != 0:
        return None
    work.mkdir(parents=True, exist_ok=True)
    if target == "c":
        source = work / "p.c"
        source.write_bytes(emitted)
        built = subprocess.run(
            ["cc", *C_FLAGS, "-I", str(ROOT / "runtime" / "c"), str(source), "-o", str(work / "p"), "-lm"],
            stdin=subprocess.DEVNULL, capture_output=True, cwd=work,
        )
        if built.returncode != 0:
            return False
        got_rc, got = _run([str(work / "p")], program.parent)
    else:
        source = work / "Main.hs"
        source.write_bytes(emitted)
        got_rc, got = _run(["runghc", str(source)], program.parent, timeout=120)
    want_rc, want = _run([str(faber), *ORACLE_ARGS, str(program)], program.parent)
    return got_rc == want_rc and got == want


def measure_target(faber: Path, results: Path, target: str) -> None:
    programs = runner_passing_programs(results)
    scratch = Path(tempfile.mkdtemp(prefix=f"maturity-{target}-"))
    try:
        with ThreadPoolExecutor(max_workers=JOBS) as pool:
            verdicts = list(pool.map(
                lambda ip: measure_one(faber, target, ip[1], scratch / str(ip[0])),
                enumerate(programs)))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    emitted = [v for v in verdicts if v is not None]
    (results / f"measured-{target}.json").write_text(json.dumps(
        {"target": target, "programs": len(programs), "emit": len(emitted),
         "match": sum(1 for v in emitted if v)}) + "\n")


def measured(results: Path, target: str) -> dict:
    return json.loads((results / f"measured-{target}.json").read_text())


def render(results: Path) -> str:
    n = {lane: lane_counts(results, lane) for lane in LANES}
    runner = n["interpreter"]
    positive = runner["total"]
    c = measured(results, "c")
    hs = measured(results, "haskell")

    def suite(lane, word="suite"):
        return f"{word} {n[lane]['passed']} / {n[lane]['total']}"

    rows = [
        ("**Reference**",),
        ("MIR runner", f"(`faber {' '.join(ORACLE_ARGS)}`)", "executes the program; the oracle",
         f"{suite('interpreter')} (the rest are pinned expected failures); "
         f"{runner['library']} of the passes are library files with no entry function, "
         "which count when they check and lower to valid MIR", "public"),
        ("Faber", "`faber`", "canonical Faber in the source's locale (`format`, `convert`)",
         suite("roundtrip", "round-trip"), "public"),
        ("FHIR", "`fhir`", "analyzed HIR artifacts",
         "no corpus lane (exercised by the package build and run tests)", "public"),
        ("**Application languages**",),
        ("Rust", "`rust`", "Rust source, or a full Cargo project", suite("rust"), "official binary"),
        ("Go", "`go`", "Go source", suite("go"), "official binary"),
        ("TypeScript", "`ts`", "TypeScript source", suite("ts"), "official binary"),
        ("Swift", "`swift`", "Swift source", suite("swift"), "official binary"),
        ("Python", "`python`", "self-contained Python", suite("python"), "official binary"),
        ("Haskell", "`haskell`", "Haskell source",
         f"{hs['emit']} of {hs['programs']} single-file programs emit; {hs['match']} of those "
         "match the runner", "official binary"),
        ("**Systems and native**",),
        ("C", "`c`", "C11 with a header-only runtime",
         f"preview: {c['emit']} of {c['programs']} single-file programs emit; {c['match']} of those "
         "match the runner", "public"),
        ("WebAssembly", "`wasm`, `wasm-text`", "WebAssembly text",
         f"{suite('wasm')} assemble (no host runtime yet)", "official binary"),
        ("Cranelift", "`clif`, `clif-jit`", "native objects with no external toolchain, or in-memory code for `faber run`",
         f"preview: {suite('clif')}", "public"),
        ("**GPU kernels** (kernel functions only)",),
        ("Metal", "`metal-text`", "Metal Shading Language", "kernel programs only", "official binary"),
        ("WGSL", "`wgsl-text`", "WebGPU compute shaders", "kernel programs only", "official binary"),
        ("CUDA", "(`--device cuda`)", "PTX printed from KIR at run time (no LLVM or external compiler)",
         "kernel programs only: `faber run --device cuda` runs whole-tensor and lane-form kernels on "
         "NVIDIA GPUs", "official binary"),
        ("**Validation**",),
        ("Racket", "`sexp`", "Racket s-expressions (a validation target)", suite("sexp"), "official binary"),
        ("**Experimental** (not in the released `faber`)",),
        ("Fortran, COBOL, Pascal, Odin, BASIC", "`fortran`, `cobol`, `pascal`, `odin`, `basic`",
         "historical languages, a deliberate subset", "default-off features; no corpus lane",
         "private source"),
    ]
    lines = [
        f"How mature each target is, measured on the corpus ({positive} programs the "
        f"suite runs, each with expected output; {runner['refused']} more are meant to be "
        "refused). \"Suite\" counts are cases that pass in the corpus suites "
        "(`faber corpus`) out of the cases the suite applies to; the rest fail or are refused by named capability. A library file with no entry function has nothing to run, so it "
        "counts on a compiled target when it emits and builds, and on the runner when it "
        "checks and lowers to valid MIR. C and Haskell are measured outside the suite: each single-file program "
        "the runner executes and passes was emitted, built with the real toolchain, and its output and "
        "exit status compared with the runner's.",
        "",
        "| Target | `-t` | Output | Evidence | Source |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        if len(row) == 1:
            lines.append(f"| {row[0]} | | | | |")
        else:
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def splice(text: str, block: str, name: str) -> str:
    head, sep, rest = text.partition(BEGIN)
    if not sep or END not in rest:
        raise SystemExit(f"{name}: missing {BEGIN} ... {END} markers")
    _, _, tail = rest.partition(END)
    return f"{head}{BEGIN}\n{block}{END}{tail}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--measure", action="store_true", help="run the lanes and the C/Haskell comparison first")
    ap.add_argument("--programs", action="store_true",
                    help="only the C/Haskell comparison (the lanes' corpus-<lane>.jsonl are already in --results)")
    ap.add_argument("--faber", type=Path, default=ROOT / "target" / "debug" / "faber")
    ap.add_argument("--check", action="store_true", help="fail if a file is stale; write nothing")
    args = ap.parse_args()

    args.results.mkdir(parents=True, exist_ok=True)
    if args.measure:
        for lane in LANES:
            run_lane(args.faber, args.results, lane)
    if args.measure or args.programs:
        # Programs the runner passes are the comparison set, so the runner lane comes first.
        for target in ("c", "haskell"):
            measure_target(args.faber, args.results, target)
    block = render(args.results)
    stale = 0
    for path in args.files:
        old = path.read_text()
        new = splice(old, block, str(path))
        if new == old:
            continue
        if args.check:
            print(f"stale: {path}", file=sys.stderr)
            stale += 1
        else:
            path.write_text(new)
            print(f"updated: {path}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
