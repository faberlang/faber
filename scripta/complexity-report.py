#!/usr/bin/env python3
"""Census + ranked report over rust-code-analysis cyclomatic scores.

Reads the one-JSON-per-line stream emitted by `rust-code-analysis-cli
-m -p <dir> -O json` on stdin and prints:

  1. a distribution census (p50/p90/p95/p99/max) over production
     functions, per crate and pooled;
  2. functions over the budget (default 12), ranked by score.

Counting semantics are rust-code-analysis's textbook McCabe (per match
arm, per `?`, per boolean operator) — deliberately NOT the Faber pass
contract; this is a hardening reference number, not a parity surface.

Score convention: a function space's `cyclomatic.sum` as reported,
inclusive of closures and nested items declared inside it (the Faber
pass folds closures the same way). Functions nested inside another
function are not listed separately — their score already sits in the
enclosing function's sum.

Test surfaces are excluded from the default report (basename
`*_test.rs` / `*.test.rs` / `test_gate.rs`, or a `/tests/` /
`test_support/` path segment); pass --include-tests to add them as a
separate section.

Warn-only by default (exit 0). --gate exits 1 when any production
function exceeds the budget.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass

DEFAULT_BUDGET = 12

TEST_BASENAME_SUFFIXES = ("_test.rs", ".test.rs", "test_gate.rs")
TEST_PATH_SEGMENTS = ("/tests/", "/test_support/", "/testdata/")


@dataclass
class FnScore:
    crate: str
    file: str
    name: str
    line: int
    score: int


def is_test_file(path: str) -> bool:
    base = path.rsplit("/", 1)[-1]
    return (
        base.endswith(TEST_BASENAME_SUFFIXES)
        or "test_support" in base
        or any(seg in path for seg in TEST_PATH_SEGMENTS)
    )


def crate_of(path: str) -> str:
    # .../crates/<crate>/... → <crate>; anything else → the basename stem.
    parts = path.split("/")
    if "crates" in parts:
        return parts[parts.index("crates") + 1]
    base = parts[-1]
    return base.rsplit(".", 1)[0] if "." in base else base


def collect_function_spaces(space: dict, inside_function: bool, out: list):
    kind = space.get("kind", "")
    name = space.get("name", "") or ""
    if kind == "function":
        if not inside_function:
            metrics = space.get("metrics", {}).get("cyclomatic", {})
            out.append(
                {
                    "name": name or "<anonymous>",
                    "line": space.get("start_line", 0),
                    "score": int(metrics.get("sum", 0)),
                }
            )
        inside_function = True
    for child in space.get("spaces", []):
        collect_function_spaces(child, inside_function, out)


def percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, math.floor(q * len(sorted_vals)))
    return sorted_vals[idx]


def census(label: str, scores: list[int]) -> str:
    vals = sorted(scores)
    return (
        f"{label:<28} n={len(vals):>6}  p50={percentile(vals, 0.50):>4}"
        f"  p90={percentile(vals, 0.90):>4}  p95={percentile(vals, 0.95):>4}"
        f"  p99={percentile(vals, 0.99):>4}  max={vals[-1] if vals else 0:>4}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--top", type=int, default=25, help="ranked rows to print")
    ap.add_argument(
        "--include-tests",
        action="store_true",
        help="print a separate census + ranking for test files",
    )
    ap.add_argument(
        "--gate",
        action="store_true",
        help="exit 1 when any production function exceeds the budget",
    )
    args = ap.parse_args()

    prod: list[FnScore] = []
    tests: list[FnScore] = []
    files = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            print(f"warning: skipping unparseable line: {line[:80]}", file=sys.stderr)
            continue
        files += 1
        path = doc.get("name", "") or ""
        if not path.endswith(".rs"):
            continue  # rust-code-analysis also parses js/ts; this census is Rust-only
        spaces: list = []
        collect_function_spaces(doc, False, spaces)
        bucket = tests if is_test_file(path) else prod
        for s in spaces:
            bucket.append(FnScore(crate_of(path), path, s["name"], s["line"], s["score"]))

    if not prod:
        print("no production functions scored — was the stream empty?", file=sys.stderr)
        return 2

    print(f"=== complexity census · {files} files · rust-code-analysis cyclomatic ===")
    by_crate: dict[str, list[int]] = {}
    for f in prod:
        by_crate.setdefault(f.crate, []).append(f.score)
    print(census("POOLED (production)", [f.score for f in prod]))
    for crate in sorted(by_crate):
        print(census(crate, by_crate[crate]))

    over = sorted(
        (f for f in prod if f.score > args.budget), key=lambda f: -f.score
    )
    print(
        f"\n=== over budget {args.budget}: {len(over)} of {len(prod)} production"
        f" functions ({100.0 * len(over) / len(prod):.1f}%) ==="
    )
    for f in over[: args.top]:
        print(f"{f.score:>5}  {f.name}  ({f.file}:{f.line})")
    if len(over) > args.top:
        print(f"... and {len(over) - args.top} more")

    if args.include_tests and tests:
        print(f"\n=== test surfaces (separate census) ===")
        print(census("POOLED (tests)", [f.score for f in tests]))
        for f in sorted(tests, key=lambda f: -f.score)[: args.top]:
            print(f"{f.score:>5}  {f.name}  ({f.file}:{f.line})")

    if args.gate and over:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
