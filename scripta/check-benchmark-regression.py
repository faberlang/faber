#!/usr/bin/env python3
"""Compare benchmark JSON output against a committed baseline.

Reads a baseline JSON file and a current-run JSON file (or stdin), compares
median timing per result label, and exits:

  - exit 0 if all results are within their per-label threshold (equal or
    better); or
  - exit 1 on any regression beyond a per-label threshold, or on any
    fail-closed condition (P5-3):

      * a label present in the baseline but missing from the current run —
        a vanished label is a lost measurement, not a skip;
      * a label present in the current run but missing from the baseline —
        extend/re-capture the baseline in the same change that adds the
        label, then gate;
      * a result row on either side without a positive numeric
        ``median_ms`` — field presence is required, there is no silent
        default (a field rename must fail, not compare zeros);
      * a comparison over zero labels on both sides; or
      * a baseline whose recorded ``metadata.triple`` is stale relative to
        live HEADs.

Thresholds are noise-derived (P5-4). The per-label threshold is
``max(floor, 3 * sigma_label)`` where ``sigma_label`` comes from the
committed same-commit noise table (``scripta/benchmarks/noise-table.json``,
derived from the two committed same-commit capture pairs). Labels with no
noise-table entry use the floor alone. The floor is set by --threshold /
``BENCH_REGRESSION_THRESHOLD`` (default 10.0, meaning 10 %); raising the
floor is allowed, but the floor can never undercut a label's measured
noise band.

The noise table also declares its ``owner`` and a ``refresh`` trigger; this
gate evaluates that trigger and warns (without changing the exit code) when
the table is stale — fewer than its declared minimum same-commit pairs, or a
newest capture older than its declared ``max_age_days``. A stale table is a
calibration warning, not a refusal: the per-label thresholds still apply.

Staleness refusal (fail-closed): when the baseline records a
``metadata.triple``, its ``radix_sha`` must be an ancestor of this
repository's live HEAD (``git merge-base --is-ancestor``). Other keys the
triple carries (``hosts_sha``, ``gradus_sha``) are recorded provenance of the
capture and are not checked. A stale fence refuses to gate and prints the
documented re-record command (``./scripta/bench capture``) rather than
comparing against a world it no longer measures. Baselines without a triple
are unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_THRESHOLD = 10.0
NOISE_TABLE_REL = Path("scripta/benchmarks") / "noise-table.json"
NOISE_TABLE_PATH = ROOT / NOISE_TABLE_REL
NOISE_TABLE_SCHEMA = "bench-noise-table-v1"
TRIPLE_REPOS = (("radix", "radix_sha"),)
RERECORD_COMMAND = "./scripta/bench capture"


def load_json(path: str | Path) -> dict:
    """Load and validate a benchmark JSON file."""
    p = Path(path)
    if not p.exists():
        print(f"error: file not found: {p}", file=sys.stderr)
        sys.exit(1)
    with p.open("r") as f:
        data = json.load(f)

    if "format_version" not in data:
        print(f"error: {p} is not a valid benchmark output (no format_version)", file=sys.stderr)
        sys.exit(1)
    if "results" not in data:
        print(f"error: {p} is missing 'results' array", file=sys.stderr)
        sys.exit(1)
    return data


def build_result_map(data: dict) -> dict[str, dict]:
    """Index results by label for comparison (last row wins per label)."""
    m: dict[str, dict] = {}
    for r in data["results"]:
        label = r.get("label")
        if not label:
            continue
        m[label] = r
    return m


def load_noise_table() -> dict[str, float] | None:
    """Load per-label noise thresholds ({label: threshold_pct}) or None.

    The noise table is a committed artifact of this repo; a missing or
    malformed table downgrades thresholds to the floor alone (with a loud
    warning) but never weakens the fail-closed label/field rules.
    """
    if not NOISE_TABLE_PATH.exists():
        print(
            f"warning: noise table {NOISE_TABLE_REL} not found — "
            "per-label noise thresholds unavailable, floor only",
            file=sys.stderr,
        )
        return None
    try:
        data = json.loads(NOISE_TABLE_PATH.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"warning: noise table {NOISE_TABLE_REL} unreadable ({exc}) — floor only",
            file=sys.stderr,
        )
        return None
    if not isinstance(data, dict) or data.get("schema") != NOISE_TABLE_SCHEMA:
        print(
            f"warning: noise table {NOISE_TABLE_REL} schema is not "
            f"{NOISE_TABLE_SCHEMA} — floor only",
            file=sys.stderr,
        )
        return None
    labels = data.get("labels")
    if not isinstance(labels, dict) or not labels:
        print(
            f"warning: noise table {NOISE_TABLE_REL} carries no labels — floor only",
            file=sys.stderr,
        )
        return None
    table: dict[str, float] = {}
    for label, entry in labels.items():
        if not isinstance(entry, dict):
            continue
        thr = entry.get("threshold_pct")
        if isinstance(thr, (int, float)) and not isinstance(thr, bool) and thr > 0:
            table[label] = float(thr)
    if not table:
        print(
            f"warning: noise table {NOISE_TABLE_REL} has no usable threshold_pct "
            "entries — floor only",
            file=sys.stderr,
        )
        return None
    return table


def _parse_capture_utc(value: object) -> datetime | None:
    """Parse a noise-table capture timestamp (``YYYY-MM-DDTHH:MM:SSZ``)."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
    except ValueError:
        return None


def _newest_capture_utc(table: dict) -> datetime | None:
    """Return the newest ``captured_*_utc`` across the table's pairs, or None."""
    pairs = table.get("pairs")
    if not isinstance(pairs, list):
        return None
    stamps = []
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        for key in ("captured_before_utc", "captured_after_utc"):
            stamp = _parse_capture_utc(pair.get(key))
            if stamp is not None:
                stamps.append(stamp)
    return max(stamps) if stamps else None


def noise_table_freshness(table: dict) -> list[str]:
    """Return staleness warnings for the noise table, or ``[]`` when fresh.

    The table declares its own ``owner`` and ``refresh`` trigger; this
    consumer evaluates the trigger so staleness is noticed at gate time
    rather than remembered. Warnings only: an old table degrades calibration
    but does not void a comparison the way a non-ancestral baseline triple
    does, so the gate's exit code is unchanged.
    """
    warnings: list[str] = []
    owner = table.get("owner")
    if not isinstance(owner, str) or not owner.strip():
        warnings.append("noise table declares no owner")
    refresh = table.get("refresh")
    if not isinstance(refresh, dict):
        warnings.append("noise table declares no refresh trigger")
        return warnings

    pairs = table.get("pairs")
    n_pairs = len(pairs) if isinstance(pairs, list) else 0
    pairs_min = refresh.get("pairs_min")
    if isinstance(pairs_min, int) and not isinstance(pairs_min, bool):
        if n_pairs < pairs_min:
            warnings.append(
                f"noise table carries {n_pairs} same-commit pair(s), below the "
                f"declared minimum {pairs_min}; re-derive it"
            )

    max_age_days = refresh.get("max_age_days")
    newest = _newest_capture_utc(table)
    if isinstance(max_age_days, (int, float)) and not isinstance(max_age_days, bool):
        if newest is not None:
            age_days = (datetime.now(timezone.utc) - newest).days
            if age_days > max_age_days:
                warnings.append(
                    f"noise table is {age_days} days old (newest capture "
                    f"{newest.date().isoformat()}), past its declared "
                    f"max_age_days={max_age_days:g}; re-derive it"
                )
    return warnings


def noise_table_freshness_warnings(path: str | Path = NOISE_TABLE_PATH) -> list[str]:
    """Read the noise table and return its freshness warnings (``[]`` if absent)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict) or data.get("schema") != NOISE_TABLE_SCHEMA:
        return []
    return noise_table_freshness(data)


def row_median_ms(row: dict) -> float | None:
    """Return the row's positive numeric ``median_ms`` or None.

    Field presence is required: a missing field, a non-number, or a
    non-positive value all return None and the comparison fails closed on
    that row. No ``.get(..., 0.0)`` default — a renamed field must fail,
    not silently compare zeros.
    """
    if "median_ms" not in row:
        return None
    value = row["median_ms"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value <= 0:
        return None
    return float(value)


def format_pct(diff_pct: float) -> str:
    """Format a percentage with sign and colour hints."""
    sign = "+" if diff_pct > 0 else ""
    return f"{sign}{diff_pct:.2f}%"


def _repo_head(repo: Path) -> str | None:
    """Return the live HEAD SHA for ``repo``, or None if unreadable."""
    if not (repo / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip().lower() or None


def _is_ancestor(repo: Path, sha: str) -> bool:
    """True when ``sha`` is an ancestor of (or equal to) ``repo`` HEAD."""
    proc = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", sha, "HEAD"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def refuse_stale_baseline(baseline: dict) -> None:
    """Fail closed when a recorded triple is not ancestral to this repo's HEAD.

    Baselines without ``metadata.triple`` skip this check (legacy compiler
    benches carry only ``commit_hash``). When a triple is present, its
    ``radix_sha`` must be an ancestor of this repository's HEAD; other
    recorded keys are provenance and are not checked. Otherwise refuse with
    the documented re-record command and exit 1.
    """
    metadata = baseline.get("metadata")
    if not isinstance(metadata, dict):
        return
    triple = metadata.get("triple")
    if not isinstance(triple, dict):
        return

    stale: list[str] = []
    for repo_name, key in TRIPLE_REPOS:
        sha = triple.get(key)
        if not isinstance(sha, str) or not sha.strip():
            stale.append(f"{repo_name}: missing {key} in metadata.triple")
            continue
        sha = sha.strip().lower()
        repo = ROOT
        head = _repo_head(repo)
        if head is None:
            stale.append(
                f"{repo_name}: repository at {repo} is missing or unreadable "
                f"(cannot verify {sha[:12]})"
            )
            continue
        if not _is_ancestor(repo, sha):
            stale.append(
                f"{repo_name}: recorded {sha[:12]} is not an ancestor of live HEAD {head[:12]}"
            )

    if not stale:
        return

    print("error: baseline triple is stale — refusing to gate", file=sys.stderr)
    for line in stale:
        print(f"  {line}", file=sys.stderr)
    print(
        "  re-record with the capture command of the repository that produced "
        f"the baseline: {RERECORD_COMMAND}",
        file=sys.stderr,
    )
    sys.exit(1)


def run_comparison(
    baseline: dict,
    current: dict,
    floor: float,
    noise: dict[str, float] | None = None,
) -> bool:
    """Compare baseline vs current. Returns True only if ALL results pass.

    Fail-closed rules (P5-3): baseline-only labels, current-only labels,
    and rows without a positive numeric ``median_ms`` all fail the run —
    they are never skips. Per-label threshold is ``max(floor,
    noise[label])`` (P5-4: the noise table stores ``3 * sigma``).
    """
    noise = noise or {}
    baseline_map = build_result_map(baseline)
    current_map = build_result_map(current)
    all_pass = True

    labels = sorted(set(baseline_map.keys()) | set(current_map.keys()))

    if not labels:
        print(
            "error: no benchmark results on either side — a gate over zero "
            "measurements is vacuous, refusing to pass",
            file=sys.stderr,
        )
        return False

    print(
        f"{'Label':<50} {'Baseline (ms)':<20} {'Current (ms)':<20} "
        f"{'Diff':<12} {'Threshold':<10} {'Verdict':<10}"
    )
    print("-" * 122)

    regress = lost = new = nodata = 0

    for label in labels:
        b = baseline_map.get(label)
        c = current_map.get(label)

        if b is None:
            new += 1
            all_pass = False
            print(
                f"{label:<50} {'(not in baseline)':<20} {'(new)':<20} "
                f"{'—':<12} {'—':<10} {'NEW':<10}"
            )
            continue
        if c is None:
            lost += 1
            all_pass = False
            print(
                f"{label:<50} {'(baseline)':<20} {'(lost)':<20} "
                f"{'—':<12} {'—':<10} {'LOST':<10}"
            )
            continue

        b_med = row_median_ms(b)
        c_med = row_median_ms(c)
        if b_med is None or c_med is None:
            nodata += 1
            all_pass = False
            b_show = f"{b_med:.3f}" if b_med is not None else "—"
            c_show = f"{c_med:.3f}" if c_med is not None else "—"
            print(
                f"{label:<50} {b_show:<20} {c_show:<20} "
                f"{'—':<12} {'—':<10} {'NO-DATA':<10}"
            )
            continue

        threshold = max(floor, noise.get(label, 0.0))
        diff_pct = ((c_med - b_med) / b_med) * 100.0

        if diff_pct > threshold:
            verdict = "REGRESS"
            regress += 1
            all_pass = False
        elif diff_pct <= 0:
            verdict = "BETTER"
        else:
            # Within threshold.
            verdict = "PASS"

        print(
            f"{label:<50} "
            f"{b_med:<20.3f} "
            f"{c_med:<20.3f} "
            f"{format_pct(diff_pct):<12} "
            f"{threshold:<10.2f} "
            f"{verdict:<10}"
        )

    print("-" * 122)

    if all_pass:
        print("Result: PASS  (no regression exceeds its per-label threshold)")
    else:
        reasons = [f"{regress} regression(s) beyond threshold"]
        if lost:
            reasons.append(f"{lost} vanished label(s) — lost measurements")
        if new:
            reasons.append(
                f"{new} new label(s) not in baseline — extend/re-capture the "
                "baseline in the same change"
            )
        if nodata:
            reasons.append(f"{nodata} row(s) without a positive numeric median_ms")
        print(f"Result: FAIL  ({'; '.join(reasons)})")

    noise_derived = sum(1 for l in labels if l in noise)
    floor_only = len(labels) - noise_derived
    if noise:
        print(
            f"Thresholds: per-label max({floor:.1f}% floor, 3σ) from "
            f"{NOISE_TABLE_REL} ({noise_derived} noise-derived, "
            f"{floor_only} floor-only)"
        )
    else:
        print(
            f"Thresholds: {floor:.1f}% floor only — {NOISE_TABLE_REL} not loaded"
        )

    return all_pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare benchmark JSON output against a baseline.",
    )
    parser.add_argument(
        "baseline",
        type=str,
        help="Path to baseline JSON file",
    )
    parser.add_argument(
        "current",
        type=str,
        nargs="?",
        default=None,
        help="Path to current-run JSON file (default: read from stdin)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=(
            "Floor for the per-label regression threshold in percent "
            "(per-label noise thresholds from the committed noise table "
            f"still apply; default: {DEFAULT_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed comparison",
    )

    args = parser.parse_args()

    baseline = load_json(args.baseline)
    refuse_stale_baseline(baseline)

    if args.current:
        current = load_json(args.current)
    else:
        # Read from stdin.
        raw = sys.stdin.read()
        if not raw.strip():
            print("error: no input on stdin and no current file specified", file=sys.stderr)
            sys.exit(1)
        current = json.loads(raw)

    # Honour environment override: the floor for per-label thresholds.
    floor = float(os.environ.get("BENCH_REGRESSION_THRESHOLD", args.threshold))

    noise = load_noise_table()

    for warning in noise_table_freshness_warnings():
        print(
            f"warning: {warning} — see {NOISE_TABLE_REL} refresh block",
            file=sys.stderr,
        )

    ok = run_comparison(baseline, current, floor, noise=noise)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
