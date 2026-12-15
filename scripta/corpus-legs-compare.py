#!/usr/bin/env python3
"""Compare two corpus runs leg by leg and report what changed.

usage: scripta/corpus-legs-compare.py BASE_DIR CAND_DIR [TARGET...]

Each directory holds the per-target `<target>.jsonl` logs written by
scripta/corpus-legs. For every target the rows are joined by case id and the
status changes are reported: newly failing, newly passing, pass -> refused,
refused -> pass, other status changes, and cases added or removed. A reason
rides along with each reported row.

Run outcomes are not committed; a baseline run directory is the record the
candidate is compared against.

Exit status: 0 when there are no regressions, 1 when there is at least one
regression, 2 for a usage error or a missing/incomplete run log.
"""

from __future__ import annotations

import glob
import json
import os
import sys

REASON_LIMIT = 160


class LogError(Exception):
    """A run log is missing, malformed, or incomplete."""


def load_log(path):
    """Return (summary, rows-by-case) for one corpus JSON-lines log."""
    summary = None
    rows = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise LogError(f"{path}:{number}: not JSON: {error}") from None
            if row.get("type") == "summary":
                summary = row
            elif "case" in row:
                rows[str(row["case"])] = row
    if summary is None:
        raise LogError(f"{path}: no summary object; not a complete corpus run log")
    return summary, rows


def target_logs(directory):
    if not os.path.isdir(directory):
        raise LogError(f"{directory}: not a directory")
    logs = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.jsonl"))):
        logs[os.path.basename(path)[: -len(".jsonl")]] = path
    return logs


def reason_of(row):
    reason = row.get("reason") if row else None
    if reason is None:
        return ""
    text = str(reason).replace("\n", " ")
    return text[:REASON_LIMIT]


def label(case):
    return case.replace("corpus/", "")


def with_reason(line, row):
    reason = reason_of(row)
    return line + (f" | {reason}" if reason else "")


def compare_target(base_rows, cand_rows):
    """Return (report lines, regression count) for one target's case rows."""
    lines = []
    regressions = 0
    for case in sorted(set(base_rows) | set(cand_rows)):
        old = base_rows.get(case)
        new = cand_rows.get(case)
        old_status = old.get("status") if old else None
        new_status = new.get("status") if new else None
        if old_status == new_status:
            continue
        if old is None:
            lines.append(
                with_reason(f"ADDED {label(case)}: {new_status}", new)
            )
            continue
        if new is None:
            lines.append(
                with_reason(
                    f"REGRESSION removed {label(case)}: was {old_status}", old
                )
            )
            regressions += 1
            continue
        if new_status == "fail":
            lines.append(
                with_reason(
                    f"REGRESSION newly failing {label(case)}: "
                    f"{old_status} -> {new_status}",
                    new,
                )
            )
            regressions += 1
        elif old_status == "pass" and new_status == "refused":
            lines.append(
                with_reason(
                    f"REGRESSION pass -> refused {label(case)}", new
                )
            )
            regressions += 1
        elif old_status == "refused" and new_status == "pass":
            lines.append(
                with_reason(f"IMPROVEMENT refused -> pass {label(case)}", new)
            )
        elif new_status == "pass":
            lines.append(
                with_reason(
                    f"IMPROVEMENT newly passing {label(case)}: "
                    f"{old_status} -> {new_status}",
                    new,
                )
            )
        elif old_status == "pass":
            lines.append(
                with_reason(
                    f"REGRESSION pass -> {new_status} {label(case)}", new
                )
            )
            regressions += 1
        else:
            lines.append(
                with_reason(
                    f"CHANGED {label(case)}: {old_status} -> {new_status}", new
                )
            )
    return lines, regressions


def main(argv):
    if len(argv) < 2 or any(argument.startswith("-") for argument in argv):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    base_dir, cand_dir = argv[0], argv[1]
    wanted = sorted(set(argv[2:]))
    try:
        base_logs = target_logs(base_dir)
        cand_logs = target_logs(cand_dir)
        targets = wanted or sorted(set(base_logs) | set(cand_logs))
        missing = [
            f"{target} ({base_dir if target not in base_logs else cand_dir})"
            for target in targets
            if target not in base_logs or target not in cand_logs
        ]
        if missing:
            raise LogError("missing leg log: " + ", ".join(missing))
        if not targets:
            raise LogError(f"{base_dir} and {cand_dir}: no *.jsonl leg logs")
        regressions = 0
        for target in targets:
            _, base_rows = load_log(base_logs[target])
            _, cand_rows = load_log(cand_logs[target])
            lines, target_regressions = compare_target(base_rows, cand_rows)
            regressions += target_regressions
            print(f"{target}:")
            if not lines:
                print("  no changes")
            for line in lines:
                print(f"  {line}")
    except LogError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
