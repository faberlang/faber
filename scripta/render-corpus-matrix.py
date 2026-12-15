#!/usr/bin/env python3
"""Render a per-subject x per-target corpus disclosure matrix from run logs.

The matrix is a table you read, not a gate (operator ruling 2026-11-04): a
corpus run's JSON log renders on demand into the PR/release disclosure table,
the observed-run analog of grammar/EBNF_MATRIX.md's curated committed data.
Nothing here is ever committed; failure owners live in the findings ledger on
the hub, so every failed-case detail line ends with a bare `findings:` the
coordinator appends the hub handle to.

Input: one or more JSON logs, each the captured stdout of
`faber corpus <suite> --target <t>` — one JSON object per line (schema 1 case
rows), ending with a summary object that names the target. Rows carry `case`
(id relative to the suite's cases dir: `<subject>/<case-name>`), `status`
(pass / refused / not-applicable / fail), an optional
`phase`, and a short `reason` tag. Output is deterministic: subjects sort,
detail lines sort, columns follow the argument order, so two renders of the
same logs diff clean.

Usage:
  python3 scripta/render-corpus-matrix.py LOG [LOG ...]             # to stdout
  python3 scripta/render-corpus-matrix.py LOG [LOG ...] --out FILE  # to a file
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Row statuses, in fixed cell/legend order: p passed, r refused,
# n not-applicable, f failed. Anything else counts as a
# failure, mirroring the runner's own summary fold.
STATUS_ORDER = ["pass", "refused", "not-applicable", "fail"]
STATUS_LETTER = {
    "pass": "p",
    "refused": "r",
    "not-applicable": "n",
    "fail": "f",
}
REASON_TAG_LIMIT = 120


def is_failed(row: dict) -> bool:
    """A row counts as failed when its status is `fail` or unrecognized."""
    return row.get("status") not in STATUS_ORDER or row.get("status") == "fail"


def count_rows(rows: list[dict]) -> dict:
    """Fold rows into per-status counts; unknown statuses count as failures."""
    counts = {status: 0 for status in STATUS_ORDER}
    for row in rows:
        status = row.get("status")
        if status not in counts:
            status = "fail"
        counts[status] += 1
    return counts


def load_log(path: Path) -> tuple[str, list[dict]]:
    """Parse one run log into (target, case rows).

    The last summary object names the target; a log without one is refused by
    name. Malformed lines are refused by file and line number rather than
    skipped: a matrix over half a log would disclose half the truth. A summary
    that disagrees with its own rows warns on stderr and renders anyway — the
    rows are the observed data this table discloses.
    """
    rows: list[dict] = []
    target: str | None = None
    text = path.read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise SystemExit(
                f"error: {path}:{number}: not JSON: {error.msg}"
            ) from None
        kind = item.get("type")
        if kind == "case":
            rows.append(item)
        elif kind == "summary":
            target = str(item.get("target") or "")
            counts = count_rows(rows)
            declared = {
                "pass": item.get("passed"),
                "refused": item.get("refused"),
                "not-applicable": item.get("not_applicable"),
                "fail": item.get("failed"),
            }
            drifted = [
                f"{status}: rows {counts[status]} vs summary {declared[status]}"
                for status in STATUS_ORDER
                if declared[status] is not None
                and declared[status] != counts[status]
            ]
            if drifted:
                print(
                    f"warning: {path}: summary disagrees with its rows "
                    f"({'; '.join(drifted)})",
                    file=sys.stderr,
                )
    if target is None:
        raise SystemExit(f"error: {path}: no summary object; not a corpus run log")
    if not target:
        raise SystemExit(f"error: {path}: summary carries no target name")
    return target, rows


def subject_of(case_id: str) -> str:
    """The subject group: the first path component of the case id."""
    parts = case_id.split("/")
    return parts[0] if len(parts) > 1 else "(root)"


def slug_anchor(subject: str) -> str:
    """The markdown anchor of the subject's detail heading (GitHub style)."""
    keep = []
    for char in subject.lower():
        if char.isalnum():
            keep.append(char)
        elif not keep or keep[-1] != "-":
            keep.append("-")
    return "".join(keep).strip("-") or "subject"


def reason_tag(row: dict) -> str:
    """A short failure tag from the row: its reason, collapsed and capped.

    Rows carry no dedicated failure-kind field; the runner's `reason` is the
    short tag this table discloses. Missing reasons render as `-`.
    """
    reason = row.get("reason")
    if not reason:
        return "-"
    tag = " ".join(str(reason).split())
    if len(tag) > REASON_TAG_LIMIT:
        tag = tag[: REASON_TAG_LIMIT - 1] + "…"
    return tag


def phase_of(row: dict) -> str:
    """The row's phase when it carries one; `-` otherwise (runner rows omit it)."""
    phase = row.get("phase")
    return str(phase) if phase else "-"


def cell(counts: dict, anchor: str) -> str:
    """One matrix cell: compact counts, the failed count linking its detail.

    Zero components are omitted; a subject row exists only through a case row,
    so a cell always keeps at least one nonzero count.
    """
    parts = []
    for status in STATUS_ORDER[:-1]:
        if counts[status]:
            parts.append(f"{counts[status]}{STATUS_LETTER[status]}")
    if counts["fail"]:
        parts.append(f"[{counts['fail']}f](#{anchor})")
    return " ".join(parts) if parts else "0p"


def render(logs: list[tuple[Path, str, list[dict]]]) -> list[str]:
    """The full markdown document: header, legend, matrix, failed-case detail."""
    subjects = sorted(
        {subject_of(row["case"]) for _, _, rows in logs for row in rows}
    )
    per_subject = {
        subject: [
            [row for row in rows if subject_of(row["case"]) == subject]
            for _, _, rows in logs
        ]
        for subject in subjects
    }

    lines: list[str] = []
    lines.append("# Corpus disclosure matrix")
    lines.append("")
    lines.append(
        "**Rendered** by `scripta/render-corpus-matrix.py` from corpus run JSON "
        "logs — observed run data, generated on demand, **never committed** "
        "(operator ruling 2026-11-04: corpus runs render disclosure matrices, "
        "not gates)."
    )
    lines.append("")
    lines.append("Inputs (column order = argument order):")
    for path, target, rows in logs:
        lines.append(
            f"- `{target}` — {path} — {len(rows)} case rows"
            f" ({count_rows(rows)['fail']} failed)"
        )
    lines.append("")
    lines.append("## Legend")
    lines.append("")
    lines.append("Cell counts per subject group:")
    lines.append("")
    lines.append("| Tag | Meaning |")
    lines.append("|---|---|")
    lines.append("| `Np` | passed |")
    lines.append("| `Nr` | refused — named target capability or case diagnostic oracle |")
    lines.append("| `Nn` | not-applicable |")
    lines.append("| `Nf` | failed — links to this subject's detail block |")
    lines.append("| `—` | the subject has no cases in that run's log |")
    lines.append("")
    lines.append("## Matrix")
    lines.append("")
    lines.append(
        "| subject | " + " | ".join(f"`{target}`" for _, target, _ in logs) + " |"
    )
    lines.append("|---|" + "---|" * len(logs))
    for subject in subjects:
        row_cells = []
        for rows in per_subject[subject]:
            if rows:
                row_cells.append(cell(count_rows(rows), slug_anchor(subject)))
            else:
                row_cells.append("—")
        lines.append(f"| `{subject}` | " + " | ".join(row_cells) + " |")
    totals = [
        f"**{cell(count_rows(rows), 'failed-cases')}**" for _, _, rows in logs
    ]
    lines.append("| **total** | " + " | ".join(totals) + " |")
    lines.append("")

    any_failed = any(
        is_failed(row) for _, _, rows in logs for row in rows
    )
    lines.append("## Failed cases")
    lines.append("")
    if not any_failed:
        lines.append("None: no row failed on any input log.")
        lines.append("")
        return lines
    lines.append(
        "Each line: target, case id, phase, short reason tag from the row, and "
        "a bare `findings:` — append the hub findings-ledger handle that owns "
        "it before pasting this list into a PR (merge ruling 2026-10-28: known "
        "reds disclosed with cause and owner)."
    )
    lines.append("")
    for subject in subjects:
        subject_failures = [
            (index, row)
            for index, rows in enumerate(per_subject[subject])
            for row in rows
            if is_failed(row)
        ]
        if not subject_failures:
            continue
        lines.append(f"### {subject}")
        lines.append("")
        for index, row in sorted(
            subject_failures, key=lambda item: (item[1]["case"], logs[item[0]][1])
        ):
            lines.append(
                f"- `{logs[index][1]}` · `{row['case']}` · phase "
                f"{phase_of(row)} · {reason_tag(row)} · findings:"
            )
        lines.append("")
    return lines


def main() -> int:
    args = sys.argv[1:]
    out_path: Path | None = None
    paths: list[Path] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--out":
            index += 1
            if index >= len(args):
                print("error: --out needs a FILE", file=sys.stderr)
                return 2
            out_path = Path(args[index])
        elif arg.startswith("--out="):
            out_path = Path(arg.split("=", 1)[1])
        elif arg in ("-h", "--help"):
            print(__doc__)
            return 0
        elif arg.startswith("-"):
            print(f"error: unknown flag {arg}", file=sys.stderr)
            return 2
        else:
            paths.append(Path(arg))
        index += 1
    if not paths:
        print(
            "usage: python3 scripta/render-corpus-matrix.py LOG [LOG ...] "
            "[--out FILE]",
            file=sys.stderr,
        )
        return 2
    for path in paths:
        if not path.is_file():
            print(f"error: no such log: {path}", file=sys.stderr)
            return 1

    logs: list[tuple[Path, str, list[dict]]] = []
    seen: dict[str, Path] = {}
    for path in paths:
        target, rows = load_log(path)
        if target in seen:
            print(
                f"error: target `{target}` appears twice ({seen[target]}, "
                f"{path}); one column per target",
                file=sys.stderr,
            )
            return 1
        seen[target] = path
        logs.append((path, target, rows))

    document = "\n".join(render(logs)) + "\n"
    if out_path is None:
        sys.stdout.write(document)
    else:
        out_path.write_text(document, encoding="utf-8")
        print(
            f"wrote {out_path} ({out_path.stat().st_size} bytes)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
