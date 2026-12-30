#!/usr/bin/env python3
"""Stage-1 ratchet for canonical section order and blank separators in tracked Faber files."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from fab_sections import marker_lines

ROOT = Path(__file__).resolve().parents[1]
STREAM_RANK = {"stdin": 0, "stdout": 1, "stderr": 2}
FORMATS = {"text", "json", "jsonl", "base64"}
# Ranks mirror `section_rank` in crates/faber/src/commands/format_sections.rs: toml, license (one
# rank for every type, so distinct licenses keep their authored order), latex explain, faber,
# faber test, streams, then the IR and Lean ranks below.
SEXP_RANK = {"hir": 8, "air": 9, "mir": 10, "kir": 11, "lir": 12}
LEAN_RANK = {"model": 13, "proof": 14}
LICENSE_RANK = 1
LICENSE_TYPE_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def physical_text(line: str) -> str:
    if line.endswith("\n"):
        line = line[:-1]
    if line.endswith("\r"):
        line = line[:-1]
    return line


def section_rank(marker: str) -> int | None:
    if marker == "+++ toml":
        return 0
    if marker == "+++ latex explain":
        return 2
    if marker == "+++ faber":
        return 3
    if marker == "+++ faber test":
        return 4
    if not marker.startswith("+++ "):
        return None
    words = marker[4:].split(" ")
    if words[0] == "license" and len(words) == 2 and LICENSE_TYPE_RE.fullmatch(words[1]):
        return LICENSE_RANK
    if words[0] == "sexp" and len(words) in (2, 3) and words[1] in SEXP_RANK:
        if len(words) == 2 or SHA256_RE.fullmatch(words[2]) is not None:
            return SEXP_RANK[words[1]]
        return None
    if words[0] == "lean" and len(words) in (2, 3) and words[1] in LEAN_RANK:
        if words[1] == "proof":
            return LEAN_RANK["proof"] if len(words) == 2 else None
        if len(words) == 2 or SHA256_RE.fullmatch(words[2]) is not None:
            return LEAN_RANK["model"]
        return None
    if len(words) not in (2, 3) or words[0] not in FORMATS or words[1] not in STREAM_RANK:
        return None
    if words[0] == "base64":
        if len(words) != 3 or len(words[2]) != 71 or not words[2].startswith("sha256:"):
            return None
    elif len(words) != 2:
        return None
    return 5 + STREAM_RANK[words[1]]


def inspect(path: str, source: str) -> list[str]:
    lines = source.splitlines(keepends=True)
    has_shebang = bool(lines) and physical_text(lines[0]).startswith("#!")
    start_index = 1 if has_shebang else 0
    # A `+++` line inside an open multi-line literal of a Faber section is payload, not a marker.
    markers = marker_lines(lines, start_index)
    errors: list[str] = []
    if not markers:
        return errors

    for index, marker in markers:
        if index > start_index and physical_text(lines[index - 1]) != "":
            errors.append(f"{path}:{index + 1}: missing empty separator line before {marker}")

    ranks: list[tuple[int, int, str]] = []
    if markers[0][0] > start_index and "".join(lines[start_index : markers[0][0]]).strip():
        ranks.append((markers[0][0], 0, "implicit +++ faber program"))

    if markers[0][0] == start_index and markers[0][1] == "+++":
        if len(markers) < 2:
            errors.append(f"{path}:{markers[0][0] + 1}: unclosed bare +++ header")
        elif markers[1][1] != "+++":
            errors.append(
                f"{path}:{markers[1][0] + 1}: section marker inside the bare +++ header: {markers[1][1]}"
            )

    bare_seen = 0
    for index, marker in markers:
        if marker == "+++":
            rank = 0 if index == start_index and bare_seen == 0 else 3 if bare_seen == 1 else None
            bare_seen += 1
        else:
            rank = section_rank(marker)
        if rank is not None:
            ranks.append((index, rank, marker))
        else:
            # Unknown kinds are stable anchors: known sections are compared only within each run.
            ranks.append((index, -1, marker))

    previous_rank: int | None = None
    previous_marker: str | None = None
    for line_index, rank, marker in ranks:
        if rank < 0:
            previous_rank = None
            previous_marker = None
        elif previous_rank is not None and rank < previous_rank:
            errors.append(
                f"{path}:{line_index + 1}: noncanonical section order: {marker} follows {previous_marker}"
            )
            previous_rank = rank
            previous_marker = marker
        else:
            previous_rank = rank
            previous_marker = marker
    return errors


def tracked_fab_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.fab"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
    )
    return [entry.decode("utf-8") for entry in result.stdout.split(b"\0") if entry]


def main() -> int:
    errors: list[str] = []
    files = tracked_fab_files()
    for relative in files:
        try:
            source = (ROOT / relative).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            errors.append(f"{relative}: cannot read UTF-8 source: {error}")
            continue
        errors.extend(inspect(relative, source))
    if errors:
        print("canonical .fab section check failed:", file=sys.stderr)
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"canonical .fab section check passed: {len(files)} tracked files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
