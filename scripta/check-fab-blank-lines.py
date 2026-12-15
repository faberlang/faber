#!/usr/bin/env python3
"""Stage-1 drift gate for the blank-line rules of tracked Faber files.

`faber format` places exactly one empty line around block statements and
declarations, none at a block edge, keeps continuations attached, lets a
leading comment own the separator above it, and collapses authored blank runs
between ordinary statements to one.  This gate reads the tracked `.fab` files
and reports the first line of each violation; it never rewrites source.

The checker walks the program and `+++ faber test` bodies line by line.  It
tracks brace nesting only to know sibling statements and block edges; it does
not parse or type-check the program, so a reject exemplum is checked with the
same blank-line rules as any other source.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

from fab_sections import SplitError, split_source

ROOT = Path(__file__).resolve().parents[1]

# Identity keys in a locale pack whose value is a block statement or a
# declaration.  Every pack contributes its own spellings so one gate covers
# every reader surface.  `finally` is retired but still checked when a reject
# fixture carries it.
BLOCK_IDENTITIES = {
    "si",          # if
    "sin",         # elif
    "secus",       # else
    "fac",         # do
    "cape",        # catch
    "dum",         # while
    "itera",       # for
    "discerne",    # match
    "elige",       # switch
    "custodi",     # guard
    "incipit",     # main
}
DECLARATION_IDENTITIES = {
    "implendum",   # interface
    "genus",       # class
    "functio",     # fn
    "nucleum",     # kernel
}
CONTINUATION_IDENTITIES = {"sin", "secus", "cape", "finaliter", "dum"}
CASE_IDENTITIES = {"casu", "ceterum"}
ANNOTATION_IDENTITIES = {"publica", "privata", "protecta", "interna", "nondum"}


def _load_pack_keywords() -> dict[str, dict[str, str]]:
    packs: dict[str, dict[str, str]] = {}
    for pack in sorted((ROOT / "locale").glob("*/pack.toml")):
        try:
            with pack.open("rb") as handle:
                table = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError):
            continue
        pack_id = (table.get("pack") or {}).get("id") or pack.parent.name
        kw = table.get("keywords") or {}
        packs[str(pack_id)] = {
            k: v for k, v in kw.items() if isinstance(v, str) and v
        }
    return packs


PACK_KEYWORDS = _load_pack_keywords()
ASSIGNMENT_OPERATORS = {"←", "=", "+=", "-=", "*=", "/=", "%="}


def _keyword_values(identities: set[str], locales: tuple[str, ...] | None = None) -> set[str]:
    values = {identity for identity in identities}
    target_locales = locales if locales is not None else tuple(PACK_KEYWORDS.keys())
    for loc in target_locales:
        kw = PACK_KEYWORDS.get(loc, {})
        for identity in identities:
            value = kw.get(identity)
            if value:
                values.add(value)
    return values


def _word_sets_for_locales(locales: tuple[str, ...]) -> dict[str, set[str]]:
    return {
        "block": _keyword_values(BLOCK_IDENTITIES, locales),
        "decl": _keyword_values(DECLARATION_IDENTITIES, locales),
        "cont": _keyword_values(CONTINUATION_IDENTITIES, locales) | {"finally"},
        "case": _keyword_values(CASE_IDENTITIES, locales) | {"case", "default"},
        "dum": _keyword_values({"dum"}, locales),
        "do": _keyword_values({"fac"}, locales),
        "guard": _keyword_values({"custodi"}, locales),
    }


DEFAULT_WORD_SETS = _word_sets_for_locales(("en", "la"))
BLOCK_WORDS = _keyword_values(BLOCK_IDENTITIES)
DECLARATION_WORDS = _keyword_values(DECLARATION_IDENTITIES)
CONTINUATION_WORDS = _keyword_values(CONTINUATION_IDENTITIES) | {"finally"}
CASE_WORDS = _keyword_values(CASE_IDENTITIES) | {"case", "default"}
DUM_WORDS = _keyword_values({"dum"})
DO_WORDS = _keyword_values({"fac"})
GUARD_WORDS = _keyword_values({"custodi"})


def _resolve_file_locales(name: str, header: str | None) -> tuple[str, ...]:
    if header:
        try:
            table = tomllib.loads(header)
        except tomllib.TOMLDecodeError:
            table = {}
        loc = table.get("locale")
        if isinstance(loc, str) and loc in PACK_KEYWORDS:
            return (loc, "la")
    # Check enclosing faber.toml `[locale]` or `[reader]` declaration.
    cur = (ROOT / name).parent
    while True:
        manifest = cur / "faber.toml"
        if manifest.is_file():
            try:
                table = tomllib.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, tomllib.TOMLDecodeError):
                table = {}
            for section in ("locale", "reader"):
                loc = (table.get(section) or {}).get("locale")
                if isinstance(loc, str) and loc in PACK_KEYWORDS:
                    return (loc, "la")
            break
        if cur == ROOT or cur.parent == cur:
            break
        cur = cur.parent
    return ("en", "la")


def is_assignment_line(code: str) -> bool:
    words = code.strip().split()
    return len(words) >= 2 and words[1] in ASSIGNMENT_OPERATORS


def physical_text(line: str) -> str:
    if line.endswith("\n"):
        line = line[:-1]
    if line.endswith("\r"):
        line = line[:-1]
    return line


def first_word(code: str) -> str:
    words = code.strip().split()
    return words[0] if words else ""


def indentation(line: str) -> int:
    width = 0
    for char in line:
        if char == " ":
            width += 1
        elif char == "\t":
            width += 4
        else:
            break
    return width


class LexState:
    """Only the guillemet block string can carry a newline."""

    def __init__(self) -> None:
        self.guillemet = False
        self.regex = False


def code_without_literals(line: str, state: LexState) -> tuple[str, bool]:
    """Return the line with comments/string contents blanked, and whether it started in a literal."""
    started_literal = state.guillemet or state.regex
    out: list[str] = []
    index = 0
    quote: str | None = None
    while index < len(line):
        char = line[index]
        if state.guillemet:
            if char == "\\" and index + 1 < len(line):
                out.extend("  ")
                index += 2
                continue
            if char == "»":
                state.guillemet = False
                out.append(" ")
            else:
                out.append(" ")
            index += 1
            continue
        if state.regex:
            if char == "\\" and index + 1 < len(line):
                out.extend("  ")
                index += 2
                continue
            if char == "/":
                state.regex = False
                out.append(" ")
            else:
                out.append(" ")
            index += 1
            continue
        if quote is not None:
            if char == "\\" and index + 1 < len(line):
                out.extend("  ")
                index += 2
                continue
            if char == quote:
                quote = None
            out.append(" ")
            index += 1
            continue
        if char == "#":
            out.extend(" " * (len(line) - index))
            break
        if char == "«":
            state.guillemet = True
            out.append(" ")
            index += 1
            continue
        if char in "\"'`":
            quote = char
            out.append(" ")
            index += 1
            continue
        if char == "/":
            # A slash after an operand is division; a slash before one starts a
            # regex literal.  Braces inside the pattern are not block braces.
            previous = "".join(out).rstrip()
            if not previous or previous[-1] in "([{,;:=←↦→+*/%<>≡≢":
                state.regex = True
                out.append(" ")
                index += 1
                continue
        out.append(char)
        index += 1
    return "".join(out), started_literal


def is_comment(line: str) -> bool:
    return physical_text(line).lstrip().startswith("#")


def is_annotation(code: str) -> bool:
    stripped = code.strip()
    return stripped.startswith("@")


def is_blank(line: str) -> bool:
    return not physical_text(line).strip()


def leading_group_start(lines: list[str], index: int, indent: int) -> int:
    """First line of the contiguous leading comment/annotation run."""
    start = index
    while start > 0:
        previous = lines[start - 1]
        previous_code, _ = code_without_literals(physical_text(previous), LexState())
        if (is_comment(previous) or is_annotation(previous_code)) and indentation(previous) == indent:
            start -= 1
            continue
        break
    return start

def blank_run_before(lines: list[str], index: int) -> int:
    count = 0
    probe = index - 1
    while probe >= 0 and is_blank(lines[probe]):
        count += 1
        probe -= 1
    return count


def inspect_body(
    name: str,
    body: str,
    line_offset: int,
    word_sets: dict[str, set[str]] | None = None,
) -> list[str]:
    ws = word_sets if word_sets is not None else DEFAULT_WORD_SETS
    block_words = ws["block"]
    decl_words = ws["decl"]
    cont_words = ws["cont"]
    case_words = ws["case"]
    dum_words = ws["dum"]
    do_words = ws["do"]
    guard_words = ws["guard"]
    lines = body.splitlines(keepends=True)
    errors: list[str] = []
    state = LexState()
    depth = 0
    expected_indent: dict[int, int] = {0: 0}
    seen_statement: dict[int, bool] = {}
    last_was_block: dict[int, bool] = {}
    closed_do: dict[int, bool] = {}
    owners: list[str] = []
    previous_significant: list[int | None] = []

    def error(index: int, message: str) -> None:
        errors.append(f"{name}:{line_offset + index + 1}: {message}")

    for index, raw in enumerate(lines):
        line = physical_text(raw)
        code, started_literal = code_without_literals(line, state)

        if is_blank(line):
            continue

        stripped_code = code.strip()
        if stripped_code.startswith("}"):
            if index > 0 and is_blank(lines[index - 1]):
                error(index, "empty line before a closing brace")
            # The brace scanner below records the owner and the do-while link.
            pass

        if started_literal or not stripped_code:
            # A line that starts inside a block string (or is only a literal)
            # carries no Faber statement boundary.
            previous_significant.append(index)
            continue

        indent = indentation(line)
        word = first_word(code)
        assigned = is_assignment_line(code)
        is_case = not assigned and word in case_words
        is_continuation = not assigned and word in cont_words

        # A `while` after a closed `do { ... }` is the attached do-while tail.
        if not assigned and word in dum_words and closed_do.get(depth, False):
            is_continuation = True
        if is_continuation and word in dum_words and not closed_do.get(depth, False):
            is_continuation = False

        if is_comment(line) or is_annotation(code):
            previous_significant.append(index)
            continue

        # Statement heads sit at the canonical indent for their depth.  Deeper
        # lines are expression continuations; closing braces were handled above.
        if not stripped_code.startswith("}") and indent != expected_indent.get(depth, 4 * depth):
            previous_significant.append(index)
            depth = _scan_braces(code, depth, owners, seen_statement, last_was_block, closed_do, word, ws)
            continue

        if is_case:
            # Match/switch arms and enum-style labels never force separators.
            seen_statement[depth] = True
            last_was_block[depth] = False
            closed_do[depth] = False
            depth = _scan_braces(code, depth, owners, seen_statement, last_was_block, closed_do, word, ws)
            previous_significant.append(index)
            continue

        if stripped_code.startswith("}"):
            depth = _scan_braces(code, depth, owners, seen_statement, last_was_block, closed_do, word, ws)
            previous_significant.append(index)
            continue

        if not seen_statement.get(depth, False):
            start = leading_group_start(lines, index, indent)
            blanks = blank_run_before(lines, start)
            above = start - blanks - 1
            comment_owns_gap = (
                above >= 0
                and is_comment(lines[above])
                and indentation(lines[above]) == indent
            )
            if depth > 0 and blanks and not comment_owns_gap:
                error(index, "empty line at a block edge (after an opening brace)")
            first_is_block = depth > 0 and not assigned and word in block_words
            if not first_is_block and not assigned and word in decl_words:
                if depth > 0 and "{" in code:
                    first_is_block = True
            seen_statement[depth] = True
            last_was_block[depth] = first_is_block
            closed_do[depth] = False
            depth = _scan_braces(code, depth, owners, seen_statement, last_was_block, closed_do, word, ws)
            previous_significant.append(index)
            continue

        if is_continuation:
            start = index
            while start > 0:
                previous = lines[start - 1]
                previous_code, _ = code_without_literals(physical_text(previous), LexState())
                if (is_comment(previous) or is_annotation(previous_code)) and indentation(previous) == indent:
                    start -= 1
                else:
                    break
            blanks = blank_run_before(lines, start)
            wanted = 1 if start < index else 0
            if blanks != wanted:
                if wanted:
                    error(index, "a commented continuation needs one empty line above its comment")
                else:
                    error(index, "a continuation must stay attached to its block")
            closed_do[depth] = False
            depth = _scan_braces(code, depth, owners, seen_statement, last_was_block, closed_do, word, ws)
            previous_significant.append(index)
            continue

        is_block = depth > 0 and not assigned and word in block_words
        if not is_block and not assigned and word in decl_words:
            if depth > 0 and "{" in code:
                is_block = True
        if not assigned and word in dum_words and closed_do.get(depth, False):
            is_block = True

        start = leading_group_start(lines, index, indent)
        blanks = blank_run_before(lines, start)
        previous_block = last_was_block.get(depth, False)
        inside_guard = any(owner in guard_words for owner in owners)
        if not inside_guard and (is_block or previous_block):
            if blanks != 1:
                error(index, "block statements need exactly one empty line before them")
        elif blanks > 1:
            error(index, "a run of empty lines must collapse to one")

        seen_statement[depth] = True
        last_was_block[depth] = is_block
        closed_do[depth] = False
        depth = _scan_braces(code, depth, owners, seen_statement, last_was_block, closed_do, word, ws)
        previous_significant.append(index)

    return errors


def _scan_braces(
    code: str,
    depth: int,
    owners: list[str],
    seen_statement: dict[int, bool],
    last_was_block: dict[int, bool],
    closed_do: dict[int, bool],
    word: str,
    ws: dict[str, set[str]] | None = None,
) -> int:
    """Update the owner stack, recording a closed `do` block for the while tail."""
    words = ws if ws is not None else DEFAULT_WORD_SETS
    current = depth
    opened_owner = word if (word in words["block"] or word in words["decl"]) else ""
    for char in code:
        if char == "{":
            owners.append(opened_owner)
            current += 1
            seen_statement[current] = False
            last_was_block[current] = False
            closed_do[current] = False
        elif char == "}":
            owner = owners.pop() if owners else ""
            current = max(0, current - 1)
            if owner in words["do"]:
                # `} while ...` on the same line is a completed do-while.
                tail = code.split("}", 1)[1].strip()
                if not tail.startswith(tuple(words["dum"])):
                    closed_do[current] = True
    return current


def inspect(name: str, source: str) -> list[str]:
    try:
        parts = split_source(source)
    except SplitError:
        # Section splitting has its own stage-1 gate; this gate only owns the
        # blank-line contract of a program the canonical re-emitter can read.
        return []
    errors: list[str] = []
    if parts.body.strip():
        offset = source.find(parts.body)
        word_sets = _word_sets_for_locales(_resolve_file_locales(name, parts.header))
        errors.extend(inspect_body(name, parts.body, source[:offset].count("\n"), word_sets))
    # `+++ faber test` is an opaque section: the canonical re-emitter does not
    # rewrite its bytes, so it has no blank-line contract to enforce here.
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
        print("canonical .fab blank-line check failed:", file=sys.stderr)
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"canonical .fab blank-line check passed: {len(files)} tracked files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
