#!/usr/bin/env python3
"""Build *The Faber Language Reference* PDF from a released `faber` binary.

Everything in the book comes live from the supplied binary:

  Title page   `faber --version` (also in every running header), the reader
               locale and the generation date.
  Part I       the eight release-skill chapters, read with
               `faber skill read <skill> <file>` in canonical order.
  Part II      `faber explain --export` entries, grouped by kind and category,
               with GRAMMAR rules linked into Part III, the corpus LaTeX
               explanation (or the summary when none is authored), the example
               in a breakable code box, and Related cross-links by slug.
  Part III     `faber explain --export` grammar productions in an aligned
               `lhs ::= rhs` grid.

Usage:

    python3 scripta/build-reference-compendium.py \\
        --faber ~/.faber/bin/faber --out reference.pdf \\
        --font-dir <dir with the JuliaMono TTFs>

The font directory must hold JuliaMono-Regular, -Bold, -RegularItalic and
-BoldItalic (`.ttf`); `FABER_REFERENCE_FONT_DIR` supplies it when `--font-dir`
is absent. The build is XeTeX through `tectonic` (Libertinus Serif from the
tectonic bundle), stdlib-only Python, and writes its intermediates to a
temporary directory. A TeX error, or a glyph the fonts cannot draw, fails the
build; overfull boxes are reported as warnings.

The Markdown-to-LaTeX conversion is pure and covered by
`build-reference-compendium-test.py`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# Part I, in the canonical order documented in skills/README.md.
CHAPTER_SPECS = (
    ("faber", "README.md"),
    ("faber-types", "README.md"),
    ("faber-collections", "README.md"),
    ("faber-packages", "README.md"),
    ("faber-errors", "README.md"),
    ("faber-norma", "README.md"),
    ("faber-kernels", "README.md"),
    ("faber-ide", "README.md"),
    ("faber", "IDIOMS.md"),
)

# Part II chapter order; kinds outside this list follow, alphabetically.
KIND_ORDER = (
    "keyword",
    "operator",
    "type",
    "annotation",
    "modifier",
    "literal",
    "conversion",
    "concept",
)

KIND_TITLES = {
    "keyword": "Keywords",
    "operator": "Operators",
    "type": "Types",
    "annotation": "Annotations",
    "modifier": "Modifiers",
    "literal": "Literals",
    "conversion": "Conversions",
    "concept": "Concepts",
}

FONT_FILES = (
    "JuliaMono-Regular.ttf",
    "JuliaMono-Bold.ttf",
    "JuliaMono-RegularItalic.ttf",
    "JuliaMono-BoldItalic.ttf",
)

TEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
}

# Characters the serif face draws itself; everything else non-ASCII in prose
# is set in the monospace face, which covers the Faber glyph set.
SERIF_PUNCTUATION = set("\u2018\u2019\u201c\u201d\u2013\u2014\u2026\u00a7\u00b6\u00d7\u00f7\u00ab\u00bb\u2022\u00b7\u00b0\u00b1\u2212\u00a0")


# --------------------------------------------------------------------------
# Escaping
# --------------------------------------------------------------------------


# Code points the monospace font can draw; `None` disables substitution (tests).
MONO_COVERAGE: set[int] | None = None


def read_font_coverage(path: Path) -> set[int]:
    """Code points in a TrueType font's cmap (formats 4 and 12), stdlib only."""
    data = path.read_bytes()
    (tables,) = struct.unpack(">H", data[4:6])
    cmap_offset = None
    for n in range(tables):
        tag, _, offset, _ = struct.unpack(">4sIII", data[12 + 16 * n : 28 + 16 * n])
        if tag == b"cmap":
            cmap_offset = offset
    if cmap_offset is None:
        raise SystemExit(f"{path} has no cmap table")
    (count,) = struct.unpack(">H", data[cmap_offset + 2 : cmap_offset + 4])
    covered: set[int] = set()
    for n in range(count):
        _, _, sub = struct.unpack(">HHI", data[cmap_offset + 4 + 8 * n : cmap_offset + 12 + 8 * n])
        base = cmap_offset + sub
        (fmt,) = struct.unpack(">H", data[base : base + 2])
        if fmt == 12:
            (groups,) = struct.unpack(">I", data[base + 12 : base + 16])
            for g in range(groups):
                first, last, _ = struct.unpack(">III", data[base + 16 + 12 * g : base + 28 + 12 * g])
                covered.update(range(first, last + 1))
        elif fmt == 4:
            (segx2,) = struct.unpack(">H", data[base + 6 : base + 8])
            seg = segx2 // 2
            ends = struct.unpack(f">{seg}H", data[base + 14 : base + 14 + segx2])
            starts = struct.unpack(f">{seg}H", data[base + 16 + segx2 : base + 16 + 2 * segx2])
            for first, last in zip(starts, ends):
                covered.update(range(first, min(last, 0xFFFE) + 1))
    return covered


def drawable(text: str) -> str:
    """Replace code points the monospace font lacks with a visible `<U+XXXX>`."""
    if MONO_COVERAGE is None:
        return text
    return "".join(
        ch if ord(ch) < 128 or ord(ch) in MONO_COVERAGE or ch in "\n\t" else f"<U+{ord(ch):04X}>"
        for ch in text
    )


def escape_code(text: str) -> str:
    """Escape text for a monospace context (no smart quotes, no glyph swap)."""
    return "".join(TEX_SPECIALS.get(ch, ch) for ch in drawable(text))


def _is_symbol(ch: str) -> bool:
    if ord(ch) < 128 or ch in SERIF_PUNCTUATION:
        return False
    return not (ch.isalpha() and ord(ch) < 0x530)


def escape_text(text: str, prev: str = " ") -> str:
    """Escape prose: LaTeX specials, smart quotes, symbol runs in monospace."""
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            out.append(r"\texttt{" + escape_code("".join(run)) + "}")
            run.clear()

    for ch in text:
        if _is_symbol(ch):
            run.append(ch)
            prev = ch
            continue
        flush()
        if ch == '"':
            out.append("\u201c" if prev in " \t\n([{\u2014" else "\u201d")
        elif ch == "'":
            out.append("\u2018" if prev in " \t\n([{\u2014" else "\u2019")
        else:
            out.append(TEX_SPECIALS.get(ch, ch))
        prev = ch
    flush()
    return "".join(out)


def sanitize_label(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.:-]", "_", raw)


def plain_title(md: str) -> str:
    """Bookmark text: the Markdown with markup and TeX specials removed."""
    text = re.sub(r"[`$*]", "", md)
    text = re.sub(r"[\\{}#%&^~]", "", text)
    return text.replace("_", " ").strip()


# --------------------------------------------------------------------------
# Inline Markdown
# --------------------------------------------------------------------------

_CODE_RE = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.S)
_INLINE_MATH_RE = re.compile(r"\$(?=[^\s$])((?:\\.|[^$\\])+?)\$")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_AUTOLINK_RE = re.compile(r"<(https?://[^>\s]+)>")
_BOLD_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", re.S)
_EM_STAR_RE = re.compile(r"\*(?=[^\s*])(.+?)(?<=[^\s*])\*", re.S)
_EM_UNDER_RE = re.compile(r"(?<![A-Za-z0-9])_(?=[^\s_])(.+?)(?<=[^\s_])_(?![A-Za-z0-9])", re.S)


def inline_to_tex(md: str, prev: str = " ") -> str:
    """Convert one run of inline Markdown (code, math, emphasis, links)."""
    out: list[str] = []
    plain: list[str] = []
    i = 0

    def flush() -> None:
        nonlocal prev
        if plain:
            text = "".join(plain)
            out.append(escape_text(text, prev))
            prev = text[-1]
            plain.clear()

    while i < len(md):
        ch = md[i]
        if ch == "\\" and i + 1 < len(md) and not md[i + 1].isalnum() and md[i + 1] != "\\":
            plain.append(md[i + 1])
            i += 2
            continue
        if ch == "\\" and md[i + 1 : i + 2] == "\\":
            plain.append("\\")
            i += 2
            continue
        match = None
        if ch == "`":
            match = _CODE_RE.match(md, i)
            if match:
                body = match.group(2)
                if len(body) > 2 and body[0] == " " and body[-1] == " " and body.strip():
                    body = body[1:-1]
                flush()
                out.append(r"\texttt{" + escape_code(body) + "}")
                prev = "x"
        elif ch == "$":
            match = _DISPLAY_MATH_RE.match(md, i) if md.startswith("$$", i) else None
            if match:
                flush()
                out.append("\n\\begin{fitmath}" + match.group(1).strip() + "\\end{fitmath}\n")
                prev = " "
            else:
                match = _INLINE_MATH_RE.match(md, i)
                if match and not match.group(1).endswith(" "):
                    flush()
                    out.append("$" + match.group(1) + "$")
                    prev = "x"
                else:
                    match = None
        elif ch == "[":
            match = _LINK_RE.match(md, i)
            if match:
                flush()
                url = match.group(2).replace("\\", "").replace("%", r"\%").replace("#", r"\#")
                out.append(r"\href{" + url + "}{" + inline_to_tex(match.group(1)) + "}")
                prev = "x"
        elif ch == "<":
            match = _AUTOLINK_RE.match(md, i)
            if match:
                flush()
                url = match.group(1).replace("%", r"\%").replace("#", r"\#")
                out.append(r"\url{" + url + "}")
                prev = "x"
        elif ch == "*":
            if md.startswith("**", i):
                match = _BOLD_RE.match(md, i)
                if match:
                    flush()
                    out.append(r"\textbf{" + inline_to_tex(match.group(1), prev) + "}")
                    prev = "x"
            else:
                match = _EM_STAR_RE.match(md, i)
                if match:
                    flush()
                    out.append(r"\emph{" + inline_to_tex(match.group(1), prev) + "}")
                    prev = "x"
        elif ch == "_":
            if i == 0 or not md[i - 1].isalnum():
                match = _EM_UNDER_RE.match(md, i)
                if match:
                    flush()
                    out.append(r"\emph{" + inline_to_tex(match.group(1), prev) + "}")
                    prev = "x"
        if match:
            i = match.end()
            continue
        plain.append(ch)
        i += 1
    flush()
    return "".join(out)


# --------------------------------------------------------------------------
# Block Markdown
# --------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^(\s*)```\s*(\S*)\s*(.*?)\s*$")
_LIST_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_HEADING_COMMANDS = ("chapter", "section", "subsection", "subsubsection", "paragraph", "paragraph")


def heading_to_tex(level: int, title_md: str) -> str:
    command = _HEADING_COMMANDS[level - 1]
    title = inline_to_tex(title_md)
    plain = plain_title(title_md)
    if title != escape_text(plain) or re.search(r"[\\{}]", title):
        title = r"\texorpdfstring{" + title + "}{" + plain + "}"
    return "\\" + command + "{" + title + "}\n"


def fence_caption(lang: str, info: str) -> str:
    """Caption for a code fence: its `file=` / `reject=` info or its language."""
    parts = []
    for word in info.split():
        key, _, value = word.partition("=")
        if key == "reject" and value:
            parts.append("rejected with " + value)
        elif key == "file" and value:
            parts.append(value)
    if not parts and lang and lang != "fab":
        parts.append(lang)
    return " \u00b7 ".join(parts)


def fence_to_tex(lang: str, info: str, code_lines: list[str]) -> str:
    caption = fence_caption(lang, info)
    options = ""
    if caption:
        options = "[title={" + escape_text(caption) + "}]"
    code = "\n".join(drawable(line).expandtabs(4).rstrip() for line in code_lines)
    return (
        "\\begin{codebox}" + options + "\n\\begin{Verbatim}\n" + code + "\n\\end{Verbatim}\n\\end{codebox}\n"
    )


def split_table_row(line: str) -> list[str]:
    """Split a pipe-table row on `|` outside code spans and math."""
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    cells: list[str] = []
    cell: list[str] = []
    in_code = False
    in_math = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and line[i + 1 : i + 2] == "|":
            cell.append("|")
            i += 2
            continue
        if ch == "\\" and i + 1 < len(line):
            cell.append(line[i : i + 2])
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
        elif ch == "$" and not in_code:
            in_math = not in_math
        if ch == "|" and not in_code and not in_math:
            cells.append("".join(cell).strip())
            cell = []
        else:
            cell.append(ch)
        i += 1
    cells.append("".join(cell).strip())
    return cells


def table_to_tex(rows: list[list[str]]) -> str:
    """A pipe table as a `longtable` with width-weighted paragraph columns."""
    columns = max(len(row) for row in rows)
    rows = [row + [""] * (columns - len(row)) for row in rows]
    weights = []
    for col in range(columns):
        longest = max(len(re.sub(r"[`$*]", "", row[col])) for row in rows)
        weights.append(min(longest, 48) + 8)
    total = float(sum(weights))
    usable = r"(\linewidth-" + str(2 * columns) + r"\tabcolsep)"
    spec = "".join(
        r">{\raggedright\arraybackslash}p{\dimexpr" + usable + "*" + str(round(1000 * w / total)) + "/1000" + r"\relax}"
        for w in weights
    )
    lines = ["\\begin{longtable}{" + spec + "}", "\\toprule"]
    header = [r"\textbf{" + inline_to_tex(cell) + "}" if cell else "" for cell in rows[0]]
    lines.append(" & ".join(header) + r" \\")
    lines.append("\\midrule\n\\endhead")
    for row in rows[1:]:
        lines.append(" & ".join(inline_to_tex(cell) for cell in row) + r" \\")
    lines.append("\\bottomrule\n\\end{longtable}\n")
    return "\n".join(lines)


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def markdown_to_tex(md: str) -> str:
    """Convert a Markdown document (or fragment) to LaTeX body text."""
    lines = md.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    para: list[str] = []
    i = 0

    def flush_para() -> None:
        if para:
            out.append(inline_to_tex(" ".join(part.strip() for part in para)) + "\n")
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        fence = _FENCE_RE.match(line)
        if fence and not _indent_of(line):
            flush_para()
            lang, info = fence.group(2), fence.group(3)
            code: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "```":
                code.append(lines[i])
                i += 1
            out.append(fence_to_tex(lang, info, code))
            i += 1
            continue
        if not stripped:
            flush_para()
            i += 1
            continue
        heading = _HEADING_RE.match(line)
        if heading and not _indent_of(line):
            flush_para()
            out.append(heading_to_tex(len(heading.group(1)), heading.group(2)))
            i += 1
            continue
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            flush_para()
            out.append("\\medskip\\hrule\\medskip\n")
            i += 1
            continue
        if stripped.startswith("<!--"):
            while i < len(lines) and "-->" not in lines[i]:
                i += 1
            i += 1
            continue
        if stripped.startswith(">"):
            flush_para()
            quoted: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quoted.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            out.append("\\begin{quote}\n" + markdown_to_tex("\n".join(quoted)) + "\\end{quote}\n")
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
            flush_para()
            rows = [split_table_row(line)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_table_row(lines[i]))
                i += 1
            out.append(table_to_tex(rows))
            continue
        item = _LIST_RE.match(line)
        if item:
            flush_para()
            block, i = _collect_list(lines, i)
            out.append(list_to_tex(block))
            continue
        para.append(line)
        i += 1
    flush_para()
    return "\n".join(out)


def _collect_list(lines: list[str], start: int) -> tuple[list[str], int]:
    """Lines of one list: items, indented continuations, indented blank gaps."""
    base = _indent_of(lines[start])
    block = [lines[start]]
    i = start + 1
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and _indent_of(lines[j]) > base:
                block.extend(lines[i:j])
                i = j
                continue
            break
        if _indent_of(line) > base or _LIST_RE.match(line) and _indent_of(line) == base:
            block.append(line)
            i += 1
            continue
        if _FENCE_RE.match(line) or _HEADING_RE.match(line) or line.strip().startswith(("|", ">")):
            break
        # Lazy continuation of the previous item's paragraph.
        block.append(line)
        i += 1
    return block, i


def list_to_tex(block: list[str]) -> str:
    base = _indent_of(block[0])
    ordered = bool(re.match(r"\s*\d", block[0]))
    # Each item is (content width, [first line, continuation lines...]).
    items: list[tuple[int, list[str]]] = []
    for line in block:
        match = _LIST_RE.match(line)
        if match and _indent_of(line) == base:
            width = len(match.group(1)) + len(match.group(2)) + 1
            items.append((width, [match.group(3)]))
        elif items:
            width = items[-1][0]
            items[-1][1].append(line[min(width, _indent_of(line)) :] if line.strip() else "")
    env = "enumerate" if ordered else "itemize"
    out = ["\\begin{" + env + "}"]
    for _, body in items:
        out.append("\\item " + markdown_to_tex("\n".join(body)).strip())
    out.append("\\end{" + env + "}\n")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Part II / III: export rendering
# --------------------------------------------------------------------------


def parse_version(text: str) -> str:
    """`faber 1.34.0` (or a bare version) to the version token."""
    words = text.split()
    if not words:
        raise ValueError("`faber --version` printed nothing")
    return words[-1]


def grammar_label(production_id: str) -> str:
    return "grammar:" + sanitize_label(production_id)


def entry_label(slug: str) -> str:
    return "entry:" + sanitize_label(slug)


_RHS_TOKEN_RE = re.compile(r"'(?:[^'\\]|\\.)*'|[A-Za-z_][A-Za-z0-9_]*|\s+|.", re.S)


def rhs_to_tex(rhs: str, ids: set[str]) -> str:
    """A production body in monospace; known production names link to Part III."""
    parts = []
    for token in _RHS_TOKEN_RE.findall(rhs):
        if token in ids:
            parts.append(r"\hyperref[" + grammar_label(token) + "]{" + escape_code(token) + "}")
        else:
            parts.append(escape_code(token))
    return "".join(parts)


def production_row(rule: dict, ids: set[str], anchor: bool) -> str:
    name = escape_code(rule["id"])
    if anchor:
        left = r"\gramlabel{" + grammar_label(rule["id"]) + "}" + name
    else:
        left = r"\hyperref[" + grammar_label(rule["id"]) + "]{" + name + "}"
    rhs = rule.get("rhs", "")
    if rhs:
        right = rhs_to_tex(rhs, ids)
    else:
        right = r"{\normalfont\itshape lexical token}"
    return r"\texttt{" + left + r"} & \texttt{::=} & \texttt{" + right + r"} \\"


GRAMMAR_COLUMNS = r"@{}l@{\hspace{0.7em}}c@{\hspace{0.7em}}>{\raggedright\arraybackslash}X@{}"


def grammar_block(rules: list[dict], ids: set[str]) -> str:
    rows = "\n".join(production_row(rule, ids, anchor=False) for rule in rules)
    return "\\begin{tabularx}{\\linewidth}{" + GRAMMAR_COLUMNS + "}\n" + rows + "\n\\end{tabularx}\n"


def grammar_appendix(productions: list[dict]) -> str:
    ids = {rule["id"] for rule in productions}
    out = ["\\part{Formal Grammar}\n", "\\chapter{Grammar Appendix}\n"]
    out.append(
        "Every production of the reader grammar, projected into this book's locale. "
        "Names in the right-hand sides link to their own production; entries in Part~II "
        "link here.\n"
    )
    regions = [("rewrite", "Syntactic Productions"), ("lexicon", "Lexical Tokens")]
    known = {name for name, _ in regions}
    extra = sorted({rule.get("region", "") for rule in productions} - known)
    for region, title in regions + [(name, name.title()) for name in extra if name]:
        subset = [rule for rule in productions if rule.get("region") == region]
        if not subset:
            continue
        out.append("\\section{" + escape_text(title) + "}\n")
        rows = "\n".join(production_row(rule, ids, anchor=True) for rule in subset)
        out.append(
            "{\\renewcommand{\\arraystretch}{1.18}\\small\n"
            "\\begin{xltabular}{\\linewidth}{" + GRAMMAR_COLUMNS + "}\n" + rows + "\n"
            "\\end{xltabular}}\n"
        )
    return "\n".join(out)


class Index:
    """Lookup from any spelling an entry answers to (slug, term, alias, redirect)."""

    def __init__(self, export: dict) -> None:
        self.entries = export.get("entries", [])
        self.term_by_slug = {e["slug"]: e["term"] for e in self.entries}
        self.targets: dict[str, str] = {}
        for entry in self.entries:
            self.targets.setdefault(entry["term"], entry["slug"])
            for alias in entry.get("aliases", []):
                self.targets.setdefault(alias, entry["slug"])
        for entry in self.entries:
            self.targets.setdefault(entry["slug"], entry["slug"])
        for redirect in export.get("redirects", []):
            slug = redirect.get("canonical_slug")
            if slug in self.term_by_slug:
                self.targets.setdefault(redirect["term"], slug)
        self.grammar_ids = {rule["id"] for rule in export.get("grammar", [])}

    def resolve(self, name: str) -> str | None:
        return self.targets.get(name)


def entry_link(index: Index, name: str) -> str:
    slug = index.resolve(name)
    if slug is None:
        return r"\texttt{" + escape_code(name) + "}"
    label = entry_label(slug)
    term = escape_code(index.term_by_slug[slug])
    return r"\hyperref[" + label + r"]{\texttt{" + term + r"}}~(p.\,\pageref{" + label + "})"


_SUBSECTION_RE = re.compile(r"\\subsection\*\{")


_DISPLAY_RE = re.compile(r"\\\[(.*?)\\\]", re.S)


def demote_explain(latex: str) -> str:
    """Fit a corpus explanation into an entry.

    `\\subsection*` becomes a run-in label, and each display equation shrinks to
    the text width when it would run off the page.
    """
    latex = _SUBSECTION_RE.sub(r"\\entrysub{", latex)
    return _DISPLAY_RE.sub(lambda m: "\\begin{fitmath}" + m.group(1) + "\\end{fitmath}", latex)


def example_to_tex(body: str) -> str:
    """An entry's example: its code fences, plus any prose written before them.

    A preamble that opens with a `====` rule is the corpus file's own header
    (oracle and backend notes), not reference text, so it is dropped.
    """
    head, fence, rest = body.partition("```")
    prose = "" if head.lstrip().startswith("====") else head.strip()
    code = markdown_to_tex(fence + rest) if fence else ""
    return (markdown_to_tex(prose) + "\n" if prose else "") + code


def entry_to_tex(entry: dict, index: Index) -> str:
    slug = entry["slug"]
    out = [
        "\\phantomsection\\label{" + entry_label(slug) + "}",
        "\\subsection*{\\texttt{" + escape_code(entry["term"]) + "}\\hfill{\\normalfont\\sffamily\\mdseries\\small "
        + escape_text(entry["kind"] + " \u00b7 " + entry["category"]) + "}}\n",
    ]
    if entry.get("summary"):
        out.append(inline_to_tex(entry["summary"]) + "\n")
    if entry.get("syntax"):
        out.append("\\entryline{Syntax}{\\texttt{" + escape_code(entry["syntax"]) + "}}\n")
    aliases = entry.get("aliases", [])
    if aliases:
        listed = ", ".join(r"\texttt{" + escape_code(alias) + "}" for alias in aliases)
        out.append("\\entryline{Also}{" + listed + "}\n")
    rules = entry.get("grammar_rules", [])
    if rules:
        out.append("\\entryfield{Grammar}\n" + grammar_block(rules, index.grammar_ids))
    if entry.get("explain_latex"):
        out.append("\\entryfield{Explanation}\n" + demote_explain(entry["explain_latex"]).strip() + "\n")
    if entry.get("body"):
        out.append("\\entryfield{Example}\n" + example_to_tex(entry["body"]))
    related = entry.get("related", [])
    if related:
        links = ", ".join(entry_link(index, name) for name in related)
        out.append("\\entryline{Related}{" + links + "}\n")
    return "\n".join(out)


def kind_title(kind: str) -> str:
    return KIND_TITLES.get(kind, kind.replace("-", " ").title() + "s")


def construct_reference(export: dict) -> str:
    index = Index(export)
    by_kind: dict[str, dict[str, list[dict]]] = {}
    for entry in index.entries:
        by_kind.setdefault(entry["kind"], {}).setdefault(entry["category"], []).append(entry)
    kinds = [kind for kind in KIND_ORDER if kind in by_kind]
    kinds += sorted(kind for kind in by_kind if kind not in KIND_ORDER)
    out = ["\\part{Construct Reference}\n", READING_CHAPTER]
    for kind in kinds:
        out.append("\\chapter{" + escape_text(kind_title(kind)) + "}\n")
        first_in_chapter = True
        for category in sorted(by_kind[kind]):
            # Every entry opens a page; the category heading shares the page of
            # its first entry, and a chapter heading already opens one.
            out.append(("" if first_in_chapter else "\\clearpage\n")
                       + "\\section{" + escape_text(category.replace("-", " ").title()) + "}\n")
            first_in_chapter = False
            for position, entry in enumerate(
                sorted(by_kind[kind][category], key=lambda e: (e["term"].casefold(), e["slug"]))
            ):
                out.append(("\\clearpage\n" if position else "") + entry_to_tex(entry, index))
    redirects = export.get("redirects", [])
    if redirects:
        out.append(redirects_chapter(redirects, index))
    return "\n".join(out)


READING_CHAPTER = r"""\chapter{Reading an Entry}

Each entry names one construct of the language and is read top to bottom. The
\emph{summary} says what the construct does in a sentence, and \emph{Syntax}
gives its shape. \emph{Grammar} lists the productions that define it; each name
links to the full production in Part~III. \emph{Explanation} is the model, the
recommended patterns, and the commonly seen mistakes with their diagnostic
codes. \emph{Example} is a complete program the compiler accepts. \emph{Related}
links to neighbouring entries, with the page where each begins.

Entries are grouped first by kind, then by category, and sorted by term within
a category. A construct that has no authored explanation shows its summary
alone.
"""


def redirects_chapter(redirects: list[dict], index: Index) -> str:
    rows = []
    for item in sorted(redirects, key=lambda r: r["term"].casefold()):
        slug = item.get("canonical_slug")
        if slug in index.term_by_slug:
            target = entry_link(index, slug)
        else:
            target = r"\texttt{" + escape_code(item.get("canonical_term", "")) + "}"
        rows.append(
            r"\texttt{" + escape_code(item["term"]) + "} & " + target + " & "
            + inline_to_tex(item.get("summary", "")) + r" \\"
        )
    return (
        "\\chapter{Legacy Spellings}\n\n"
        "Older spellings that the compiler still recognises, and the construct that replaces each.\n\n"
        "{\\renewcommand{\\arraystretch}{1.15}\\small\n"
        "\\begin{xltabular}{\\linewidth}{@{}l>{\\raggedright\\arraybackslash}p{0.26\\linewidth}X@{}}\n"
        "\\toprule\n\\textbf{Spelling} & \\textbf{Use instead} & \\textbf{Note} \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{xltabular}}\n"
    )


# --------------------------------------------------------------------------
# Document assembly
# --------------------------------------------------------------------------

PREAMBLE = r"""% !TEX program = xetex
\documentclass[10pt,letterpaper,oneside,openany]{book}

\usepackage[top=1.0in,bottom=1.0in,left=1.05in,right=1.05in,includehead,headheight=20pt,headsep=0.3in]{geometry}
\usepackage{libertinus}
\usepackage{amsmath,mathtools}
\usepackage{xcolor}
\usepackage{adjustbox}
\usepackage{booktabs,longtable,tabularx,xltabular,array}
\usepackage{enumitem}
\usepackage{fvextra}
\usepackage[most]{tcolorbox}
\usepackage{titlesec}
\usepackage{needspace}
\usepackage{fancyhdr}
\usepackage{microtype}
\usepackage[unicode]{hyperref}

\setmonofont{JuliaMono-Regular}[
  Path = @@FONTDIR@@/,
  Extension = .ttf,
  BoldFont = JuliaMono-Bold,
  ItalicFont = JuliaMono-RegularItalic,
  BoldItalicFont = JuliaMono-BoldItalic,
  Scale = 0.84,
  HyphenChar = None,
  RawFeature = {-calt,-liga}
]

% Math commands the corpus uses that the Libertinus math face does not define.
\def\leadsto{\mathrel{\rightsquigarrow}}

\definecolor{ink}{HTML}{1B1F23}
\definecolor{muted}{HTML}{57606A}
\definecolor{rulecol}{HTML}{D0D7DE}
\definecolor{codebg}{HTML}{F7F8FA}
\definecolor{accent}{HTML}{1F4E79}

\hypersetup{
  colorlinks=true,
  linkcolor=accent,
  citecolor=accent,
  urlcolor=accent,
  pdftitle={The Faber Language Reference (Faber @@VERSION@@)},
  pdfauthor={Faber},
  pdfsubject={Faber @@VERSION@@, locale @@LOCALE@@}
}

% Typography: book margins, 1.15 body leading, no widows or clubs.
\linespread{1.15}
\widowpenalty=10000
\clubpenalty=10000
\brokenpenalty=10000
\raggedbottom
\hfuzz=0.5pt
\emergencystretch=4em
\tolerance=1500
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.55em plus 0.1em}
\setlength{\abovedisplayskip}{10pt plus 2pt minus 4pt}
\setlength{\belowdisplayskip}{10pt plus 2pt minus 4pt}
\setlength{\abovedisplayshortskip}{8pt plus 2pt minus 3pt}
\setlength{\belowdisplayshortskip}{8pt plus 2pt minus 3pt}
\setcounter{tocdepth}{1}
\setcounter{secnumdepth}{2}
\setlist{nosep,itemsep=0.25em,topsep=0.4em,leftmargin=1.6em}

% Code: single-spaced, breakable, long lines wrap.
\fvset{fontsize=\small,breaklines=true,breakanywhere=true,breakautoindent=true,breaksymbolleft={}}
\newtcolorbox{codebox}[1][]{
  enhanced jigsaw, breakable,
  colback=codebg, colframe=rulecol, boxrule=0.4pt, arc=1.5pt,
  left=6pt, right=6pt, top=4pt, bottom=4pt, boxsep=0pt,
  before skip=8pt, after skip=10pt,
  fontupper=\linespread{1.0}\selectfont,
  fonttitle=\sffamily\scriptsize\bfseries, coltitle=muted,
  toptitle=3pt, bottomtitle=3pt, lefttitle=6pt, righttitle=6pt,
  colbacktitle=codebg, boxed title style={colframe=rulecol},
  #1
}

% Grammar productions anchor.
\newcounter{gramrule}
\renewcommand{\thegramrule}{\arabic{gramrule}}
\newcommand{\gramlabel}[1]{\refstepcounter{gramrule}\label{#1}}

% Entry furniture.
\newcommand{\entryfield}[1]{\par\Needspace{5\baselineskip}\medskip\noindent{\sffamily\bfseries\small\color{accent}\MakeUppercase{#1}}\par\nopagebreak\smallskip}
\newenvironment{fitmath}{\[\adjustbox{max width=\linewidth}\bgroup$\displaystyle}{$\egroup\]}
\newcommand{\entryline}[2]{\par\begingroup\raggedright\noindent{\sffamily\bfseries\small\color{accent}\MakeUppercase{#1}}\enspace #2\par\endgroup}
\newcommand{\entrysub}[1]{\par\Needspace{4\baselineskip}\medskip\noindent{\sffamily\bfseries\small #1}\par\nopagebreak\smallskip}

% Headings.
\titleformat{\part}[display]{\centering\sffamily\bfseries\color{ink}}{\Large Part \thepart}{14pt}{\Huge}
\titleformat{\chapter}[display]{\sffamily\bfseries\color{ink}}{\large\color{muted}\thechapter}{4pt}{\Huge}[\vspace{4pt}{\color{rulecol}\titlerule[0.8pt]}]
\titlespacing*{\chapter}{0pt}{0pt}{20pt}
\titleformat{\section}{\Large\bfseries\sffamily\color{ink}}{\thesection}{0.6em}{}
\titlespacing*{\section}{0pt}{18pt}{6pt}
\titleformat{\subsection}{\large\bfseries\sffamily\color{ink}}{\thesubsection}{0.5em}{}
\titlespacing*{\subsection}{0pt}{14pt}{4pt}
\titleformat{\subsubsection}{\normalsize\bfseries\sffamily\color{ink}}{}{0em}{}
\titlespacing*{\subsubsection}{0pt}{10pt}{3pt}
\titleformat{\paragraph}[runin]{\bfseries\sffamily}{}{0em}{}
\renewcommand{\thepart}{\Roman{part}}
\renewcommand{\thesubsection}{\thesection.\arabic{subsection}}

% Running header: chapter on the left, book and live version on the right.
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{rulecol}\leaders\hrule height \headrulewidth\hfill}}
\fancyhead[L]{\sffamily\small\color{muted}\nouppercase{\leftmark}}
\fancyhead[R]{\sffamily\small\color{muted}The Faber Language Reference \textperiodcentered\ Faber @@VERSION@@}
\fancyfoot[C]{\sffamily\small\color{muted}\thepage}
\fancypagestyle{plain}{
  \fancyhf{}
  \renewcommand{\headrulewidth}{0.4pt}
  \fancyhead[R]{\sffamily\small\color{muted}The Faber Language Reference \textperiodcentered\ Faber @@VERSION@@}
  \fancyfoot[C]{\sffamily\small\color{muted}\thepage}
}
\renewcommand{\chaptermark}[1]{\markboth{#1}{}}
"""

FRONTMATTER = r"""
\begin{document}
\frontmatter
\begin{titlepage}
  \thispagestyle{empty}
  \centering
  \vspace*{0.18\textheight}
  {\sffamily\color{muted}\large Faber\par}
  \vspace{14pt}
  {\sffamily\bfseries\color{ink}\fontsize{34}{40}\selectfont The Faber Language\\[4pt] Reference\par}
  \vspace{18pt}
  {\color{rulecol}\rule{0.5\textwidth}{0.8pt}\par}
  \vspace{18pt}
  {\sffamily\Large Faber @@VERSION@@\par}
  \vspace{30pt}
  {\sffamily\color{muted}Reader locale: \texttt{@@LOCALE@@}\\[4pt] Generated @@DATE@@\par}
  \vfill
  {\sffamily\small\color{muted}Built from the released \texttt{faber} binary:\\
   language guide, construct reference, and formal grammar.\par}
\end{titlepage}

\chapter*{Colophon}
\thispagestyle{plain}
This book is generated, not edited. Part~I stitches the chapters embedded in the
\texttt{faber} binary (\texttt{faber skill read}). Parts~II and~III come from
\texttt{faber explain --export}: the constructs, their corpus-authored
explanations and examples, and every production of the reader grammar for the
\texttt{@@LOCALE@@} locale. Faber @@VERSION@@ produced all of it on @@DATE@@;
rebuild the book with a newer binary to refresh every part.

The text is set in Libertinus Serif; code and Faber glyphs are set in JuliaMono.
The PDF is compiled with XeTeX through Tectonic.

\tableofcontents
\mainmatter
"""

BACKMATTER = "\n\\end{document}\n"


def build_document(version: str, locale: str, date: str, font_dir: str, chapters: list[str], export: dict) -> str:
    """Assemble the full `.tex` from already-fetched inputs (no I/O)."""
    parts = [PREAMBLE, FRONTMATTER, "\\part{Language Guide}\n"]
    parts.extend(markdown_to_tex(chapter) for chapter in chapters)
    parts.append(construct_reference(export))
    parts.append(grammar_appendix(export.get("grammar", [])))
    parts.append(BACKMATTER)
    text = "\n".join(parts)
    return (
        text.replace("@@FONTDIR@@", font_dir)
        .replace("@@VERSION@@", escape_code(version))
        .replace("@@LOCALE@@", escape_code(locale))
        .replace("@@DATE@@", escape_code(date))
    )


# --------------------------------------------------------------------------
# Running faber and tectonic
# --------------------------------------------------------------------------


def run_faber(binary: str, *args: str) -> str:
    result = subprocess.run([binary, *args], capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise SystemExit(f"`{binary} {' '.join(args)}` failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


def check_font_dir(font_dir: Path) -> str:
    missing = [name for name in FONT_FILES if not (font_dir / name).is_file()]
    if missing:
        raise SystemExit(f"font directory {font_dir} lacks: {', '.join(missing)}")
    resolved = str(font_dir.resolve())
    if re.search(r"[\\{}#%$&^~]", resolved):
        raise SystemExit(f"font directory path contains TeX-special characters: {resolved}")
    return resolved


def generation_date() -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch and epoch.isdigit():
        moment = datetime.datetime.fromtimestamp(int(epoch), datetime.timezone.utc)
    else:
        moment = datetime.datetime.now(datetime.timezone.utc)
    return moment.date().isoformat()


def log_findings(log_text: str) -> tuple[list[str], list[str], list[str]]:
    """(missing glyphs, overfull boxes, undefined references) from a TeX log."""
    missing = sorted(set(re.findall(r"^Missing character: (.*)$", log_text, re.M)))
    overfull = re.findall(r"^Overfull \\hbox .*$", log_text, re.M)
    undefined = re.findall(r"^(?:LaTeX|pdfTeX|Package \w+) Warning: (?:Reference|Citation) .*undefined.*$", log_text, re.M)
    return missing, overfull, undefined


def compile_pdf(tex: str, out: Path, keep_tex: bool) -> int:
    if shutil.which("tectonic") is None:
        raise SystemExit("tectonic is not on PATH")
    with tempfile.TemporaryDirectory(prefix="faber-reference-") as work:
        source = Path(work) / "reference.tex"
        source.write_text(tex, encoding="utf-8")
        result = subprocess.run(
            ["tectonic", "--outdir", work, "--keep-logs", str(source)],
            capture_output=True, text=True, timeout=900,
        )
        log_path = Path(work) / "reference.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        if keep_tex:
            shutil.copyfile(source, out.with_suffix(".tex"))
        if result.returncode != 0:
            errors = [line for line in log_text.splitlines() if line.startswith("!")]
            tail = "\n".join(errors[:10]) or result.stderr[-2000:]
            raise SystemExit("tectonic failed:\n" + tail)
        missing, overfull, undefined = log_findings(log_text)
        shutil.copyfile(Path(work) / "reference.pdf", out)
    for glyph in missing:
        print(f"defect: missing glyph: {glyph}", file=sys.stderr)
    for line in undefined:
        print(f"defect: {line}", file=sys.stderr)
    for line in overfull:
        print(f"warning: {line}", file=sys.stderr)
    return 1 if missing or undefined else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build The Faber Language Reference PDF.")
    parser.add_argument("--faber", required=True, help="path to the faber binary")
    parser.add_argument("--out", required=True, help="PDF to write")
    parser.add_argument("--font-dir", default=os.environ.get("FABER_REFERENCE_FONT_DIR"),
                        help="directory holding the JuliaMono TTFs (default: $FABER_REFERENCE_FONT_DIR)")
    parser.add_argument("--keep-tex", action="store_true", help="also write the generated .tex beside the PDF")
    args = parser.parse_args(argv)
    if not args.font_dir:
        parser.error("--font-dir (or FABER_REFERENCE_FONT_DIR) is required")
    font_dir = check_font_dir(Path(args.font_dir))
    global MONO_COVERAGE
    MONO_COVERAGE = read_font_coverage(Path(font_dir) / "JuliaMono-Regular.ttf")

    version = parse_version(run_faber(args.faber, "--version"))
    export = json.loads(run_faber(args.faber, "explain", "--export"))
    chapters = [run_faber(args.faber, "skill", "read", skill, filename) for skill, filename in CHAPTER_SPECS]
    tex = build_document(version, export.get("locale", "en"), generation_date(), font_dir, chapters, export)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    status = compile_pdf(tex, out, args.keep_tex)
    print(f"wrote {out} (Faber {version}, {len(export.get('entries', []))} entries, "
          f"{len(export.get('grammar', []))} productions)")
    return status


if __name__ == "__main__":
    sys.exit(main())
