# -*- coding: utf-8 -*-
"""Split a `.fab` source into header, program and stream sections.

A Python port of `split_frontmatter` in crates/radix-module/src/driver/frontmatter.rs, enough for
scripts that read a corpus file: the header text (a legacy bare `+++` pair or a `+++ toml`
section), the program body, the `+++ <format> <stdin|stdout|stderr>` sections, the
`+++ sexp <hir|mir|kir> [sha256:<hex>]` IR sections, and the `+++ license <type>` sections (at
most one per distinct type). It validates the marker structure but not `base64` digests (an IR
digest word is validated, as a malformed one refuses the whole split). `render` writes the one
canonical layout.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from itertools import accumulate

STREAMS = ("stdin", "stdout", "stderr")
STREAM_FORMATS = ("text", "json", "jsonl", "base64")
# The compiler tiers an `+++ sexp <tier>` IR section may name.
SEXP_TIERS = ("hir", "mir", "kir")
# The roles a `+++ lean <role>` verification section may name.
LEAN_ROLES = ("model", "proof")
# One `+++ license <type>` marker's type word: a single SPDX-like identifier, as in
# `is_license_type` in frontmatter.rs.
_LICENSE_TYPE_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
# One optional IR-section digest word: `sha256:` plus 64 lowercase hex digits, as in
# `sha256_digest` in frontmatter.rs (the stream `base64` digests stay unvalidated here).
_SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

# The header key that carries a reject exemplum's diagnostic-token oracle
# (operator decision 2026-11-04): `diagnostics = ["CODE:issue", ...]` in the
# `+++ toml` header. It belongs to the corpus/compiler half of the header — the
# corpus runner reads only the `[case]` table and ignores it.
DIAGNOSTICS_KEY = "diagnostics"

# One reject-oracle token, in flat `[EWI]nnnn` form or any legacy `CODE:issue` shape:
# bare `E0412` / `CODE:issue`, rendered wrapper `error[E0412]` / `error[CODE:issue]`,
# or the runner's dotted rendering `error: CODE.issue`.
_DIAGNOSTIC_TOKEN_RE = re.compile(
    r"^(?:(?:error|warning|info)\[((?:[A-Z]+[0-9]+):[a-z0-9_]+|[EWI](?:000[1-9]|00[1-9][0-9]|0[1-9][0-9]{2}|[1-9][0-9]{3}))\]"
    r"|error:\s*((?:[A-Z]+[0-9]+)\.[a-z0-9_]+)"  # error: CODE.issue
    r"|((?:[A-Z]+[0-9]+):[a-z0-9_]+|[EWI](?:000[1-9]|00[1-9][0-9]|0[1-9][0-9]{2}|[1-9][0-9]{3})))$"
)


def canonical_diagnostic_token(raw: str) -> str | None:
    """The canonical `CODE:issue` form of one reject-oracle token line.

    `error[SEM010:x]` and `error: SEM010.x` normalize to `SEM010:x`; a bare
    `SEM010:x` is already canonical. `None` when the line is not a token: the
    caller refuses it rather than guessing (the sidecar comment lines never
    reach this function).
    """
    match = _DIAGNOSTIC_TOKEN_RE.match(raw.strip())
    if match is None:
        return None
    wrapper, dotted, bare = match.groups()
    if wrapper is not None:
        return wrapper
    if dotted is not None:
        code, _, issue = dotted.partition(".")
        return f"{code}:{issue}"
    return bare


def diagnostics_from_header(table: dict) -> list[str] | None:
    """The header's reject-oracle tokens in canonical form; `None` with no key.

    Each entry may carry one of the shapes the retired `.expected` sidecars
    wrote (`CODE:issue`, `error[CODE:issue]`, `error: CODE.issue`); entries are
    normalized to `CODE:issue`. Raises `ValueError` when the key is present but
    malformed (not a non-empty list of parseable tokens), so a gate can name the
    file and the reason; a caller that requires canonical storage additionally
    checks `token != entry` itself. Duplicates are collapsed preserving
    first-seen order: the sidecar checker tested each line independently, so a
    repeated token added no strictness beyond the first copy.
    """
    if DIAGNOSTICS_KEY not in table:
        return None
    raw = table[DIAGNOSTICS_KEY]
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            f'{DIAGNOSTICS_KEY} must be a non-empty list of "CODE:issue" strings'
        )
    tokens: list[str] = []
    for entry in raw:
        if not isinstance(entry, str):
            raise ValueError(f"{DIAGNOSTICS_KEY} entries must be strings, got {entry!r}")
        token = canonical_diagnostic_token(entry)
        if token is None:
            raise ValueError(
                f'{DIAGNOSTICS_KEY} entries must be "CODE:issue" tokens, got {entry!r}'
            )
        if token not in tokens:
            tokens.append(token)
    return tokens


class SplitError(Exception):
    """The file does not split into header, program and sections."""


@dataclass
class Section:
    stream: str
    marker: str
    content: str


@dataclass
class IrSection:
    """One `+++ sexp <tier> [sha256:<hex>]` payload, in file order."""

    tier: str
    marker: str
    # Digest hex without the `sha256:` prefix, when the marker carried one.
    digest: str | None
    content: str


@dataclass
class LeanSection:
    """One `+++ lean <model|proof>` payload, in file order."""

    role: str
    marker: str
    # Digest hex without the `sha256:` prefix, when a `model` marker carried one.
    digest: str | None
    content: str


@dataclass
class LicenseSection:
    """One `+++ license <type>` payload, in file order."""

    license_type: str
    marker: str
    content: str


@dataclass
class Parts:
    header: str | None
    body: str
    sections: list[Section] = field(default_factory=list)
    # The `+++ faber test` payload: compiled only by `faber test`, never part of
    # the program an importer or `faber run` sees. Empty body plus a test means
    # a test-only file (its first Faber section is the tests).
    test: str | None = None
    # IR sections in file order. Empty body with no test and IR present means an
    # IR-only file, which splits without a program.
    ir: list[IrSection] = field(default_factory=list)
    # The `+++ latex explain` documentation payload, when present.
    explain: str | None = None
    # Lean verification sections (`model` and `proof`) in file order.
    lean: list[LeanSection] = field(default_factory=list)
    # License sections in file order, at most one per distinct type.
    licenses: list[LicenseSection] = field(default_factory=list)


def classify_marker(text: str, line: int):
    """('bare'|'toml'|'latex-explain'|'faber'|'faber-test'|('stream', ...)|('sexp', tier, digest, marker)|('lean', role, digest, marker)|('license', type, marker)) for one `+++` line."""
    if text == "+++":
        return "bare"
    if not text.startswith("+++ "):
        raise SplitError(f"line {line}: malformed marker {text!r}")
    words = text[4:].split(" ")
    if any(not word or "\t" in word for word in words):
        raise SplitError(f"line {line}: malformed marker {text!r}")
    if words == ["toml"]:
        return "toml"
    if words == ["latex", "explain"]:
        return "latex-explain"
    if words[0] == "latex":
        raise SplitError(f"line {line}: unknown section {text!r}")
    if words == ["faber"]:
        return "faber"
    if words == ["faber", "test"]:
        return "faber-test"
    if words[0] == "sexp":
        # Mirrors `parse_sexp_marker` in frontmatter.rs: one tier word, then one
        # optional digest word and nothing else. A bad tier is an unknown name;
        # a bad or extra word is a malformed marker.
        tier = words[1] if len(words) > 1 else ""
        if tier not in SEXP_TIERS:
            if tier:
                raise SplitError(f"line {line}: unknown sexp tier {tier!r}")
            raise SplitError(f"line {line}: malformed marker {text!r}")
        digest = None
        if len(words) > 2:
            digest = words[2]
            if len(words) > 3 or _SHA256_DIGEST_RE.fullmatch(digest) is None:
                raise SplitError(f"line {line}: malformed marker {text!r}")
            digest = digest.removeprefix("sha256:")
        return ("sexp", tier, digest, text)
    if words[0] == "lean":
        role = words[1] if len(words) > 1 else ""
        if role not in LEAN_ROLES:
            if role:
                raise SplitError(f"line {line}: unknown lean section {role!r}")
            raise SplitError(f"line {line}: unknown section {text!r}")
        digest = None
        if role == "model" and len(words) > 2:
            digest = words[2]
            if len(words) > 3 or _SHA256_DIGEST_RE.fullmatch(digest) is None:
                raise SplitError(f"line {line}: malformed marker {text!r}")
            digest = digest.removeprefix("sha256:")
        elif role == "proof" and len(words) > 2:
            raise SplitError(f"line {line}: malformed marker {text!r}")
        return ("lean", role, digest, text)
    if words[0] == "license":
        # Mirrors `parse_license_marker` in frontmatter.rs: exactly one type word made of
        # `[A-Za-z0-9._+-]`. The type is no fixed vocabulary, so a bad word is a malformed
        # marker, never an unknown name.
        if len(words) != 2 or _LICENSE_TYPE_RE.fullmatch(words[1]) is None:
            raise SplitError(f"line {line}: malformed marker {text!r}")
        return ("license", words[1], text)
    if words[0] in ("toml", "faber"):
        raise SplitError(f"line {line}: {words[0]} takes no name")
    if words[0] not in STREAM_FORMATS or len(words) < 2 or words[1] not in STREAMS:
        raise SplitError(f"line {line}: unknown section {text!r}")
    return ("stream", words[0], words[1], text)


def content_end(source: str, start: int, end: int) -> int:
    """Drop exactly one empty line immediately before a marker (a separator, not content)."""
    chunk = source[start:end]
    if chunk.endswith("\r\n"):
        ending_len = 2
    elif chunk.endswith("\n"):
        ending_len = 1
    else:
        return end
    ending_start = end - ending_len
    line_start = source[start:ending_start].rfind("\n")
    line_start = start if line_start < 0 else start + line_start + 1
    line = source[line_start:ending_start].removesuffix("\r")
    return ending_start if not line else end


def physical_text(raw: str) -> str:
    """One physical line without its LF or CRLF ending."""
    return raw.removesuffix("\n").removesuffix("\r")


def skip_short_literal(text: str, start: int, quote: str) -> int:
    """Index of the `"…"` or `'…'` closing quote at `text[start]`, or the end of the line."""
    i = start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 1
        elif text[i] == quote:
            break
        i += 1
    return i


def marker_lines(lines: list[str], start_index: int = 0) -> list[tuple[int, str]]:
    """(line index, text) of every physical line that starts a section, as the Rust splitter sees them.

    A port of the literal tracking in `frontmatter.rs`: through a Faber section (the code before
    the first marker, `+++ faber`, `+++ faber test`, or the program a bare header pair closes on) a
    line starting with `+++` inside an open backtick template or `«…»` block string is payload.
    A backslash escapes the next character inside a backtick template and is payload inside `«…»`,
    which nests by balanced depth; `"…"` and `'…'` literals and `#` comments end at their line
    break. No other payload holds Faber literals, so none is tracked.
    """
    markers: list[tuple[int, str]] = []
    in_faber = True
    backtick = False
    depth = 0
    for index, raw in enumerate(lines):
        if index < start_index:
            continue
        text = physical_text(raw)
        if text.startswith("+++") and not (in_faber and (backtick or depth)):
            markers.append((index, text))
            in_faber = text in ("+++ faber", "+++ faber test") or (text == "+++" and index != start_index)
            backtick, depth = False, 0
            continue
        if not in_faber:
            continue
        i = 0
        while i < len(text):
            char = text[i]
            if backtick:
                if char == "\\":
                    i += 1
                elif char == "`":
                    backtick = False
            elif depth:
                if char == "«":
                    depth += 1
                elif char == "»":
                    depth -= 1
            elif char == "#":
                break
            elif char in "\"'":
                i = skip_short_literal(text, i, char)
            elif char == "`":
                backtick = True
            elif char == "«":
                depth = 1
            i += 1
    return markers


def split_source(source: str) -> Parts:
    """A port of `split_frontmatter`: header text, the program body, and the stream sections."""
    if source.startswith("﻿"):
        raise SplitError("byte order mark")
    if source.startswith("#!"):
        newline = source.find("\n")
        if newline < 0:
            return Parts(None, "")
        source = source[newline + 1 :]
    markers = []  # (kind, start, after_line, line_number)
    lines = source.splitlines(keepends=True)
    starts = [0, *accumulate(len(raw) for raw in lines)]
    for index, text in marker_lines(lines):
        markers.append((classify_marker(text, index + 1), starts[index], starts[index + 1], index + 1))
    if not markers:
        return Parts(None, source)

    header: str | None = None
    explain: tuple[int, int] | None = None
    program: tuple[int, int] | None = None
    test: tuple[int, int] | None = None
    sections: list[Section] = []
    ir: list[IrSection] = []
    lean: list[LeanSection] = []
    licenses: list[LicenseSection] = []
    first = markers[0]
    rest = markers
    if first[0] == "bare" and first[3] == 1:
        if len(markers) < 2:
            raise SplitError("unterminated legacy header")
        close = markers[1]
        if close[0] != "bare":
            raise SplitError(f"line {close[3]}: marker inside the legacy header")
        header = source[first[2] : content_end(source, first[2], close[1])]
        rest = markers[2:]
        end = content_end(source, close[2], rest[0][1]) if rest else len(source)
        program = (close[2], end)
        if not source[program[0] : program[1]].strip():
            raise SplitError("empty program")
    elif source[: first[1]].strip():
        program = (0, content_end(source, 0, first[1]))
    for index, (kind, begin, after, line) in enumerate(rest):
        end = content_end(source, after, rest[index + 1][1]) if index + 1 < len(rest) else len(source)
        if kind == "bare":
            raise SplitError(f"line {line}: stray bare marker")
        if kind == "toml":
            if line != 1:
                raise SplitError(f"line {line}: toml not on line 1")
            header = source[after:end]
        elif kind == "latex-explain":
            if explain is not None:
                raise SplitError(f"line {line}: duplicate latex explain")
            explain = (after, end)
        elif kind == "faber":
            if program is not None:
                raise SplitError(f"line {line}: duplicate program")
            if not source[after:end].strip():
                raise SplitError(f"line {line}: empty program")
            program = (after, end)
        elif kind == "faber-test":
            if test is not None:
                raise SplitError(f"line {line}: duplicate faber test")
            if not source[after:end].strip():
                raise SplitError(f"line {line}: empty test section")
            test = (after, end)
        elif kind[0] == "sexp":
            _tag, tier, digest, marker = kind
            if any(section.tier == tier for section in ir):
                raise SplitError(f"line {line}: duplicate sexp {tier} section")
            if not source[after:end].strip():
                raise SplitError(f"line {line}: empty sexp {tier} section")
            ir.append(IrSection(tier, marker, digest, source[after:end]))
        elif kind[0] == "lean":
            _tag, role, digest, marker = kind
            if any(section.role == role for section in lean):
                raise SplitError(f"line {line}: duplicate lean {role} section")
            if not source[after:end].strip():
                raise SplitError(f"line {line}: empty lean {role} section")
            lean.append(LeanSection(role, marker, digest, source[after:end]))
        elif kind[0] == "license":
            _tag, license_type, marker = kind
            if any(section.license_type == license_type for section in licenses):
                raise SplitError(f"line {line}: duplicate license {license_type} section")
            if not source[after:end].strip():
                raise SplitError(f"line {line}: empty license {license_type} section")
            licenses.append(LicenseSection(license_type, marker, source[after:end]))
        else:
            _tag, _format, stream, marker = kind
            if any(section.stream == stream for section in sections):
                raise SplitError(f"line {line}: duplicate {stream} section")
            sections.append(Section(stream, marker, source[after:end]))
    # Markers require at least one Faber section, program or test, unless they
    # include an IR section: an IR-only file is complete without a program.
    if program is None and test is None and not ir:
        raise SplitError("no program")
    explain_body = source[explain[0] : explain[1]] if explain is not None else None
    if program is None:
        test_body = source[test[0] : test[1]] if test is not None else None
        return Parts(header, "", sections, test_body, ir, explain_body, lean, licenses)
    test_body = source[test[0] : test[1]] if test is not None else None
    return Parts(header, source[program[0] : program[1]], sections, test_body, ir, explain_body, lean, licenses)


def render(parts: Parts) -> str:
    """The one layout: toml header, license sections in file order, sections in stdin/stdout/stderr
    order, IR sections in file order, program last.

    A body-less `Parts` has no program (a test-only or IR-only file has no
    `+++ faber` section), and an empty `+++ faber` is rejected as an empty
    program, so the program marker is written only when there is a body.
    """
    pieces: list[tuple[str, bool]] = []  # (text, is_base64)
    if parts.header is not None:
        header = parts.header
        if header and not header.endswith("\n"):
            header += "\n"
        pieces.append(("+++ toml\n" + header, False))
    for section in parts.licenses:
        content = section.content
        if content and not content.endswith("\n"):
            content += "\n"
        pieces.append((section.marker + "\n" + content, False))
    if parts.explain is not None:
        explain = parts.explain
        if explain and not explain.endswith("\n"):
            explain += "\n"
        pieces.append(("+++ latex explain\n" + explain, False))
    for section in sorted(parts.sections, key=lambda section: STREAMS.index(section.stream)):
        content = section.content
        if content and not content.endswith("\n"):
            content += "\n"
        pieces.append((section.marker + "\n" + content, section.marker.split(" ")[1] == "base64"))
    # The program and test pieces follow every piece above, so only the last IR section can be
    # the file's last: when neither exists it keeps its exact bytes, because a content newline
    # added to it would have no marker to drop it and would become content on the next split.
    followed = (1 if parts.body.strip() else 0) + (1 if parts.test is not None else 0)
    for index, section in enumerate(parts.ir):
        content = section.content
        final = followed == 0 and index == len(parts.ir) - 1
        if content and not content.endswith("\n") and not final:
            content += "\n"
        pieces.append((section.marker + "\n" + content, False))
    out = []
    for index, (text, is_base64) in enumerate(pieces):
        # A blank line after each text piece keeps the file readable; the section whitespace
        # rule ignores it, and a piece that already ends in one is left as it is.
        has_content = "\n" in text and text.split("\n", 1)[1] != ""
        final = followed == 0 and index == len(pieces) - 1
        if has_content and not final and not is_base64 and not text.endswith("\n\n"):
            text += "\n"
        out.append(text)
    if parts.body.strip():
        out.append("+++ faber\n" + parts.body)
    if parts.test is not None:
        test = parts.test
        if test and not test.endswith("\n"):
            test += "\n"
        out.append("+++ faber test\n" + test)
    for section in sorted(parts.lean, key=lambda section: LEAN_ROLES.index(section.role)):
        if out and not out[-1].endswith("\n\n"):
            out[-1] += "\n" if out[-1].endswith("\n") else "\n\n"
        content = section.content
        if content and not content.endswith("\n"):
            content += "\n"
        out.append(section.marker + "\n" + content)
    return "".join(out)


def header_table(parts: Parts) -> dict:
    """The parsed header, `{}` for a file without one; raises `tomllib.TOMLDecodeError`."""
    return tomllib.loads(parts.header) if parts.header else {}


def has_stream(source: str, stream: str) -> bool:
    """Whether `source` carries a section for `stream`; a file that does not split has none."""
    try:
        return any(section.stream == stream for section in split_source(source).sections)
    except SplitError:
        return False


def normalize_section_text(text: str) -> str:
    """The section whitespace rule of `normalize_section_text` in frontmatter.rs: CRLF reads as LF,
    trailing spaces and tabs go from every line, blank lines at either edge and the final newline
    are dropped. Indentation, interior spacing and interior blank lines are kept."""
    lines = [line.rstrip(" \t") for line in text.replace("\r\n", "\n").split("\n")]
    start = next((i for i, line in enumerate(lines) if line), len(lines))
    end = next((i + 1 for i in range(len(lines) - 1, -1, -1) if lines[i]), start)
    return "\n".join(lines[start:end])


def stream_text(source: str, stream: str) -> str | None:
    """The canonical text of a `text` section (normalized, one final newline, empty when blank),
    or `None` when the source has no such section or does not split."""
    try:
        sections = split_source(source).sections
    except SplitError:
        return None
    for section in sections:
        if section.stream == stream:
            text = normalize_section_text(section.content)
            return text + "\n" if text else ""
    return None
