#!/usr/bin/env python3
"""Audit grammar vocabulary against the lexer registry and language corpus.

Tier-1 drift check: active keyword spellings documented in the normative grammar
(`grammar/sources/source.fg`), registered in KEYWORD_SPECS, and represented in the
**in-tree** language corpus (`radix/corpus`).

**Law:** keyword coverage pulls only from the language truth: the normative
grammar in `grammar/sources/source.fg` and the in-tree corpus. Package fixtures are
build proofs, not language vocabulary.

Analysis-only by default; pass --strict to exit 1 when actionable drift remains.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Normative grammar source, in-tree.
EBNF = ROOT / "grammar" / "sources" / "source.fg"
KEYWORDS_RS = ROOT / "crates/radix-lexer/src/keywords.rs"
# Language keyword corpus — in-tree only (never examples/ or faber/).
EXEMPLA = ROOT / "corpus" / "reference"
# Retired spellings that need no exemplum of their own.
LEGACY_TERMS = {
    "ab pipeline",
    "==",
    "!=",
    "<=",
    ">=",
    "->",
    "===",
    "!==",
    "ubi",
}


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


# EBNF literals that are grammar/meta, not lexer vocabulary rows.
EBNF_META_LITERALS = {
    "_",
    "null",
    "nomen",
    "regex",
    "true",
    "false",
    "vacua",
}

# Annotation / CLI spellings tracked in EBNF position rules, not global keywords.
EBNF_ANNOTATION_LITERALS = {
    "@",
    "annotatio",
    # `@ radix backward "name"` directive word: claimed by exact spelling
    # after the compiler-reserved `@ radix` family, never a lexer keyword.
    "backward",
    # `@ radix contract "ordering"` directive word (design note): same exact-spelling
    # claim as `backward`, never a lexer keyword.
    "contract",
    # `@ faber kernel { suffix = "..." }` directive word: claimed by exact spelling
    # after `@ faber`, unlocalized in every reader locale.
    "kernel",
    "brevis",
    "cli",
    "cursor",
    "descriptio",
    "futura",
    "imperium",
    "interna",
    "json",
    "longum",
    "operandus",
    "optio",
    "publica",
    "protecta",
    "privata",
    "solum",
    "omitte",
    "metior",
    "tag",
    "target",
    "ubique",
    "visibilitas",
}

# Retired keywords the lexer keeps only so the parser can name the migration
# diagnostic (`generis`, en `static`: PARSE010 `static_decl_retired` at statement
# start, `static_member_retired` in a genus body). The grammar carries no
# production for them, so the EBNF owes them no literal.
RETIRED_KEYWORD_LITERALS = {
    "generis",
}

# Contextual or parser-owned spellings that may appear in EBNF without a global row.
EBNF_CONTEXTUAL_LITERALS = {
    "ab",
    "ceteri",
    "de",
    "ex",
    "filum",
    "decimalis",  # Built-in [types] surface used as a generic marker, not a lexer keyword.
    "fractus",  # Built-in [types] surface used as a generic marker, not a lexer keyword.
    "group",  # Exact-spelling parser-owned mode after `filum`, not a lexer keyword.
    "ordered",  # Exact-spelling parser-owned collective mode, not a lexer keyword.
    "in",
    "magnitudo",
    "ratio",
    "sponte",
    "summa",
    "ut",
}

# Live lexer rows the audit exempts from standalone-exempla coverage; each is
# covered via other corpus surfaces (e.g. compound forms) and a dedicated
# exemplum is deferred, not missing.
EXEMPLA_COVERAGE_EXEMPTIONS = {
    "iuncta",
}

# Global keywords documented under another exempla term or grouped surface.
EXEMPLA_CANONICAL_ALIASES = {
    # ergo and ∴ are role-split (statement body vs clausura); not aliases.
    "scribe": "nota",
}

# Glyphs/operators owned by scan.rs rather than KEYWORD_SPECS.
SCAN_GLYPH_LITERALS = {
    "∼",
    "¬",
    "⁇",
    "‥",
    "…",
    "←",
    "→",
    "↦",
    "⇐",
    "⇒",
    "⇥",
    "∴",
    "∪",
    "≡",
    "≢",
    "⊨",
    "⊭",
    "≤",
    "≥",
    "<",
    ">",
    "!",
    "![",
    "!(",
    "⊜",
    "∧",
    "∨",
    "⊻",
    "∷",
}


@dataclass(frozen=True)
class KeywordSpec:
    text: str
    active: bool
    scope: str
    category: str
    canonical: str | None


def parse_keyword_specs(text: str) -> list[KeywordSpec]:
    specs: list[KeywordSpec] = []
    marker = "KeywordSpec {"
    start = 0
    while True:
        begin = text.find(marker, start)
        if begin < 0:
            break
        depth = 0
        end = begin + len(marker) - 1
        while end < len(text):
            ch = text[end]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        body = text[begin : end + 1]
        text_match = re.search(r'text: "([^"]+)"', body)
        token_match = re.search(r"token_kind: (Some\(TokenKind::\w+\)|None)", body)
        scope_match = re.search(
            r'scope: KeywordScope::(\w+)(?:\s*\{\s*canonical:\s*"([^"]+)"\s*\})?',
            body,
        )
        category_match = re.search(r"category: (KeywordKind::\w+)", body)
        if text_match and token_match and scope_match and category_match:
            specs.append(
                KeywordSpec(
                    text=text_match.group(1),
                    active=token_match.group(1).startswith("Some"),
                    scope=scope_match.group(1),
                    category=category_match.group(1),
                    canonical=scope_match.group(2),
                )
            )
        start = end + 1
    return specs


def parse_ebnf_literals(text: str) -> set[str]:
    literals: set[str] = set()
    fenced = re.findall(r"```ebnf\n(.*?)```", text, re.S)
    if fenced:
        for block in fenced:
            for match in re.finditer(r"'([^']+)'", block):
                literals.add(match.group(1))
        return literals
    spec = importlib.util.spec_from_file_location(
        "grammar_pipeline_for_audit", ROOT / "scripta" / "grammar-pipeline.py"
    )
    assert spec and spec.loader
    gp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gp
    spec.loader.exec_module(gp)
    literals.update(gp.reserved_keywords(text))
    grammar = gp.parse_source(text, path=display_path(EBNF))
    for production in grammar.productions:
        for match in re.finditer(r"'([^']+)'", production.rhs):
            literals.add(match.group(1))
    return literals


def frontmatter_terms(files: list[Path]) -> set[str]:
    """Every `term` and every `explains` entry declared in exempla frontmatter."""
    terms: set[str] = set()
    for path in files:
        text = path.read_text(encoding="utf-8")
        # The header is the line-1 bare `+++` pair or a `+++ toml` section.
        if not text.startswith(("+++\n", "+++ toml\n")):
            continue
        start = text.find("\n") + 1
        for line in text[start : text.find("\n+++", start - 1)].splitlines():
            if line.startswith("term = "):
                terms.add(json.loads(line[len("term = ") :]))
            elif line.startswith("explains = "):
                terms.update(json.loads(line[len("explains = ") :]))
    return terms


def corpus_keyword_hits(keyword: str, files: list[Path]) -> list[str]:
    if keyword.isascii() and keyword.isalpha():
        pattern = re.compile(rf"(?<![\w]){re.escape(keyword)}(?![\w])")
    else:
        pattern = re.compile(re.escape(keyword))
    hits: list[str] = []
    for path in files:
        if pattern.search(path.read_text(encoding="utf-8")):
            hits.append(path.relative_to(EXEMPLA).as_posix())
    return hits


def exempla_covers(keyword: str, indexed_terms: set[str], fab_files: list[Path]) -> tuple[bool, str]:
    if keyword in EXEMPLA_COVERAGE_EXEMPTIONS:
        return True, "coverage exempt"

    alias = EXEMPLA_CANONICAL_ALIASES.get(keyword)
    if alias and alias in indexed_terms:
        return True, f"aliased to indexed term {alias!r}"

    if keyword in indexed_terms:
        return True, "indexed term"

    canonical = EXEMPLA / keyword / f"{keyword}.fab"
    if canonical.exists():
        return True, f"on-disk {display_path(canonical)}"

    hits = corpus_keyword_hits(keyword, fab_files)
    if hits:
        sample = hits[0] if len(hits) == 1 else f"{hits[0]} (+{len(hits) - 1} more)"
        return True, f"used in {sample}"

    return False, "no indexed term, canonical path, or corpus usage"


def is_checked_vocabulary(spec: KeywordSpec) -> bool:
    """An active registry row whose spelling the EBNF must carry as a literal.

    Every active row (`token_kind: Some`) is checked, except the two classes
    the audit already treats as outside lexer vocabulary on the EBNF side:
    annotation / CLI spellings (`EBNF_ANNOTATION_LITERALS`, tracked in EBNF
    position rules) and aliases (the canonical row's spelling carries the
    claim). There is no `Global` scope: no keyword is reserved everywhere, so
    scope never selects rows.
    """
    if not spec.active:
        return False
    if spec.category == "KeywordKind::Annotation" or spec.text in EBNF_ANNOTATION_LITERALS:
        return False
    if spec.text in RETIRED_KEYWORD_LITERALS:
        return False
    return spec.scope != "Alias"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when actionable drift remains (default: report only)",
    )
    args = parser.parse_args()

    keyword_specs = parse_keyword_specs(KEYWORDS_RS.read_text(encoding="utf-8"))
    if not keyword_specs:
        # Sanity floor: a 0-parse run means the registry regex is stale (e.g.
        # a renamed enum/field), not that vocabulary aligns. Never be quiet.
        print(
            f"FATAL: parsed 0 KeywordSpec rows from {display_path(KEYWORDS_RS)} — "
            "registry regex no longer matches the lexer source",
            file=sys.stderr,
        )
        return 1
    registry_texts = {spec.text for spec in keyword_specs}
    active_registry = {spec.text for spec in keyword_specs if spec.active}
    checked_active = {spec.text for spec in keyword_specs if is_checked_vocabulary(spec)}

    ebnf_literals = parse_ebnf_literals(EBNF.read_text(encoding="utf-8"))
    legacy_terms = LEGACY_TERMS | EXEMPLA_COVERAGE_EXEMPTIONS
    fab_files = sorted(EXEMPLA.rglob("*.fab"))
    indexed_terms = frontmatter_terms(fab_files)

    ebnf_keyword_literals = {
        lit
        for lit in ebnf_literals
        if re.fullmatch(r"[a-z][a-z0-9]*", lit)
        and lit not in EBNF_META_LITERALS
        and lit not in EBNF_ANNOTATION_LITERALS
        and lit not in EBNF_CONTEXTUAL_LITERALS
    }

    registry_missing_ebnf = sorted(checked_active - ebnf_literals - legacy_terms)
    ebnf_missing_registry = sorted(
        lit for lit in ebnf_keyword_literals if lit not in registry_texts
    )

    exempla_gaps: list[tuple[str, str]] = []
    for keyword in sorted(checked_active):
        if keyword in legacy_terms:
            continue
        covered, reason = exempla_covers(keyword, indexed_terms, fab_files)
        if not covered:
            exempla_gaps.append((keyword, reason))

    print("=== EBNF vocabulary audit ===")
    print(f"keyword specs: {len(keyword_specs)} ({len(active_registry)} active, {len(checked_active)} checked against EBNF)")
    print(f"ebnf quoted literals: {len(ebnf_literals)} ({len(ebnf_keyword_literals)} latin keyword-like)")
    print(f"exempla indexed terms: {len(indexed_terms)} ({len(fab_files)} .fab files)")
    print()

    issue_count = 0

    def report_section(title: str, items: list[str], *, note: str | None = None) -> None:
        nonlocal issue_count
        print(f"--- {title} ---")
        if items:
            issue_count += len(items)
            for item in items:
                print(f"  - {item}")
        else:
            print("  (none)")
        if note:
            print(f"  note: {note}")
        print()

    report_section(
        "Active lexer keywords missing from EBNF.md",
        registry_missing_ebnf,
        note="Live KeywordSpec rows (token_kind set); annotation and alias rows are excluded by policy.",
    )
    report_section(
        "EBNF latin literals missing from KEYWORD_SPECS",
        ebnf_missing_registry,
        note="Annotation/contextual/meta literals are excluded by policy.",
    )
    report_section(
        "Active keywords missing exempla coverage",
        [f"{kw} ({reason})" for kw, reason in exempla_gaps],
        note="Checks frontmatter terms, <kw>/<kw>.fab, corpus usage, and canonical aliases.",
    )

    informational: list[str] = []
    contextual_active = sorted(
        spec.text for spec in keyword_specs if spec.active and spec.scope == "Contextual"
    )
    if contextual_active:
        informational.append(
            "contextual lexer keywords: " + ", ".join(contextual_active[:12])
            + (f" (+{len(contextual_active) - 12} more)" if len(contextual_active) > 12 else "")
        )
    annotation_rows = sorted(
        spec.text for spec in keyword_specs if spec.scope == "Annotation" or spec.category == "Annotation"
    )
    if annotation_rows:
        informational.append("annotation registry rows: " + ", ".join(annotation_rows))
    glyph_only = sorted(ebnf_literals & SCAN_GLYPH_LITERALS - active_registry)
    if glyph_only:
        informational.append(
            "ebnf glyphs owned by scan.rs (not KEYWORD_SPECS): " + ", ".join(glyph_only[:10])
            + (f" (+{len(glyph_only) - 10} more)" if len(glyph_only) > 10 else "")
        )

    print("--- Informational ---")
    if informational:
        for line in informational:
            print(f"  - {line}")
    else:
        print("  (none)")
    print()

    if issue_count:
        print(f"summary: {issue_count} actionable item(s)")
        return 1 if args.strict else 0

    if not checked_active:
        # Sanity floor: both registry->EBNF sections iterate `checked_active`;
        # an empty set would make them pass vacuously (defect audit design note).
        print(
            "FATAL: no active registry rows are checked against EBNF — "
            "the registry->EBNF direction would pass vacuously",
            file=sys.stderr,
        )
        return 1

    print("summary: vocabulary surfaces align under current policy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
