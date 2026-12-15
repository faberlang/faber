#!/usr/bin/env python3
"""Stage-1 static gate: enforce English diagnostic prose style in locale/en/pack.toml.

Checks every flat compiler diagnostic (`[EWI]nnnn`) against the rules in
docs/design/diagnostic-prose-style.md:
  1. Both `message` and `help` are present and non-empty.
  2. Both start lowercase (unless starting with a non-letter, `{placeholder}`,
     or an allowlisted proper noun / acronym).
  3. Neither ends with a trailing period `.`.
  4. Neither contains mid-field sentence splits (`. <Upper>` outside backticks
     and standard abbreviations like `e.g.`).
  5. Neither uses `'single'` quotes around code tokens, punctuation/glyphs, or
     `{placeholders}` (backticks only; char literals like `'a'`/`'?'` allowed).
  6. `message` does not carry inline imperative remedies after `;` and does not
     duplicate `help` verbatim; `help` is not placeholder boilerplate.
  7. Neither contains raw Latin keyword/type/intrinsic leaks outside
     `{placeholders}` or forbidden planning/roadmap strings.

Runtime `ERRnnn` rows remain exempt until aligned onto flat codes (#7578).
"""
from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PACK = ROOT / "locale" / "en" / "pack.toml"
FLAT_CODE_RE = re.compile(r"^[EWI][0-9]{4}$")

ALLOWED_UPPERCASE_STARTS = {
    "ABI",
    "AIR",
    "API",
    "ASCII",
    "AST",
    "BCP-47",
    "C",
    "C++",
    "C-style",
    "CLI",
    "CLIF",
    "COBOL",
    "CPU",
    "CUDA",
    "DNS",
    "EOF",
    "EVM",
    "Faber",
    "FFI",
    "FHIR",
    "FMIR",
    "Fortran",
    "GPU",
    "Go",
    "HIR",
    "HTTP",
    "Haskell",
    "I/O",
    "IEEE",
    "Inf",
    "JIT",
    "JSON",
    "JavaScript",
    "KIR",
    "LLVM",
    "Linux",
    "MIR",
    "MSL",
    "Metal",
    "NFKC",
    "NaN",
    "Norma",
    "Odin",
    "POSIX",
    "PTX",
    "Pascal",
    "Python",
    "RAM",
    "Rust",
    "SIMD",
    "SQL",
    "Swift",
    "TCP",
    "TLS",
    "TOML",
    "TypeScript",
    "URI",
    "URL",
    "UTF-16",
    "UTF-8",
    "Unicode",
    "Unix",
    "WAT",
    "WGSL",
    "Wasm",
    "WebAssembly",
    "Windows",
    "YAML",
    "Zig",
}

DIAG_CODE_TOKEN_RE = re.compile(r"^(?:[EWI][0-9]{4}|ERR[0-9]{3}|U\+[0-9A-F]{4,6})\b")

# Imperative remedy clause appended to a message after a semicolon.
INLINE_REMEDY_RE = re.compile(
    r";\s*(?:use|write|pass|remove|add|replace|declare|keep|move|change|prefer|select|call|choose|supply|give|make|put|run|avoid)\b",
    re.IGNORECASE,
)

# Mid-field sentence split outside backticks (excluding `e.g. `, `i.e. `, `vs. `).
SENTENCE_SPLIT_RE = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)\.\s+[A-Z]")

# Single-quoted multi-char tokens or single-char punctuation/operators/glyphs
# outside backticks. Genuine char literals like `'a'` or `'?'` stay allowed.
SINGLE_QUOTE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])'([^'\n]+)'(?![A-Za-z0-9_])")
SINGLE_QUOTE_PUNCT_GLYPHS = frozenset("[]()<>=:,;+-*/#@!~&|^%←→↦↤⇥⊥∴✓✗≡≢≠≤≥≼≽≺≻⊙⊘⋅÷∘∇¶∞")

FORBIDDEN_PLANNING_STRINGS = (
    "Phase 04",
    "EVM spike",
    "until momentum ships",
    "pair-destructuring default deferred",
    "`chorda`",
    ".tum()",
    "fix the AST construct for lowering",
    "clausurae",
)

# Raw Latin leaks in English diagnostics outside `{placeholders}` (explicitly
# curated unambiguous Latin-only Faber stems that are never valid English words).
LATIN_LEAK_RE = re.compile(
    r"\b("
    r"apud|accipe|bivalens|cede|clausura|crea|densata|discerne|donec|dum|ergo|"
    r"falsum|filum|finge|fixum|formata|fractus|functio|genus|iace|ignotum|"
    r"implet|implendum|incipit|insignatus|instans|intervallum|itera|lista|"
    r"littera|longitudo|magnitudo|memento|meus|mori|nihil|nondum|nucleum|"
    r"numerus|octetus|ordina|ordinata|pactum|perge|praefixum|promissum|"
    r"quodlibet|redde|reducta|rumpe|scrinium|secus|sermo|signatus|sparsa|"
    r"tabula|tempta|textus|tuus|varia|verum|Figura"
    r")\b"
)

# Short Latin keywords that are invalid when quoted or used as Faber syntax terms in `en`.
SHORT_LATIN_CODE_RE = re.compile(
    r"(?:`(?:de|ad|ex|est|si|cum|ut|qua|sed|vel|et|non|ego|sit)`"
    r"|\b(?:est non|de binds|(?:de|ex|ad)\s+(?:iteration|clause|binding|loop|destructuring|opener))\b)"
)


def strip_backticks(text: str) -> str:
    """Replace backticked spans with a neutral placeholder so prose checks skip code."""
    return re.sub(r"`[^`\n]*`", "<code>", text)


def strip_placeholders(text: str) -> str:
    """Remove `{...}` template placeholders (preserving `{{` literal braces)."""
    cleaned = text.replace("{{", "")
    return re.sub(r"\{[^{}]*\}", "", cleaned)


def leading_token(text: str) -> str:
    """Extract the opening word-like token for capitalization checking."""
    m = re.match(r"([A-Za-z][A-Za-z0-9+/\-]*)", text)
    return m.group(1) if m else ""


def check_pack(pack_data: dict) -> list[str]:
    """Return a list of style violations across all flat `[EWI]nnnn` diagnostics."""
    errors: list[str] = []
    diagnostics = pack_data.get("diagnostics") or {}

    for code in sorted(diagnostics):
        if not FLAT_CODE_RE.fullmatch(code):
            continue
        entry = diagnostics[code]
        if not isinstance(entry, dict):
            errors.append(f"{code}: diagnostic entry must be a TOML table")
            continue

        msg = entry.get("message")
        hlp = entry.get("help")

        if not isinstance(msg, str) or not msg.strip():
            errors.append(f"{code}.message: missing or empty")
            msg = ""
        if not isinstance(hlp, str) or not hlp.strip():
            errors.append(f"{code}.help: missing or empty")
            hlp = ""

        if msg and hlp and msg.strip() == hlp.strip():
            errors.append(f"{code}.help: duplicates message verbatim")

        for field, text in (("message", msg), ("help", hlp)):
            if not text:
                continue

            # 1. Leading capitalization
            if text[0].isupper():
                tok = leading_token(text)
                if tok not in ALLOWED_UPPERCASE_STARTS and not DIAG_CODE_TOKEN_RE.match(text):
                    errors.append(
                        f"{code}.{field}: starts with uppercase token {tok!r} (use lowercase fragment)"
                    )

            # 2. Trailing period
            if text.endswith("."):
                errors.append(f"{code}.{field}: ends with trailing period `.`")

            # 3. Balanced backticks
            if text.count("`") % 2 != 0:
                errors.append(f"{code}.{field}: has unbalanced backticks")

            # 4. Mid-field sentence split outside backticks
            outside_code = strip_backticks(text)
            if SENTENCE_SPLIT_RE.search(outside_code):
                errors.append(
                    f"{code}.{field}: contains multi-sentence split `. <Upper>` (join with `; `)"
                )

            # 5. Single-quoted code tokens or punctuation/glyphs outside backticks
            for token in SINGLE_QUOTE_TOKEN_RE.findall(outside_code):
                if len(token) >= 2:
                    errors.append(
                        f"{code}.{field}: uses single quotes around {token!r} (use backticks)"
                    )
                elif token in SINGLE_QUOTE_PUNCT_GLYPHS:
                    errors.append(
                        f"{code}.{field}: uses single quotes around token {token!r} (use backticks)"
                    )

            # 5. Forbidden planning/roadmap/boilerplate phrases
            for phrase in FORBIDDEN_PLANNING_STRINGS:
                if phrase in text:
                    errors.append(f"{code}.{field}: contains forbidden phrase {phrase!r}")

            # 6. Raw Latin keyword/type/intrinsic leaks outside placeholders
            no_ph = strip_placeholders(text)
            lat = LATIN_LEAK_RE.findall(no_ph)
            if lat:
                errors.append(
                    f"{code}.{field}: contains raw Latin token(s) {sorted(set(lat))} outside placeholders"
                )
            short_lat = SHORT_LATIN_CODE_RE.findall(no_ph)
            if short_lat:
                errors.append(
                    f"{code}.{field}: contains raw Latin code token(s) {sorted(set(short_lat))} outside placeholders"
                )

        # 7. Inline imperative remedy in message
        if msg and INLINE_REMEDY_RE.search(strip_backticks(msg)):
            errors.append(
                f"{code}.message: contains inline imperative remedy after `;` (move fix guidance to help)"
            )

    return errors


class PackShardError(ValueError):
    """A `diagnostics/*.toml` shard beside a `pack.toml` was refused."""


def load_pack_document(pack_path: Path) -> dict:
    """Load `pack.toml` and merge its sibling `diagnostics/*.toml` shards.

    Shards are read in sorted filename order and own `[diagnostics.*]` only,
    like the Rust loader. A repeated diagnostic code, any other top-level
    table, or an unreadable or malformed shard raises `PackShardError`.
    """
    with pack_path.open("rb") as fh:
        pack = tomllib.load(fh)
    shard_dir = pack_path.parent / "diagnostics"
    if pack_path.name != "pack.toml" or not shard_dir.is_dir():
        return pack
    diagnostics = pack.setdefault("diagnostics", {})
    for shard in sorted(shard_dir.glob("*.toml")):
        try:
            data = tomllib.loads(shard.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as err:
            raise PackShardError(f"{shard}: cannot read diagnostic shard ({err})") from err
        if any(key != "diagnostics" for key in data):
            foreign = sorted(key for key in data if key != "diagnostics")[0]
            raise PackShardError(
                f"{shard}: top-level [{foreign}] is not allowed; shards own [diagnostics.*] only"
            )
        rows = data.get("diagnostics", {})
        if not isinstance(rows, dict):
            raise PackShardError(
                f"{shard}: `diagnostics` must be a table of [diagnostics.<code>] rows"
            )
        for code, row in rows.items():
            if code in diagnostics:
                raise PackShardError(f"{shard}: repeats diagnostic code {code}")
            diagnostics[code] = row
    return pack


def check_cross_locale_pack(
    pack_data: dict,
    en_data: dict,
    locale_id: str,
    *,
    require_complete: bool = True,
) -> list[str]:
    """Return cross-pack violations for a non-English locale pack's `[EWI]nnnn` rows."""
    errors: list[str] = []
    en_diags = en_data.get("diagnostics") or {}
    own_diags = pack_data.get("diagnostics") or {}
    en_flat = {k for k in en_diags if FLAT_CODE_RE.fullmatch(k)}
    own_flat = {k for k in own_diags if FLAT_CODE_RE.fullmatch(k)}

    if require_complete:
        missing = sorted(en_flat - own_flat)
        if missing:
            sample = ", ".join(missing[:10])
            suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
            errors.append(f"[{locale_id}] missing {len(missing)} flat diagnostic(s): {sample}{suffix}")

    extra = sorted(own_flat - en_flat)
    if extra:
        sample = ", ".join(extra[:10])
        suffix = f" (+{len(extra) - 10} more)" if len(extra) > 10 else ""
        errors.append(f"[{locale_id}] extra flat diagnostic(s) absent from en: {sample}{suffix}")

    for code in sorted(own_flat):
        entry = own_diags[code]
        if not isinstance(entry, dict):
            errors.append(f"[{locale_id}] {code}: diagnostic entry must be a TOML table")
            continue

        msg = entry.get("message")
        hlp = entry.get("help")

        if not isinstance(msg, str) or not msg.strip():
            errors.append(f"[{locale_id}] {code}.message: missing or empty")
            msg = ""
        if not isinstance(hlp, str) or not hlp.strip():
            errors.append(f"[{locale_id}] {code}.help: missing or empty")
            hlp = ""

        if msg and hlp and msg.strip() == hlp.strip():
            errors.append(f"[{locale_id}] {code}.help: duplicates message verbatim")

        for field, text in (("message", msg), ("help", hlp)):
            if not text:
                continue
            if text.count("`") % 2 != 0:
                errors.append(f"[{locale_id}] {code}.{field}: has unbalanced backticks")
            outside_code = strip_backticks(text)
            for token in SINGLE_QUOTE_TOKEN_RE.findall(outside_code):
                if len(token) >= 2 or token in SINGLE_QUOTE_PUNCT_GLYPHS:
                    errors.append(
                        f"[{locale_id}] {code}.{field}: uses single quotes around {token!r} (use backticks)"
                    )

    return errors


def check_retired_debt_files(root: Path) -> list[str]:
    """Ensure absent-rows-budget.toml has zero debt and legacy-placeholder-baseline.toml is empty."""
    errors: list[str] = []
    budget_path = root / "locale" / "absent-rows-budget.toml"
    if budget_path.is_file():
        with open(budget_path, "rb") as fh:
            budget_data = tomllib.load(fh)
        for loc, val in sorted((budget_data.get("budget") or {}).items()):
            if val != 0:
                errors.append(
                    f"locale/absent-rows-budget.toml: {loc} budget is {val} (debt retired; must be 0)"
                )

    baseline_path = root / "locale" / "legacy-placeholder-baseline.toml"
    if baseline_path.is_file():
        with open(baseline_path, "rb") as fh:
            baseline_data = tomllib.load(fh)
        diffs = baseline_data.get("differences") or {}
        if diffs:
            errors.append(
                f"locale/legacy-placeholder-baseline.toml: must remain empty, found {sorted(diffs)}"
            )
    return errors


def check_all_packs(root: Path, *, strict_complete: bool = False) -> tuple[list[str], int, int]:
    """Check English prose style plus cross-pack invariants across all registered locales.

    Core packs (`en`, `la`) always require 100% flat diagnostic coverage.
    Translated packs always validate every present row and forbid extra/retired
    rows, while deferring missing rows to the periodic localization sweep unless
    `strict_complete=True`.
    """
    registry_path = root / "locale" / "registry.toml"
    with open(registry_path, "rb") as fh:
        registry = tomllib.load(fh)
    entries = registry.get("locales", [])
    locale_ids = [entry["id"] for entry in entries]
    roles = {
        entry["id"]: entry.get("role", "core" if entry["id"] in ("en", "la") else "translated")
        for entry in entries
    }

    en_data = load_pack_document(root / "locale" / "en" / "pack.toml")

    errors = check_pack(en_data)
    errors.extend(check_retired_debt_files(root))

    for loc in locale_ids:
        if loc == "en":
            continue
        pack_data = load_pack_document(root / "locale" / loc / "pack.toml")
        require_complete = strict_complete or roles.get(loc) == "core"
        errors.extend(
            check_cross_locale_pack(pack_data, en_data, loc, require_complete=require_complete)
        )

    flat_count = sum(
        1 for k in (en_data.get("diagnostics") or {}) if FLAT_CODE_RE.fullmatch(k)
    )
    return errors, len(locale_ids), flat_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pack",
        type=Path,
        default=DEFAULT_PACK,
        help="Path to English locale pack (default: locale/en/pack.toml).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Check English prose style plus cross-pack invariants across all registered packs.",
    )
    parser.add_argument(
        "--strict-complete",
        action="store_true",
        help="With --all: also fail when translated packs are missing flat diagnostics present in en.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root path for --all mode.",
    )
    args = parser.parse_args(argv)

    if args.all:
        errors, pack_count, flat_count = check_all_packs(
            args.root, strict_complete=args.strict_complete
        )
        if errors:
            for err in errors:
                print(err)
            print(f"check-diagnostic-prose-style: {len(errors)} violation(s) across {pack_count} pack(s)")
            return 1
        mode = "strict-complete" if args.strict_complete else "core-complete"
        print(f"check-diagnostic-prose-style: ok ({pack_count} packs, {flat_count} flat diagnostics, {mode})")
        return 0

    pack_data = load_pack_document(args.pack)

    errors = check_pack(pack_data)
    if errors:
        for err in errors:
            print(err)
        print(f"check-diagnostic-prose-style: {len(errors)} violation(s) in {args.pack}")
        return 1

    flat_count = sum(
        1 for k in (pack_data.get("diagnostics") or {}) if FLAT_CODE_RE.fullmatch(k)
    )
    print(f"check-diagnostic-prose-style: ok ({flat_count} flat diagnostics)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
