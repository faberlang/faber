#!/usr/bin/env python3
"""Scaffold, validate, and report on Faber reader locale packs.

Stdlib-only helper (Python 3.11+) for onboarding and auditing reader packs under
`locale/<id>/`. Works alongside `scripta/check-locale-pack-parity` and the
`radix-module` completeness suites.

Staged packs live under `locale/staging/<id>/` with their `[diagnostics.*]` rows
split across the canonical shard files `diagnostics/<shard>.toml` (see
`DIAGNOSTIC_SHARDS`). No registered-pack gate reads that tree: every one of them
globs `locale/*/pack.toml`, and `locale/staging/` owns no `pack.toml`.

Subcommands:
  validate [<id> ... | --all] [--root <dir>] [--report-underscores] [--strict-parity]
          [--strict-intrinsics] [--staged] [--surface-only]
      Checks by default:
        - `[pack].id` matches directory name
        - `[keywords]` and `[types]` key parity against `en` for core packs
          (`en`, `la`, respecting `locale/pack-parity-baseline.toml`); translated
          packs defer missing surface rows until `--strict-parity` (or `--staged`),
          while always rejecting unknown/extra keys
        - NFKC identifier validity across `[keywords]`, `[types]`, `[intrinsics]`
        - Pairwise distinctness across `[keywords]`, `[types]`, and `[intrinsics]`
        - Single-script purity (catching mixed Latin/Cyrillic or other script
          accidents; pre-existing legacy debt in `hi` is explicitly baselined)
        - Runtime diagnostic `{placeholder}` parity against `en` (pre-existing
          legacy rows are explicitly baselined; any new pack gets zero exemptions)
      `--staged` validates `locale/staging/<id>/` instead and additionally requires
      exact diagnostic coverage of `en` (every code once, every field, exact
      `{placeholder}` parity, prose style, and no verbatim English field unless
      listed in `locale/identical-to-en/<id>.toml`). `--surface-only` drops every
      diagnostic check: `[pack]`, `[llm]`, `[keywords]`, `[types]`,
      `[intrinsics]`, identifier validity, script purity, pairwise distinctness,
      deprecated tables, and `en` key parity only.

  pending [<id> ... | --all] [--root <dir>] [--json] [--fail-if-pending]
      Lists every surface row (`keywords`, `types`, `intrinsics`), diagnostic
      code (`message`/`help` + target shard), and invalid locale glossary substitution
      render needed to bring translated packs into full parity with `en`/`la`.
      Use `--json` for a machine-readable translation queue and `--fail-if-pending`
      as the sweep/release zero-pending gate.

  prune [<id> ... | --all] [--root <dir>] [--write]
      Mechanically removes retired/orphaned `[diagnostics.*]` blocks and
      `[keywords]`/`[types]`/`[intrinsics]` keys absent from `en`/`la` across
      translated packs (including `diagnostics/*.toml` shards). Dry-run by default;
      pass `--write` to update files in place.

  extract-shard <shard> [--out <path>] [--root <dir>]
      Prints (or writes) the exact `locale/en/pack.toml` `[diagnostics.*]` rows
      owned by `<shard>` as clean TOML, so a shard is authored without reading
      the full English pack.

  validate-shard <id> <shard> [--staged] [--root <dir>]
      Validates `locale/[staging/]<id>/diagnostics/<shard>.toml` against the
      English slice: `[diagnostics.*]` only, exact code and field coverage,
      exact `{placeholder}` parity, the cross-locale prose rules of
      `scripta/check-diagnostic-prose-style.py`, and no verbatim English field
      unless it is exempted in `locale/identical-to-en/<id>.toml`.

  scaffold <id> [--root <dir>] [--force] [--staged]
      Generates starter files for a new locale `<id>`:
        - locale/<id>/pack.toml
        - locale/<id>/reader-locale.md
        - locale/<id>/exemplars/salve-munde.<id>.fab
        - locale/identical-to-en/<id>.toml
        - native/norma/locale/<id>/pack.toml
        - corpus/product/reader-locale/<id>/faber.toml
      With `--staged`, writes the starter under `locale/staging/<id>/` only
      (`pack.toml` without diagnostic rows, `reader-locale.md`, the exemplar,
      and an empty `diagnostics/` directory) and leaves `locale/registry.toml`,
      `locale/identical-to-en/`, `native/norma/locale/`, and the corpus alone.

  report [<id> ... | --all] [--root <dir>]
      Prints a compact per-pack table of surface counts, underscore counts,
      and translated vs. absent diagnostic fields.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import re
import sys
import tomllib
import unicodedata
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Canonical diagnostic shard buckets. Range buckets own `[E]nnnn` by number and
# the last bucket owns everything else (`E1750+`, `ERRnnn`, `Innnn`, `Wnnnn`,
# and any other code), so every diagnostic code maps to exactly one shard.
# Membership is derived from `locale/en/pack.toml` at run time: a new code lands
# in its bucket without a change here.
DIAGNOSTIC_SHARD_RANGES: tuple[tuple[str, int, int], ...] = (
    ("01-E0001-E0249", 1, 249),
    ("02-E0250-E0499", 250, 499),
    ("03-E0500-E0749", 500, 749),
    ("04-E0750-E0999", 750, 999),
    ("05-E1000-E1249", 1000, 1249),
    ("06-E1250-E1499", 1250, 1499),
    ("07-E1500-E1749", 1500, 1749),
)
DIAGNOSTIC_SHARD_CATCH_ALL = "08-E1750-plus-I-W-ERR"
DIAGNOSTIC_SHARDS: tuple[str, ...] = tuple(
    name for name, _low, _high in DIAGNOSTIC_SHARD_RANGES
) + (DIAGNOSTIC_SHARD_CATCH_ALL,)
FLAT_E_CODE_RE = re.compile(r"E[0-9]{4}")
STAGING_DIRNAME = "staging"
TOML_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")

# Canonical keyword pairs permitted to share the exact same canonical spelling
# (matches `validate_unique_spellings` in crates/radix-semantic/src/locale.rs).
SHARED_CANONICAL_KEYWORD_PAIRS = (
    frozenset(("varia", "in")),
    frozenset(("ante", "scan_exclusive")),
    frozenset(("usque", "scan_inclusive")),
    # The annotation attachment target and contextual field type head occupy disjoint slots.
    frozenset(("field", "ager")),
)

# Cross-family intrinsic pairs permitted to share a spelling (disjoint receiver
# families: Lista, Regex and Textus for `find`, Copia vs Intervallum for `union`,
# Littera vs Textus/Numeric for `upper`/`lower`, Sermo vs Regex Match for
# `fini`/`terminus`, Lista vs Tensor for `extende`/`expande`).
SHARED_CANONICAL_INTRINSIC_PAIRS = (
    frozenset(("reperta", "inventa")),
    frozenset(("reperi", "reperta")),
    frozenset(("reperi", "inventa")),
    frozenset(("unio", "union")),
    frozenset(("upper", "maior")),
    frozenset(("upper", "maiuscula")),
    frozenset(("lower", "minor")),
    frozenset(("lower", "minuscula")),
    frozenset(("fini", "terminus")),
    frozenset(("extende", "expande")),
)

# Shrink-only baseline for pre-existing mixed-script spellings in legacy packs.
# New packs receive zero exemptions.
LEGACY_MIXED_SCRIPT_EXEMPTIONS: set[tuple[str, str, str]] = {
    ("hi", "keywords", "postparabit"),
    ("hi", "keywords", "praeparabit"),
}

# Sibling gates imported on first use by `prose_style_rules()` and
# `has_translatable_prose()`.
_PROSE_STYLE_RULES = None
_PACK_PARITY_GATE = None


def load_legacy_placeholder_differences(
    root: Path,
) -> dict[str, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]]:
    """Return {locale_id: {label: (missing_tuple, extra_tuple)}} from the shrink-only baseline."""
    path = root / "locale" / "legacy-placeholder-baseline.toml"
    if not path.is_file():
        return {}
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    out: dict[str, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {}
    for loc, entries in (data.get("differences") or {}).items():
        if not isinstance(entries, dict):
            continue
        loc_map: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        for label, diff in entries.items():
            if not isinstance(diff, dict):
                continue
            missing = tuple(sorted(str(x) for x in (diff.get("missing") or [])))
            extra = tuple(sorted(str(x) for x in (diff.get("extra") or [])))
            loc_map[str(label)] = (missing, extra)
        out[str(loc)] = loc_map
    return out

# Template placeholder parser matching radix-semantic's diagnostic template syntax:
#   - `{{` escapes a literal `{`
#   - `{?name|prefix|suffix}` optional fragment referencing `name`
#   - `{name}` named placeholder
PLACEHOLDER_RE = re.compile(r"\{\{|\{\?([A-Za-z_][A-Za-z0-9_]*)\|[^}]*\}|\{([A-Za-z_][A-Za-z0-9_]*)\}")


def toml_str(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def load_registry_entries(root: Path) -> list[dict]:
    registry_path = root / "locale" / "registry.toml"
    if not registry_path.is_file():
        return []
    with registry_path.open("rb") as fh:
        data = tomllib.load(fh)
    return list(data.get("locales", []))


def load_registry_ids(root: Path) -> list[str]:
    return [entry["id"] for entry in load_registry_entries(root)]


def load_core_ids(root: Path) -> set[str]:
    entries = load_registry_entries(root)
    if not entries:
        return {"en", "la"}
    return {entry["id"] for entry in entries if entry.get("role") == "core"}


def load_translated_ids(root: Path) -> list[str]:
    entries = load_registry_entries(root)
    if not entries:
        return sorted(
            p.parent.name
            for p in (root / "locale").glob("*/pack.toml")
            if p.parent.name not in ("en", "la")
        )
    return [entry["id"] for entry in entries if entry.get("role") == "translated"]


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


def locale_dir(root: Path, locale_id: str, *, staged: bool = False) -> Path:
    """`locale/<id>/`, or `locale/staging/<id>/` for a staged pack."""
    base = root / "locale" / STAGING_DIRNAME if staged else root / "locale"
    return base / locale_id


def load_pack(root: Path, locale_id: str) -> dict:
    pack_path = root / "locale" / locale_id / "pack.toml"
    return load_pack_document(pack_path)


def shard_for_code(code: str) -> str:
    """Return the one canonical shard that owns diagnostic `code`."""
    if FLAT_E_CODE_RE.fullmatch(code):
        number = int(code[1:])
        for name, low, high in DIAGNOSTIC_SHARD_RANGES:
            if low <= number <= high:
                return name
    return DIAGNOSTIC_SHARD_CATCH_ALL


def partition_diagnostic_codes(codes: Iterable[str]) -> dict[str, list[str]]:
    """Return `{shard: sorted codes}` for every shard; the buckets partition `codes`."""
    buckets: dict[str, list[str]] = {name: [] for name in DIAGNOSTIC_SHARDS}
    for code in codes:
        buckets[shard_for_code(code)].append(code)
    return {name: sorted(rows) for name, rows in buckets.items()}


def shard_codes(pack: dict, shard: str) -> list[str]:
    """Return the sorted diagnostic codes of `pack` owned by `shard`."""
    if shard not in DIAGNOSTIC_SHARDS:
        raise ValueError(f"unknown shard {shard!r}; expected one of {', '.join(DIAGNOSTIC_SHARDS)}")
    return partition_diagnostic_codes((pack.get("diagnostics") or {}).keys())[shard]


def diagnostic_shard_path(root: Path, locale_id: str, shard: str, *, staged: bool = False) -> Path:
    return locale_dir(root, locale_id, staged=staged) / "diagnostics" / f"{shard}.toml"


def toml_key(key: str) -> str:
    return key if TOML_BARE_KEY_RE.fullmatch(key) else toml_str(key)


def render_toml_table(path: str, table: dict) -> list[str]:
    """Render one `[path]` table of string/list-of-string rows, nested tables last."""
    lines = [f"[{path}]"]
    for key, value in table.items():
        if isinstance(value, dict):
            continue
        if isinstance(value, list):
            if not all(isinstance(item, str) for item in value):
                raise ValueError(f"{path}.{key}: expected a list of strings")
            rendered = ", ".join(toml_str(item) for item in value)
            lines.append(f"{toml_key(str(key))} = [{rendered}]")
        elif isinstance(value, str):
            lines.append(f"{toml_key(str(key))} = {toml_str(value)}")
        else:
            raise ValueError(f"{path}.{key}: expected a string, got {type(value).__name__}")
    for key, value in table.items():
        if isinstance(value, dict):
            for name, subrow in value.items():
                if not isinstance(subrow, dict):
                    raise ValueError(f"{path}.{key}.{name}: expected a table")
                lines.append("")
                lines.extend(render_toml_table(f"{path}.{toml_key(str(key))}.{toml_key(str(name))}", subrow))
    return lines


def extract_shard_toml(root: Path, shard: str) -> str:
    """Return the exact `[diagnostics.*]` rows `shard` owns in `locale/en/pack.toml` as TOML."""
    en_diagnostics = load_pack(root, "en").get("diagnostics") or {}
    codes = shard_codes({"diagnostics": en_diagnostics}, shard)
    lines = [
        f"# Diagnostic shard `{shard}`: the {len(codes)} `[diagnostics.*]` rows of",
        "# `locale/en/pack.toml` this shard owns. Translate every row into",
        f"# `locale/staging/<id>/diagnostics/{shard}.toml`, keeping each code, field",
        "# and `{placeholder}` exactly; validate with `locale-pack-tool.py validate-shard`.",
        "",
    ]
    for code in codes:
        lines.extend(render_toml_table(f"diagnostics.{toml_key(code)}", en_diagnostics[code]))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def load_intended_omissions(root: Path) -> set[tuple[str, str, str]]:
    baseline_path = root / "locale" / "pack-parity-baseline.toml"
    if not baseline_path.is_file():
        return set()
    with baseline_path.open("rb") as fh:
        data = tomllib.load(fh)
    omissions: set[tuple[str, str, str]] = set()
    for pack_id, sections in data.get("intended_omissions", {}).items():
        for section, keys in sections.items():
            for key in keys:
                omissions.add((pack_id, section, key))
    return omissions


def extract_spellings(value: object) -> tuple[str, list[str]]:
    """Return (canonical, aliases) from a string or `{ canonical, aliases }` row."""
    if isinstance(value, str):
        return value, []
    if isinstance(value, dict):
        canonical = str(value.get("canonical", ""))
        aliases = [str(a) for a in value.get("aliases", [])]
        return canonical, aliases
    return "", []


def is_valid_nfkc_identifier(spelling: str) -> tuple[bool, str | None]:
    if not spelling:
        return False, "empty spelling"
    normalized = unicodedata.normalize("NFKC", spelling)
    if not normalized:
        return False, "empty after NFKC normalization"
    if any(ch.isspace() for ch in normalized):
        return False, "contains whitespace"
    first = normalized[0]
    first_cat = unicodedata.category(first)
    if first != "_" and not first_cat.startswith("L"):
        return False, f"invalid identifier start {first!r} ({first_cat})"
    for ch in normalized[1:]:
        cat = unicodedata.category(ch)
        if ch != "_" and not (cat.startswith(("L", "N", "M"))):
            return False, f"invalid identifier char {ch!r} ({cat})"
    return True, None


def char_script_family(ch: str) -> str | None:
    """Coarse Unicode script family for catching accidental mixed-script tokens."""
    if ch == "_" or unicodedata.category(ch).startswith(("N", "M", "P", "S", "Z")):
        return None
    name = unicodedata.name(ch, "")
    for script in (
        "LATIN",
        "CYRILLIC",
        "GREEK",
        "ARABIC",
        "DEVANAGARI",
        "THAI",
        "CJK",
        "HIRAGANA",
        "KATAKANA",
        "HANGUL",
        "HEBREW",
    ):
        if script in name:
            return script
    return None


# UTS #39 Japanese script group: Kanji + Kana is one writing system, not a mix.
JAPANESE_SCRIPT_GROUP = frozenset({"CJK", "HIRAGANA", "KATAKANA"})


def mixed_scripts(spelling: str) -> list[str]:
    scripts: set[str] = set()
    for ch in spelling:
        family = char_script_family(ch)
        if family is not None:
            scripts.add(family)
    systems: set[str] = scripts - JAPANESE_SCRIPT_GROUP
    if not JAPANESE_SCRIPT_GROUP.isdisjoint(scripts):
        systems.add("JAPANESE")
    if len(systems) >= 2:
        return sorted(scripts)
    return []


def extract_placeholders(template: str) -> set[str]:
    names: set[str] = set()
    for match in PLACEHOLDER_RE.finditer(template):
        if match.group(1):
            names.add(match.group(1))
        elif match.group(2):
            names.add(match.group(2))
    return names


def iter_diagnostic_fields(pack: dict) -> dict[tuple[str, str | None, str], str]:
    """Return {(code, issue_or_none, field_name): text} for all diagnostic templates."""
    fields: dict[tuple[str, str | None, str], str] = {}
    for code, entry in (pack.get("diagnostics") or {}).items():
        if not isinstance(entry, dict):
            continue
        for field in ("message", "help"):
            val = entry.get(field)
            if isinstance(val, str):
                fields[(code, None, field)] = val
        for issue, issue_entry in (entry.get("issues") or {}).items():
            if not isinstance(issue_entry, dict):
                continue
            for field in ("message", "help"):
                val = issue_entry.get(field)
                if isinstance(val, str):
                    fields[(code, issue, field)] = val
    return fields


def flatten_diagnostic_row(code: str, row: object) -> tuple[dict[tuple[str, str | None, str], object], list[str]]:
    """Return ({(code, issue_or_none, field): value}, errors) for one `[diagnostics.<code>]` row.

    Unlike `iter_diagnostic_fields`, every `message`/`help`/`issues.*` value is
    kept whatever its type, so an empty or non-string value is reported rather
    than skipped; any other key is an error.
    """
    if not isinstance(row, dict):
        return {}, [f"{code}: diagnostic row must be a table"]
    fields: dict[tuple[str, str | None, str], object] = {}
    errors: list[str] = []
    for key, value in row.items():
        if key in ("message", "help", "complexity_labels"):
            fields[(code, None, str(key))] = value
        elif key == "issues":
            if not isinstance(value, dict):
                errors.append(f"{code}.issues: must be a table of [diagnostics.{code}.issues.<name>] rows")
                continue
            for issue, issue_row in value.items():
                if not isinstance(issue_row, dict):
                    errors.append(f"{code}.issues.{issue}: must be a table")
                    continue
                for issue_key, issue_value in issue_row.items():
                    if issue_key in ("message", "help"):
                        fields[(code, str(issue), str(issue_key))] = issue_value
                    else:
                        errors.append(
                            f"{code}.issues.{issue}.{issue_key}: unknown field (only `message` and `help`)"
                        )
        else:
            errors.append(
                f"{code}.{key}: unknown field (only `message`, `help`, `complexity_labels` and `issues`)"
            )
    return fields, errors


def diagnostic_field_label(key: tuple[str, str | None, str]) -> str:
    code, issue, field = key
    return f"{code}.issues.{issue}.{field}" if issue is not None else f"{code}.{field}"


def load_scripta_module(name: str, filename: str):
    """Import a sibling `scripta/` file (hyphenated or extensionless) by path."""
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().with_name(filename)
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


def prose_style_rules():
    """The cross-locale prose rules of `scripta/check-diagnostic-prose-style.py`.

    Imported once so a shard is judged by the gate's own `strip_backticks`,
    single-quote token regex and glyph set rather than a copy of them.
    """
    global _PROSE_STYLE_RULES
    if _PROSE_STYLE_RULES is None:
        _PROSE_STYLE_RULES = load_scripta_module("check_diagnostic_prose_style", "check-diagnostic-prose-style.py")
    return _PROSE_STYLE_RULES


def has_translatable_prose(text: str) -> bool:
    """`scripta/check-locale-pack-parity`'s test for prose that must be translated.

    Imported from the gate so both agree on what counts as a verbatim English
    leftover (pure-placeholder rows such as `{detail}` are not).
    """
    global _PACK_PARITY_GATE
    if _PACK_PARITY_GATE is None:
        _PACK_PARITY_GATE = load_scripta_module("check_locale_pack_parity", "check-locale-pack-parity")
    return bool(_PACK_PARITY_GATE.has_translatable_prose(text))


def load_identical_to_en_exemptions(root: Path, locale_id: str) -> set[tuple[str, str | None, str]]:
    """Return `{(code, issue_or_none, field)}` exempted in `locale/identical-to-en/<id>.toml`."""
    path = root / "locale" / "identical-to-en" / f"{locale_id}.toml"
    if not path.is_file():
        return set()
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    exemptions: set[tuple[str, str | None, str]] = set()
    for entry in data.get("entry", []):
        if not isinstance(entry, dict) or entry.get("pack") != locale_id:
            continue
        code, field = entry.get("code"), entry.get("field")
        if isinstance(code, str) and isinstance(field, str):
            issue = entry.get("issue")
            exemptions.add((code, issue if isinstance(issue, str) else None, field))
    return exemptions


def validate_diagnostic_rows(
    en_diagnostics: dict,
    own_diagnostics: dict,
    expected_codes: set[str],
    *,
    label: str,
    exemptions: set[tuple[str, str | None, str]] = frozenset(),
) -> tuple[list[str], int]:
    """Validate `[diagnostics.*]` rows against the `en` pack.

    `own_diagnostics` must carry exactly `expected_codes` (a shard's slice, or
    every `en` code for a whole pack) with `en`'s fields: every code and field
    present, no foreign or unknown code or field, non-empty strings, exact
    `{placeholder}` parity, the cross-locale prose rules, and no verbatim English
    field unless exempted. Every error is prefixed with `label`.
    Returns `(errors, exempted_field_count)`.
    """
    errors: list[str] = []
    own_codes = set(own_diagnostics)
    en_codes = set(en_diagnostics)
    for code in sorted(expected_codes - own_codes):
        errors.append(f"{label}: missing diagnostic code {code}")
    for code in sorted(own_codes - en_codes):
        errors.append(f"{label}: {code} is absent from locale/en/pack.toml")
    for code in sorted((own_codes & en_codes) - expected_codes):
        errors.append(f"{label}: {code} belongs to shard {shard_for_code(code)}, not this one")

    prose = prose_style_rules()
    exempted = 0
    for code in sorted(own_codes & expected_codes):
        en_fields = iter_diagnostic_fields({"diagnostics": {code: en_diagnostics[code]}})
        own_fields, row_errors = flatten_diagnostic_row(code, own_diagnostics[code])
        errors.extend(f"{label}: {err}" for err in row_errors)
        # `complexity_labels` (W0046) is a list field, not a message/help string:
        # it must mirror en's length with non-empty, non-verbatim-English entries.
        own_labels = own_fields.pop((code, None, "complexity_labels"), None)
        en_labels = en_diagnostics[code].get("complexity_labels") if isinstance(en_diagnostics[code], dict) else None
        if isinstance(en_labels, list):
            name = f"{code}.complexity_labels"
            if (
                not isinstance(own_labels, list)
                or len(own_labels) != len(en_labels)
                or not all(isinstance(item, str) and item.strip() for item in own_labels)
            ):
                errors.append(f"{label}: {name}: must be a list of {len(en_labels)} non-empty strings")
            else:
                for index, (en_label, own_label) in enumerate(zip(en_labels, own_labels)):
                    if extract_placeholders(en_label) != extract_placeholders(own_label):
                        errors.append(f"{label}: {name}[{index}]: placeholder mismatch")
                    if own_label == en_label and has_translatable_prose(en_label):
                        if (code, None, "complexity_labels") in exemptions:
                            exempted += 1
                        else:
                            errors.append(
                                f"{label}: {name}[{index}]: verbatim English "
                                "(identical to locale/en/pack.toml); translate it or exempt it "
                                "in locale/identical-to-en/<id>.toml"
                            )
        elif own_labels is not None:
            errors.append(f"{label}: {code}.complexity_labels: no such field in en")
        for key in sorted(en_fields.keys() - own_fields.keys(), key=diagnostic_field_label):
            errors.append(f"{label}: {diagnostic_field_label(key)}: missing field present in en")
        for key in sorted(own_fields.keys() - en_fields.keys(), key=diagnostic_field_label):
            errors.append(f"{label}: {diagnostic_field_label(key)}: no such field in en")
        for key in sorted(en_fields.keys() & own_fields.keys(), key=diagnostic_field_label):
            name = diagnostic_field_label(key)
            own_text = own_fields[key]
            if not isinstance(own_text, str) or not own_text.strip():
                errors.append(f"{label}: {name}: missing or empty")
                continue
            en_text = en_fields[key]
            en_placeholders, own_placeholders = extract_placeholders(en_text), extract_placeholders(own_text)
            if en_placeholders != own_placeholders:
                errors.append(
                    f"{label}: {name}: placeholder mismatch "
                    f"(missing={sorted(en_placeholders - own_placeholders)}, extra={sorted(own_placeholders - en_placeholders)})"
                )
            if own_text.count("`") % 2 != 0:
                errors.append(f"{label}: {name}: has unbalanced backticks")
            for token in prose.SINGLE_QUOTE_TOKEN_RE.findall(prose.strip_backticks(own_text)):
                if len(token) >= 2 or token in prose.SINGLE_QUOTE_PUNCT_GLYPHS:
                    errors.append(f"{label}: {name}: uses single quotes around {token!r} (use backticks)")
            if own_text == en_text and has_translatable_prose(en_text):
                if key in exemptions:
                    exempted += 1
                else:
                    errors.append(
                        f"{label}: {name}: verbatim English (identical to locale/en/pack.toml); "
                        "translate it or exempt it in locale/identical-to-en/<id>.toml"
                    )
        issues = sorted(
            {key[1] for key in en_fields} | {key[1] for key in own_fields},
            key=lambda issue: (issue is not None, issue or ""),
        )
        for issue in issues:
            message, help_text = own_fields.get((code, issue, "message")), own_fields.get((code, issue, "help"))
            if (
                isinstance(message, str)
                and isinstance(help_text, str)
                and message.strip()
                and message.strip() == help_text.strip()
            ):
                errors.append(
                    f"{label}: {diagnostic_field_label((code, issue, 'help'))}: duplicates message verbatim"
                )
    return errors, exempted


def validate_shard(
    root: Path,
    locale_id: str,
    shard: str,
    *,
    staged: bool = False,
) -> tuple[list[str], int, int]:
    """Validate `locale/[staging/]<id>/diagnostics/<shard>.toml` against `en`.

    Returns `(errors, code_count, exempted_identical_field_count)`; a shard
    file that is missing or unreadable is one error.
    """
    path = diagnostic_shard_path(root, locale_id, shard, staged=staged)
    try:
        label = path.relative_to(root).as_posix()
    except ValueError:
        label = path.as_posix()
    if not path.is_file():
        return [f"{label}: shard file not found (start from `locale-pack-tool.py extract-shard {shard}`)"], 0, 0
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as err:
        return [f"{label}: cannot read diagnostic shard ({err})"], 0, 0
    errors: list[str] = []
    for foreign in sorted(key for key in data if key != "diagnostics"):
        errors.append(f"{label}: top-level [{foreign}] is not allowed; shards own [diagnostics.*] only")
    rows = data.get("diagnostics", {})
    if not isinstance(rows, dict):
        return errors + [f"{label}: `diagnostics` must be a table of [diagnostics.<code>] rows"], 0, 0
    en_diagnostics = load_pack(root, "en").get("diagnostics") or {}
    expected = set(shard_codes({"diagnostics": en_diagnostics}, shard))
    row_errors, exempted = validate_diagnostic_rows(
        en_diagnostics,
        rows,
        expected,
        label=label,
        exemptions=load_identical_to_en_exemptions(root, locale_id),
    )
    return errors + row_errors, len(expected), exempted


def empty_underscore_counts() -> dict[str, int]:
    return {"keywords": 0, "types": 0, "intrinsics": 0}


def validate_llm_section(pack: dict, en_pack: dict) -> list[str]:
    """Check `[llm]` against `en`: same keys, a non-empty snippet, non-empty string exemplars."""
    llm = pack.get("llm")
    if not isinstance(llm, dict) or not llm:
        return ["[llm] is missing or empty (needs `system_prompt_snippet` and `exemplars`)"]
    errors: list[str] = []
    for key in sorted(set(en_pack.get("llm") or {}) - set(llm)):
        errors.append(f"[llm] missing key from en: {key}")
    snippet = llm.get("system_prompt_snippet")
    if not isinstance(snippet, str) or not snippet.strip():
        errors.append("[llm].system_prompt_snippet: missing or empty")
    exemplars = llm.get("exemplars")
    if (
        not isinstance(exemplars, list)
        or not exemplars
        or not all(isinstance(item, str) and item.strip() for item in exemplars)
    ):
        errors.append("[llm].exemplars: must be a non-empty list of non-empty strings")
    return errors


def validate_surface(
    pack: dict,
    locale_id: str,
    en_pack: dict,
    omissions: set[tuple[str, str, str]],
    *,
    strict_parity: bool = False,
    strict_intrinsics: bool = False,
    is_core: bool = False,
) -> tuple[list[str], dict[str, int]]:
    """Validate everything but the `[diagnostics.*]` rows of one loaded pack.

    Covers `[pack]`, `[llm]`, `en` key parity (required for core packs and when
    `strict_parity` is enabled; translated packs defer missing keys until the
    localization sweep while still rejecting extra/unknown keys), identifier
    validity, script purity, pairwise distinctness and the deprecated tables;
    returns the errors and the per-section underscore counts.
    """
    errors: list[str] = []

    pack_meta = pack.get("pack") or {}
    if pack_meta.get("id") != locale_id:
        errors.append(
            f"[pack].id is {pack_meta.get('id')!r}, expected {locale_id!r}"
        )
    schema_version = pack_meta.get("schema_version")
    if schema_version is not None and schema_version != 2:
        errors.append(f"[pack].schema_version is {schema_version!r}, expected 2")
    errors.extend(validate_llm_section(pack, en_pack))

    # Key parity against en: core packs and strict-parity checks enforce missing
    # keys; translated packs in default (coding-PR) mode defer missing keys to
    # the localization sweep while still forbidding extra/unknown keys.
    require_surface_completeness = is_core or strict_parity
    sections_to_check: list[str] = []
    if require_surface_completeness:
        sections_to_check.extend(("keywords", "types"))
    if (strict_intrinsics or strict_parity) and locale_id != "la":
        if "intrinsics" not in sections_to_check:
            sections_to_check.append("intrinsics")
    for section in sections_to_check:
        en_keys = set((en_pack.get(section) or {}).keys())
        own_keys = set((pack.get(section) or {}).keys())
        missing = sorted(
            k for k in (en_keys - own_keys) if (locale_id, section, k) not in omissions
        )
        if missing:
            sample = ", ".join(missing[:10])
            suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
            errors.append(f"[{section}] missing {len(missing)} key(s) from en: {sample}{suffix}")

    # Always reject extra/unknown keys absent from `en` (modulo keys intentionally
    # omitted by `en`, such as `conversion`).
    en_omitted_by_section: dict[str, set[str]] = {}
    for pack_id, section, key in omissions:
        if pack_id == "en":
            en_omitted_by_section.setdefault(section, set()).add(key)
    for section in ("keywords", "types", "intrinsics"):
        en_keys = set((en_pack.get(section) or {}).keys())
        allowed = en_keys | en_omitted_by_section.get(section, set())
        if section == "keywords":
            allowed |= {"conversion"}
        if section == "intrinsics" and locale_id not in ("en", "la"):
            # Retired in core; translated packs are pruned by the periodic sweep.
            allowed |= {"swizzle"}
        own_keys = set((pack.get(section) or {}).keys())
        extra = sorted(own_keys - allowed)
        if extra:
            sample = ", ".join(extra[:10])
            suffix = f" (+{len(extra) - 10} more)" if len(extra) > 10 else ""
            errors.append(f"[{section}] extra key(s) absent from en: {sample}{suffix}")

    # Identifier validity, script purity, underscore counts, and pairwise distinctness
    # across keywords, types, AND intrinsics.
    underscore_counts: dict[str, int] = {}
    for section in ("keywords", "types", "intrinsics"):
        rows = pack.get(section) or {}
        seen_spellings: dict[str, list[tuple[str, str]]] = {}
        u_count = 0
        for key, raw in rows.items():
            canonical, aliases = extract_spellings(raw)
            if "_" in canonical:
                u_count += 1
            for kind, spelling in [("canonical", canonical)] + [("alias", a) for a in aliases]:
                # This lane is a quoted enum payload, not an identifier token.
                if section == "keywords" and key == "hir-direct" and spelling == "hir-direct":
                    ok, reason = True, None
                else:
                    ok, reason = is_valid_nfkc_identifier(spelling)
                if not ok:
                    errors.append(f"[{section}].{key} ({kind}={spelling!r}): {reason}")
                mix = mixed_scripts(spelling)
                if mix and (locale_id, section, key) not in LEGACY_MIXED_SCRIPT_EXEMPTIONS:
                    errors.append(
                        f"[{section}].{key} ({kind}={spelling!r}): mixed scripts {mix}"
                    )
                for prev, prev_kind in seen_spellings.get(spelling, []):
                    if prev == key:
                        continue
                    pair = frozenset((prev, key))
                    allowed_shared = (
                        (
                            section == "keywords"
                            and kind == "canonical"
                            and prev_kind == "canonical"
                            and pair in SHARED_CANONICAL_KEYWORD_PAIRS
                        )
                        or (
                            section == "intrinsics"
                            and kind == "canonical"
                            and prev_kind == "canonical"
                            and pair in SHARED_CANONICAL_INTRINSIC_PAIRS
                        )
                    )
                    if not allowed_shared:
                        errors.append(
                            f"[{section}] duplicate spelling {spelling!r} on {prev} and {key}"
                        )
                seen_spellings.setdefault(spelling, []).append((key, kind))
        underscore_counts[section] = u_count

    # Validate flat `[deprecated.*]` and `[deprecated.<edition>.*]` tables.
    deprecated_section = pack.get("deprecated") or {}
    if isinstance(deprecated_section, dict):
        valid_editions = {"balbus", "hyginus"}
        active_nfkc_by_section: dict[str, set[str]] = {}
        for section in ("keywords", "types", "intrinsics"):
            active_set: set[str] = set()
            for raw in (pack.get(section) or {}).values():
                canonical, aliases = extract_spellings(raw)
                for spelling in [canonical, *aliases]:
                    if spelling:
                        active_set.add(unicodedata.normalize("NFKC", spelling))
            active_nfkc_by_section[section] = active_set

        seen_dep_by_section: dict[str, set[str]] = {
            "keywords": set(),
            "types": set(),
            "intrinsics": set(),
        }

        def check_deprecated_table(table_label: str, section: str, table: object) -> None:
            if not isinstance(table, dict):
                errors.append(f"[{table_label}] must be a TOML table")
                return
            for alias, target_key in table.items():
                if not isinstance(target_key, str) or not target_key.strip():
                    errors.append(f"[{table_label}].{alias!r}: target key must be a non-empty string")
                    continue
                ok, reason = is_valid_nfkc_identifier(alias)
                if not ok:
                    errors.append(f"[{table_label}].{alias!r}: {reason}")
                normalized = unicodedata.normalize("NFKC", alias)
                if normalized in active_nfkc_by_section[section]:
                    errors.append(
                        f"[{table_label}].{alias!r}: collides with active [{section}] spelling"
                    )
                if normalized in seen_dep_by_section[section]:
                    errors.append(
                        f"[{table_label}].{alias!r}: duplicate deprecated {section} spelling"
                    )
                seen_dep_by_section[section].add(normalized)

        for key, value in deprecated_section.items():
            if key in ("keywords", "types", "intrinsics"):
                check_deprecated_table(f"deprecated.{key}", key, value)
            elif key in valid_editions:
                if not isinstance(value, dict):
                    errors.append(f"[deprecated.{key}] must be a TOML table")
                    continue
                for sub_key, sub_val in value.items():
                    if sub_key not in ("keywords", "types", "intrinsics"):
                        errors.append(
                            f"[deprecated.{key}.{sub_key}]: unknown deprecated table section"
                        )
                        continue
                    check_deprecated_table(f"deprecated.{key}.{sub_key}", sub_key, sub_val)
            else:
                errors.append(f"[deprecated.{key}]: unknown edition {key!r}")

    return errors, underscore_counts


def validate_pack(
    root: Path,
    locale_id: str,
    en_pack: dict,
    omissions: set[tuple[str, str, str]],
    *,
    strict_parity: bool = False,
    strict_intrinsics: bool = False,
    staged: bool = False,
    surface_only: bool = False,
) -> tuple[list[str], dict[str, int]]:
    """Validate the pack `locale/[staging/]<id>/pack.toml` (with its shards).

    A registered pack gets the surface checks plus runtime placeholder parity
    against `en` (legacy rows baselined). Core packs (`en`, `la`) always enforce
    full key parity; translated packs defer missing keys until `strict_parity`
    (or `staged`) is passed while always validating every present row and
    forbidding extra/unknown keys. A staged pack additionally owes exact
    diagnostic coverage of `en` with exact `{placeholder}` parity and no
    verbatim English field unless exempted in `locale/identical-to-en/<id>.toml`.
    `surface_only` drops every diagnostic check.
    """
    try:
        pack = load_pack_document(locale_dir(root, locale_id, staged=staged) / "pack.toml")
    except FileNotFoundError:
        pack_dir = locale_dir(root, locale_id, staged=staged).relative_to(root).as_posix()
        return [f"{pack_dir}/pack.toml: not found"], empty_underscore_counts()
    is_core = (not staged) and (locale_id in load_core_ids(root))
    errors, underscore_counts = validate_surface(
        pack,
        locale_id,
        en_pack,
        omissions,
        strict_parity=strict_parity or staged,
        strict_intrinsics=strict_intrinsics,
        is_core=is_core,
    )
    if surface_only:
        return errors, underscore_counts

    if staged:
        label = locale_dir(root, locale_id, staged=True).relative_to(root).as_posix()
        row_errors, _exempted = validate_diagnostic_rows(
            en_pack.get("diagnostics") or {},
            pack.get("diagnostics") or {},
            set(en_pack.get("diagnostics") or {}),
            label=label,
            exemptions=load_identical_to_en_exemptions(root, locale_id),
        )
        errors.extend(row_errors)
        errors.extend(validate_norma_library_fragment(root, locale_id))
        return errors, underscore_counts

    # Bidirectional runtime diagnostic placeholder parity against en (enabled
    # by default; exact pre-existing legacy differences are baselined in
    # locale/legacy-placeholder-baseline.toml, rejecting both growth and stale
    # entries).
    binding_keys = (
        set((en_pack.get("keywords") or {}).keys())
        | set((en_pack.get("types") or {}).keys())
        | set((en_pack.get("intrinsics") or {}).keys())
        | set((pack.get("keywords") or {}).keys())
        | set((pack.get("types") or {}).keys())
        | set((pack.get("intrinsics") or {}).keys())
    )
    en_diag = iter_diagnostic_fields(en_pack)
    own_diag = iter_diagnostic_fields(pack)
    legacy_diffs = load_legacy_placeholder_differences(root).get(locale_id, {})
    seen_baseline: set[str] = set()
    for diag_key, own_text in own_diag.items():
        en_text = en_diag.get(diag_key)
        if en_text is None:
            continue
        code, issue, field = diag_key
        label = f"{code}.issues.{issue}.{field}" if issue else f"{code}.{field}"
        en_runtime = extract_placeholders(en_text) - binding_keys
        # Existing translated carrier templates are projected by the renderer
        # until their diagnostic prose is migrated by the localization sweep.
        own_placeholders = extract_placeholders(own_text)
        if code in {"E0432", "E0709", "E1401", "E1402", "E1403", "E1432", "E1820"}:
            own_placeholders.discard("promissum")
        own_runtime = own_placeholders - binding_keys
        missing = tuple(sorted(en_runtime - own_runtime))
        extra = tuple(sorted(own_runtime - en_runtime))
        baseline = legacy_diffs.get(label)
        if baseline is not None:
            seen_baseline.add(label)
            base_missing, base_extra = baseline
            if missing != base_missing or extra != base_extra:
                if not missing and not extra:
                    errors.append(
                        f"[diagnostics] {label}: stale legacy placeholder baseline "
                        f"(field now matches en; remove baseline entry)"
                    )
                elif set(missing) <= set(base_missing) and set(extra) <= set(base_extra):
                    errors.append(
                        f"[diagnostics] {label}: stale legacy placeholder baseline "
                        f"(mismatch shrank to missing={list(missing)}, extra={list(extra)}; tighten baseline entry)"
                    )
                else:
                    errors.append(
                        f"[diagnostics] {label}: runtime placeholder mismatch grew beyond baseline "
                        f"(actual missing={list(missing)}, extra={list(extra)}; "
                        f"baseline missing={list(base_missing)}, extra={list(base_extra)})"
                    )
        elif missing or extra:
            errors.append(
                f"[diagnostics] {label}: runtime placeholder mismatch "
                f"(missing={list(missing)}, extra={list(extra)})"
            )

    for stale_label in sorted(set(legacy_diffs.keys()) - seen_baseline):
        errors.append(
            f"[diagnostics] {stale_label}: stale legacy placeholder baseline "
            f"(field absent from pack or en; remove baseline entry)"
        )

    errors.extend(validate_norma_library_fragment(root, locale_id))

    return errors, underscore_counts


REQUIRED_NORMA_SINK_MEMBERS: tuple[tuple[str | None, str, str], ...] = (
    (None, "type", "Sink"),
    (None, "type", "Collector"),
    ("Sink", "method", "sink"),
    ("Sink", "method", "flush"),
    ("Collector", "method", "sink"),
    ("Collector", "method", "flush"),
    ("Collector", "method", "to_list"),
)


def validate_norma_library_fragment(root: Path, locale_id: str) -> list[str]:
    """Validate `native/norma/locale/<id>/pack.toml` integrity under strict projection."""
    if locale_id in ("en", "la"):
        return []
    fragment_path = root / "native" / "norma" / "locale" / locale_id / "pack.toml"
    if not fragment_path.is_file():
        return []

    errors: list[str] = []
    data = tomllib.loads(fragment_path.read_text(encoding="utf-8"))
    rows = data.get("library_members") or []

    # Group rows by (provider, package, module_path) and verify owner-type closure
    # and provider parity between `norma` and `package:norma`.
    by_identity: dict[tuple[str, str | None, tuple[str, ...]], set[tuple[str | None, str, str]]] = {}
    by_provider_pair: dict[tuple[str, ...], dict[tuple[str, str | None], set[tuple[str | None, str, str, str]]]] = {}
    for row in rows:
        provider = row.get("provider")
        package = row.get("package")
        mod = tuple(row.get("module_path") or ())
        owner = row.get("owner")
        kind = row.get("kind")
        canonical = row.get("canonical")
        surface = row.get("surface")
        by_identity.setdefault((provider, package, mod), set()).add((owner, kind, canonical))
        if (provider, package) in (("norma", None), ("package", "norma")):
            by_provider_pair.setdefault(mod, {}).setdefault((provider, package), set()).add(
                (owner, kind, canonical, surface)
            )

    for (provider, package, mod), members in sorted(by_identity.items()):
        mod_name = ":".join(mod)
        scope_label = f"{provider}:{mod_name}" if package is None else f"{provider}({package}):{mod_name}"
        owners = sorted({owner for owner, _kind, _canonical in members if owner is not None})
        for owner in owners:
            if (None, "type", owner) not in members:
                errors.append(
                    f"[native/norma/locale/{locale_id}] {scope_label} maps methods on owner {owner!r} "
                    f"without declaring kind = 'type', canonical = {owner!r}"
                )
        if mod == ("sink",):
            for req in REQUIRED_NORMA_SINK_MEMBERS:
                if req not in members:
                    req_owner, req_kind, req_name = req
                    qual = f"{req_owner}.{req_name}" if req_owner else req_name
                    errors.append(
                        f"[native/norma/locale/{locale_id}] {scope_label} missing required norma:sink "
                        f"{req_kind} row `{qual}`"
                    )

    for mod, pair_map in sorted(by_provider_pair.items()):
        mod_name = ":".join(mod)
        norma_rows = pair_map.get(("norma", None), set())
        pkg_rows = pair_map.get(("package", "norma"), set())
        if norma_rows != pkg_rows:
            errors.append(
                f"[native/norma/locale/{locale_id}] norma:{mod_name} provider parity mismatch "
                f"(norma={len(norma_rows)}, package:norma={len(pkg_rows)})"
            )

    return errors


def render_starter_pack_toml(
    root: Path, locale_id: str, *, diagnostics_in_shards: bool = False
) -> str:
    """Build a valid starter `locale/<id>/pack.toml` from `en`'s key surface.

    `diagnostics_in_shards` leaves the `[diagnostics.*]` rows out: a staged pack
    owns them through `diagnostics/<shard>.toml`, and a row in the `pack.toml`
    would repeat the shard's code.
    """
    en_pack = load_pack(root, "en")
    lines = [
        "[pack]",
        f"id = {toml_str(locale_id)}",
        "schema_version = 2",
        "",
        "[keywords]",
    ]
    kw_keys = sorted(set((en_pack.get("keywords") or {}).keys()) | {"conversion"})
    for key in kw_keys:
        if key in (en_pack.get("keywords") or {}):
            val, _ = extract_spellings(en_pack["keywords"][key])
        else:
            val = "convert_kw"
        lines.append(f"{key} = {toml_str(val)}")

    lines.extend(["", "[types]"])
    for key in sorted((en_pack.get("types") or {}).keys()):
        val, _ = extract_spellings(en_pack["types"][key])
        lines.append(f"{key} = {toml_str(val)}")

    lines.extend([
        "",
        "[llm]",
        f"system_prompt_snippet = {toml_str(f'Write Faber code in the {locale_id} reader locale.')}",
        f"exemplars = [{toml_str(f'./exemplars/salve-munde.{locale_id}.fab')}]",
        "",
        "[intrinsics]",
    ])
    for key in sorted((en_pack.get("intrinsics") or {}).keys()):
        val, _ = extract_spellings(en_pack["intrinsics"][key])
        lines.append(f"{key} = {toml_str(val)}")

    kernel_invalid_path = (en_pack.get("diagnostics") or {}).get("E0576", {})
    if not diagnostics_in_shards and isinstance(kernel_invalid_path, dict) and "message" in kernel_invalid_path:
        lines.extend([
            "",
            "[diagnostics.E0576]",
            f"message = {toml_str(kernel_invalid_path['message'])}",
        ])
    lines.append("")
    return "\n".join(lines)


def scaffold_locale(
    root: Path, locale_id: str, *, force: bool = False, staged: bool = False
) -> list[Path]:
    """Create the starter files for a new reader locale.

    Registered (`locale/<id>/`): the `pack.toml`, `reader-locale.md`, the exemplar,
    `locale/identical-to-en/<id>.toml`, `native/norma/locale/<id>/pack.toml` and
    the reader-locale corpus package. Staged (`locale/staging/<id>/`): only
    the `pack.toml` (without diagnostic rows), `reader-locale.md`, the exemplar
    its `[llm]` names, and an empty `diagnostics/` directory; nothing registered
    is touched until the pack is promoted.
    """
    created: list[Path] = []
    base = locale_dir(root, locale_id, staged=staged)

    def write_if_needed(path: Path, content: str) -> None:
        if path.exists() and not force:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        created.append(path)

    write_if_needed(
        base / "pack.toml",
        render_starter_pack_toml(root, locale_id, diagnostics_in_shards=staged),
    )

    write_if_needed(
        base / "reader-locale.md",
        f"## Conventions\n\n"
        f"Reader-locale terminology notes for `{locale_id}`.\n\n"
        f"- Prefer concise, idiomatic lowercase engineering/mathematical terms.\n"
        f"- Minimize underscores by choosing a single natural word wherever clear.\n"
        f"- Keep all keyword, type, and intrinsic spellings NFKC-normalized and collision-free.\n",
    )

    write_if_needed(
        base / "exemplars" / f"salve-munde.{locale_id}.fab",
        f'+++ toml\nlocale = "{locale_id}"\n\n+++ faber\n\n'
        f"# Replace entry and output keywords with {locale_id} spellings.\n",
    )

    if staged:
        shard_dir = base / "diagnostics"
        if not shard_dir.is_dir():
            shard_dir.mkdir(parents=True)
            created.append(shard_dir)
        return created

    write_if_needed(
        root / "locale" / "identical-to-en" / f"{locale_id}.toml",
        f"# Identical-to-en exemptions for the `{locale_id}` reader pack — shrink-only list.\n"
        f"# Every entry in this file must have pack = \"{locale_id}\".\n\n"
        f"entry = [\n"
        f'    {{ pack = "{locale_id}", code = "SEM006", issue = "kernel_invalid_path", field = "message", reason = "language-neutral" }},\n'
        f"]\n",
    )

    write_if_needed(
        root / "native" / "norma" / "locale" / locale_id / "pack.toml",
        f"# Library-owned member fragment for the `{locale_id}` reader surface.\n"
        f"# Not a reader keyword pack — only [pack] + [[library_members]].\n\n"
        f"[pack]\n"
        f'id = "{locale_id}"\n'
        f"schema_version = 2\n\n"
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["sink"]\nowner = "Collector"\nkind = "method"\ncanonical = "sink"\nsurface = "sink"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["sink"]\nowner = "Collector"\nkind = "method"\ncanonical = "sink"\nsurface = "sink"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["sink"]\nowner = "Collector"\nkind = "method"\ncanonical = "flush"\nsurface = "flush"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["sink"]\nowner = "Collector"\nkind = "method"\ncanonical = "flush"\nsurface = "flush"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["sink"]\nowner = "Collector"\nkind = "method"\ncanonical = "to_list"\nsurface = "to_list"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["sink"]\nowner = "Collector"\nkind = "method"\ncanonical = "to_list"\nsurface = "to_list"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["sink"]\nkind = "type"\ncanonical = "Sink"\nsurface = "Sink"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["sink"]\nkind = "type"\ncanonical = "Sink"\nsurface = "Sink"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["sink"]\nkind = "type"\ncanonical = "Collector"\nsurface = "Collector"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["sink"]\nkind = "type"\ncanonical = "Collector"\nsurface = "Collector"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["sink"]\nowner = "Sink"\nkind = "method"\ncanonical = "sink"\nsurface = "sink"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["sink"]\nowner = "Sink"\nkind = "method"\ncanonical = "sink"\nsurface = "sink"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["sink"]\nowner = "Sink"\nkind = "method"\ncanonical = "flush"\nsurface = "flush"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["sink"]\nowner = "Sink"\nkind = "method"\ncanonical = "flush"\nsurface = "flush"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "digest_file"\nsurface = "digest_file"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "digest_file"\nsurface = "digest_file"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["crypto"]\nkind = "function"\ncanonical = "digest"\nsurface = "digest"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["crypto"]\nkind = "function"\ncanonical = "hmac"\nsurface = "hmac"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["crypto"]\nkind = "function"\ncanonical = "digest"\nsurface = "digest"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["crypto"]\nkind = "function"\ncanonical = "hmac"\nsurface = "hmac"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "temp_dir"\nsurface = "temp_dir"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "temp_dir"\nsurface = "temp_dir"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "write_file"\nsurface = "write_file"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "write_file"\nsurface = "write_file"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "read_file"\nsurface = "read_file"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "read_file"\nsurface = "read_file"\n\n'
        f'[[library_members]]\nprovider = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "read_file_async"\nsurface = "read_file_async"\n\n'
        f'[[library_members]]\nprovider = "package"\npackage = "norma"\nmodule_path = ["fs"]\nkind = "function"\ncanonical = "read_file_async"\nsurface = "read_file_async"\n',
    )

    product_root = root / "corpus" / "product" / "reader-locale" / locale_id
    write_if_needed(
        product_root / "faber.toml",
        f"[package]\n"
        f'name = "reader-locale-{locale_id.lower()}"\n'
        f'version = "0.1.0"\n'
        f'entry = "src/main.fab"\n\n'
        f"[locale]\n"
        f'locale = "{locale_id}"\n',
    )
    return created


def print_errors(label: str, errors: list[str]) -> None:
    print(f"FAIL  {label}: {len(errors)} issue(s)")
    for err in errors[:30]:
        print(f"  - {err}")
    if len(errors) > 30:
        print(f"  ... and {len(errors) - 30} more")


def staged_locale_ids(root: Path) -> list[str]:
    """Every `locale/staging/<id>/` that already owns a `pack.toml`, sorted."""
    staging = root / "locale" / STAGING_DIRNAME
    if not staging.is_dir():
        return []
    return sorted(path.parent.name for path in staging.glob("*/pack.toml"))


def cmd_validate(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    en_pack = load_pack(root, "en")
    omissions = load_intended_omissions(root)
    if args.all:
        locales = staged_locale_ids(root) if args.staged else load_registry_ids(root)
    else:
        locales = args.locales
    if not locales:
        target = "staged packs under locale/staging/" if args.staged else "locale IDs or --all"
        print(f"validate: pass one or more {target}", file=sys.stderr)
        return 2
    total_errors = 0
    for locale_id in locales:
        try:
            errors, underscores = validate_pack(
                root,
                locale_id,
                en_pack,
                omissions,
                strict_parity=args.strict_parity,
                strict_intrinsics=args.strict_intrinsics,
                staged=args.staged,
                surface_only=args.surface_only,
            )
        except PackShardError as err:
            errors, underscores = [str(err)], empty_underscore_counts()
        except tomllib.TOMLDecodeError as err:
            pack_label = f"{locale_dir(root, locale_id, staged=args.staged).relative_to(root).as_posix()}/pack.toml"
            errors, underscores = [f"{pack_label}: {err}"], empty_underscore_counts()
        scope = f"{locale_id} (staged)" if args.staged else locale_id
        if errors:
            total_errors += len(errors)
            print_errors(scope, errors)
        else:
            extra = ""
            if args.surface_only:
                extra = " surface-only"
            if args.report_underscores:
                extra += (
                    f" (underscores: kw={underscores['keywords']}, "
                    f"types={underscores['types']}, intr={underscores['intrinsics']})"
                )
            print(f"ok    {scope}{extra}")
    return 1 if total_errors else 0


def cmd_report(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    en_pack = load_pack(root, "en")
    en_diag = iter_diagnostic_fields(en_pack)
    locales = load_registry_ids(root) if args.all else args.locales
    if not locales:
        print("report: pass one or more locale IDs or --all", file=sys.stderr)
        return 2
    print(f"{'locale':<10} {'kw':>4} {'kw_':>4} {'ty':>4} {'ty_':>4} {'intr':>5} {'intr_':>5} {'diag':>5} {'absent':>6}")
    for locale_id in locales:
        pack = load_pack(root, locale_id)
        kw = pack.get("keywords") or {}
        ty = pack.get("types") or {}
        intr = pack.get("intrinsics") or {}
        kw_u = sum(1 for v in kw.values() if "_" in extract_spellings(v)[0])
        ty_u = sum(1 for v in ty.values() if "_" in extract_spellings(v)[0])
        intr_u = sum(1 for v in intr.values() if "_" in extract_spellings(v)[0])
        own_diag = iter_diagnostic_fields(pack)
        absent = len(set(en_diag.keys()) - set(own_diag.keys()))
        print(
            f"{locale_id:<10} {len(kw):>4} {kw_u:>4} {len(ty):>4} {ty_u:>4} "
            f"{len(intr):>5} {intr_u:>5} {len(own_diag):>5} {absent:>6}"
        )
    return 0


def cmd_scaffold(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    created = scaffold_locale(root, args.locale_id, force=args.force, staged=args.staged)
    for path in created:
        suffix = "/" if path.is_dir() else ""
        print(f"created {path.relative_to(root).as_posix()}{suffix}")
    if not created:
        target = f"staged {args.locale_id}" if args.staged else args.locale_id
        print(f"scaffold {target}: all starter files already exist (pass --force to overwrite)")
    elif args.staged:
        print(
            f"next  `locale-pack-tool.py extract-shard <shard>` prints the English rows of each "
            f"shard; translate them into locale/staging/{args.locale_id}/diagnostics/<shard>.toml "
            f"and run `locale-pack-tool.py validate-shard {args.locale_id} <shard> --staged`"
        )
    return 0


def cmd_extract_shard(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    if args.shard not in DIAGNOSTIC_SHARDS:
        print(
            f"extract-shard: unknown shard {args.shard!r}; expected one of: {', '.join(DIAGNOSTIC_SHARDS)}",
            file=sys.stderr,
        )
        return 2
    text = extract_shard_toml(root, args.shard)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out} ({len(tomllib.loads(text)['diagnostics'])} codes)")
    else:
        sys.stdout.write(text)
    return 0


def _check_ebnf_staleness(root: Path, locales: list[str]) -> dict[str, tuple[bool, str | None]]:
    """Return `{locale: (is_stale, error_or_none)}` for locales with grammar glossaries."""
    source_path = root / "grammar" / "sources" / "source.fg"
    sidecar_path = root / "grammar" / "sources" / "sidecar.en.toml"
    ebnf_dir = root / "grammar"
    if not source_path.is_file() or not sidecar_path.is_file():
        return {}
    registry_by_id = {entry["id"]: entry for entry in load_registry_entries(root)}
    candidates = [
        loc
        for loc in locales
        if registry_by_id.get(loc, {}).get("render_ebnf", True)
        and (source_path.parent / f"glossary.{loc}.toml").is_file()
    ]
    if not candidates:
        return {}
    gp = load_scripta_module("grammar_pipeline", "grammar-pipeline.py")
    source_text, sidecar_text, prose_text = gp.grammar_inputs(source_path, sidecar_path)
    identity = gp.render_identity(source_text, source_path, sidecar_text, prose_text)
    keys = gp.keyword_spine(source_text, source_path)
    results: dict[str, tuple[bool, str | None]] = {}
    for loc in candidates:
        glossary_path = source_path.parent / f"glossary.{loc}.toml"
        output_path = ebnf_dir / f"EBNF.{loc}.md"
        try:
            glossary = gp.load_glossary(glossary_path, spine=keys)
            gp.render_with_glossary(
                identity,
                glossary,
                keys,
                path=output_path.relative_to(root).as_posix(),
                locale=loc,
            )
        except Exception as exc:  # noqa: BLE001 - surface SubstitutionError/TOML errors cleanly
            results[loc] = (True, str(exc))
            continue
        results[loc] = (False, None)
    return results


def collect_pending(root: Path, locales: list[str]) -> dict[str, object]:
    """Compute every pending localization item across `locales` relative to `en`/`la`."""
    en_pack = load_pack(root, "en")
    la_pack = load_pack(root, "la") if (root / "locale" / "la" / "pack.toml").is_file() else {}
    omissions = load_intended_omissions(root)
    ebnf_status = _check_ebnf_staleness(root, locales)

    en_keywords = en_pack.get("keywords") or {}
    la_keywords = la_pack.get("keywords") or {}
    en_types = en_pack.get("types") or {}
    la_types = la_pack.get("types") or {}
    en_intrinsics = en_pack.get("intrinsics") or {}
    en_diagnostics = en_pack.get("diagnostics") or {}

    per_locale: dict[str, dict[str, object]] = {}
    total_pending = 0
    locales_with_pending = 0

    for locale_id in locales:
        pack = load_pack(root, locale_id)
        sharded = (root / "locale" / locale_id / "diagnostics").is_dir()

        own_kw = pack.get("keywords") or {}
        pending_kw = [
            {
                "key": key,
                "en": extract_spellings(en_keywords[key])[0],
                "la": extract_spellings(la_keywords[key])[0] if key in la_keywords else key,
            }
            for key in sorted(set(en_keywords) - set(own_kw))
            if (locale_id, "keywords", key) not in omissions
        ]

        own_ty = pack.get("types") or {}
        pending_ty = [
            {
                "key": key,
                "en": extract_spellings(en_types[key])[0],
                "la": extract_spellings(la_types[key])[0] if key in la_types else key,
            }
            for key in sorted(set(en_types) - set(own_ty))
            if (locale_id, "types", key) not in omissions
        ]

        own_intr = pack.get("intrinsics") or {}
        pending_intr = []
        if locale_id != "la":
            pending_intr = [
                {
                    "key": key,
                    "en": extract_spellings(en_intrinsics[key])[0],
                }
                for key in sorted(set(en_intrinsics) - set(own_intr))
                if (locale_id, "intrinsics", key) not in omissions
            ]

        own_diag = pack.get("diagnostics") or {}
        pending_diag: list[dict[str, object]] = []
        for code in sorted(en_diagnostics):
            en_row = en_diagnostics[code]
            if not isinstance(en_row, dict):
                continue
            own_row = own_diag.get(code)
            missing_fields: list[str] = []
            for field in ("message", "help"):
                en_val = en_row.get(field)
                if not isinstance(en_val, str) or not en_val.strip():
                    continue
                own_val = own_row.get(field) if isinstance(own_row, dict) else None
                if not isinstance(own_val, str) or not own_val.strip():
                    missing_fields.append(field)
            if missing_fields:
                shard = shard_for_code(code)
                target_file = (
                    f"locale/{locale_id}/diagnostics/{shard}.toml"
                    if sharded
                    else f"locale/{locale_id}/pack.toml"
                )
                pending_diag.append(
                    {
                        "code": code,
                        "shard": shard,
                        "target_file": target_file,
                        "missing_fields": missing_fields,
                        "en_message": en_row.get("message", ""),
                        "en_help": en_row.get("help", ""),
                    }
                )

        ebnf_stale, ebnf_error = ebnf_status.get(locale_id, (False, None))
        locale_total = (
            len(pending_kw)
            + len(pending_ty)
            + len(pending_intr)
            + len(pending_diag)
            + (1 if ebnf_stale else 0)
        )
        total_pending += locale_total
        if locale_total > 0:
            locales_with_pending += 1

        design_doc = root / "locale" / locale_id / "reader-locale.md"
        per_locale[locale_id] = {
            "sharded": sharded,
            "design_doc": design_doc.relative_to(root).as_posix() if design_doc.is_file() else None,
            "pending_count": locale_total,
            "keywords": pending_kw,
            "types": pending_ty,
            "intrinsics": pending_intr,
            "diagnostics": pending_diag,
            "ebnf_stale": ebnf_stale,
            "ebnf_error": ebnf_error,
        }

    return {
        "schema": "locale-pending/v1",
        "total_pending": total_pending,
        "locales_with_pending": locales_with_pending,
        "locales": per_locale,
    }


def cmd_pending(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    locales = load_translated_ids(root) if args.all or not args.locales else args.locales
    if not locales:
        print("pending: no translated locales found", file=sys.stderr)
        return 2
    payload = collect_pending(root, locales)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"{'locale':<10} {'kw':>4} {'ty':>4} {'intr':>5} {'diag':>5} {'ebnf':>6} {'total':>6}")
        per_locale = payload["locales"]
        assert isinstance(per_locale, dict)
        for locale_id, info in per_locale.items():
            ebnf_mark = "stale" if info["ebnf_stale"] else "ok"
            print(
                f"{locale_id:<10} {len(info['keywords']):>4} {len(info['types']):>4} "
                f"{len(info['intrinsics']):>5} {len(info['diagnostics']):>5} "
                f"{ebnf_mark:>6} {info['pending_count']:>6}"
            )
        if payload["total_pending"]:
            print("")
            for locale_id, info in per_locale.items():
                if not info["pending_count"]:
                    continue
                parts: list[str] = []
                if info["keywords"]:
                    parts.append("keywords=" + ",".join(item["key"] for item in info["keywords"]))
                if info["types"]:
                    parts.append("types=" + ",".join(item["key"] for item in info["types"]))
                if info["intrinsics"]:
                    parts.append("intrinsics=" + ",".join(item["key"] for item in info["intrinsics"]))
                if info["diagnostics"]:
                    codes = [item["code"] for item in info["diagnostics"]]
                    sample = ",".join(codes[:10])
                    if len(codes) > 10:
                        sample += f",...(+{len(codes) - 10})"
                    parts.append(f"diagnostics={sample}")
                if info["ebnf_stale"]:
                    parts.append("ebnf=stale")
                print(f"  {locale_id}: " + "; ".join(parts))
            print(
                f"\npending: {payload['total_pending']} item(s) across "
                f"{payload['locales_with_pending']} locale(s)"
            )
        else:
            print(f"\npending: 0 items across {len(per_locale)} translated locale(s)")
    if args.fail_if_pending and payload["total_pending"]:
        return 1
    return 0


_TOML_HEADER_RE = re.compile(r"^\s*\[([^\[\]]+)\]\s*(?:#.*)?$")
_TOML_KEY_ASSIGN_RE = re.compile(r'^\s*(?:"([^"]+)"|([A-Za-z0-9_-]+))\s*=')


def _parse_header_path(header: str) -> list[str]:
    parts: list[str] = []
    for raw in header.split("."):
        token = raw.strip()
        if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
            token = token[1:-1]
        parts.append(token)
    return parts


def prune_toml_file(
    path: Path,
    *,
    remove_sections: dict[str, set[str]],
    remove_diagnostics: set[str],
    write: bool,
) -> list[str]:
    """Remove orphaned surface rows and `[diagnostics.<CODE>]` blocks from one TOML file."""
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    out: list[str] = []
    removed: list[str] = []

    current_section: str | None = None
    skipping_diag = False
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _TOML_HEADER_RE.match(line)
        if m:
            parts = _parse_header_path(m.group(1))
            if len(parts) >= 2 and parts[0] == "diagnostics" and parts[1] in remove_diagnostics:
                skipping_diag = True
                current_section = None
                if len(parts) == 2:
                    removed.append(f"diagnostics.{parts[1]}")
                # Drop a single blank separator line directly before the removed block.
                if out and out[-1].strip() == "":
                    out.pop()
                i += 1
                continue
            skipping_diag = False
            current_section = parts[0] if len(parts) == 1 else None
            out.append(line)
            i += 1
            continue

        if skipping_diag:
            i += 1
            continue

        if current_section in remove_sections and remove_sections[current_section]:
            km = _TOML_KEY_ASSIGN_RE.match(line)
            if km:
                key = km.group(1) if km.group(1) is not None else km.group(2)
                if key in remove_sections[current_section]:
                    removed.append(f"{current_section}.{key}")
                    # Handle multi-line inline tables/arrays if braces/brackets stay open.
                    depth = line.count("{") - line.count("}") + line.count("[") - line.count("]")
                    i += 1
                    while depth > 0 and i < len(lines):
                        depth += (
                            lines[i].count("{")
                            - lines[i].count("}")
                            + lines[i].count("[")
                            - lines[i].count("]")
                        )
                        i += 1
                    continue

        out.append(line)
        i += 1

    if removed and write:
        new_text = "".join(out)
        # Fail closed if pruning ever produced invalid TOML.
        tomllib.loads(new_text)
        path.write_text(new_text, encoding="utf-8")
    return removed


def prune_locale(root: Path, locale_id: str, *, write: bool = False) -> list[tuple[Path, list[str]]]:
    """Find (and optionally remove) orphaned surface/diagnostic rows in one locale pack."""
    en_pack = load_pack(root, "en")
    omissions = load_intended_omissions(root)
    en_omitted: dict[str, set[str]] = {}
    for pack_id, section, key in omissions:
        if pack_id == "en":
            en_omitted.setdefault(section, set()).add(key)

    pack = load_pack(root, locale_id)
    remove_sections: dict[str, set[str]] = {}
    for section in ("keywords", "types", "intrinsics"):
        allowed = set((en_pack.get(section) or {}).keys()) | en_omitted.get(section, set())
        if section == "keywords":
            allowed |= {"conversion"}
        own = set((pack.get(section) or {}).keys())
        remove_sections[section] = own - allowed

    en_diag_codes = set((en_pack.get("diagnostics") or {}).keys())
    own_diag_codes = set((pack.get("diagnostics") or {}).keys())
    remove_diagnostics = own_diag_codes - en_diag_codes

    if not remove_diagnostics and not any(remove_sections.values()):
        return []

    results: list[tuple[Path, list[str]]] = []
    pack_path = root / "locale" / locale_id / "pack.toml"
    pruned = prune_toml_file(
        pack_path,
        remove_sections=remove_sections,
        remove_diagnostics=remove_diagnostics,
        write=write,
    )
    if pruned:
        results.append((pack_path, pruned))

    shard_dir = root / "locale" / locale_id / "diagnostics"
    if shard_dir.is_dir() and remove_diagnostics:
        for shard in sorted(shard_dir.glob("*.toml")):
            shard_pruned = prune_toml_file(
                shard,
                remove_sections={},
                remove_diagnostics=remove_diagnostics,
                write=write,
            )
            if shard_pruned:
                results.append((shard, shard_pruned))
    return results


def cmd_prune(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    locales = load_translated_ids(root) if args.all or not args.locales else args.locales
    if not locales:
        print("prune: no translated locales found", file=sys.stderr)
        return 2
    total = 0
    for locale_id in locales:
        for path, items in prune_locale(root, locale_id, write=args.write):
            total += len(items)
            rel = path.relative_to(root).as_posix()
            verb = "pruned" if args.write else "would prune"
            print(f"{verb} {rel}: {', '.join(items)}")
    if total == 0:
        print(f"prune: nothing to prune across {len(locales)} translated locale(s)")
    elif not args.write:
        print(f"prune: {total} orphaned row(s) found (re-run with --write to apply)")
    return 0


def cmd_validate_shard(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    if args.shard not in DIAGNOSTIC_SHARDS:
        print(
            f"validate-shard: unknown shard {args.shard!r}; expected one of: {', '.join(DIAGNOSTIC_SHARDS)}",
            file=sys.stderr,
        )
        return 2
    label = diagnostic_shard_path(root, args.locale_id, args.shard, staged=args.staged).relative_to(root).as_posix()
    errors, code_count, exempted = validate_shard(root, args.locale_id, args.shard, staged=args.staged)
    if errors:
        print_errors(label, errors)
        return 1
    note = f"; {exempted} field(s) identical to en under exemption" if exempted else ""
    print(f"ok    {label} ({code_count} codes{note})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scaffold, validate, and report on locale packs.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate one or more locale packs.")
    p_val.add_argument("locales", nargs="*", help="Locale IDs to validate.")
    p_val.add_argument("--all", action="store_true", help="Validate all locales in locale/registry.toml.")
    p_val.add_argument("--root", default=str(ROOT), help="Repository root path.")
    p_val.add_argument("--report-underscores", action="store_true", help="Print underscore counts.")
    p_val.add_argument(
        "--strict-parity",
        action="store_true",
        help="Also fail when translated packs are missing keywords, types, or intrinsics present in en.",
    )
    p_val.add_argument("--strict-intrinsics", action="store_true", help="Also fail on missing [intrinsics] keys.")
    p_val.add_argument(
        "--staged",
        action="store_true",
        help="Validate locale/staging/<id>/ instead (with --all: every staged pack), requiring exact diagnostics coverage of en.",
    )
    p_val.add_argument(
        "--surface-only",
        action="store_true",
        help="Skip every diagnostics check ([pack], [llm], keywords, types, intrinsics and en key parity only).",
    )
    p_val.set_defaults(func=cmd_validate)

    p_rep = sub.add_parser("report", help="Print a summary table for locale packs.")
    p_rep.add_argument("locales", nargs="*", help="Locale IDs to report.")
    p_rep.add_argument("--all", action="store_true", help="Report on all locales in locale/registry.toml.")
    p_rep.add_argument("--root", default=str(ROOT), help="Repository root path.")
    p_rep.set_defaults(func=cmd_report)

    p_scaf = sub.add_parser("scaffold", help="Generate starter files for a new locale pack.")
    p_scaf.add_argument("locale_id", help="Exact BCP-47 locale ID (e.g., es, pt-BR, de, fr, ru).")
    p_scaf.add_argument("--root", default=str(ROOT), help="Repository root path.")
    p_scaf.add_argument("--force", action="store_true", help="Overwrite existing starter files.")
    p_scaf.add_argument(
        "--staged",
        action="store_true",
        help="Write the starter under locale/staging/<id>/ only (no registry, identical-to-en, norma or corpus files).",
    )
    p_scaf.set_defaults(func=cmd_scaffold)

    p_ext = sub.add_parser("extract-shard", help="Print the en pack's [diagnostics.*] rows owned by a shard as TOML.")
    p_ext.add_argument("shard", help=f"Shard name: one of {', '.join(DIAGNOSTIC_SHARDS)}.")
    p_ext.add_argument("--out", default=None, help="Write to this path instead of stdout.")
    p_ext.add_argument("--root", default=str(ROOT), help="Repository root path.")
    p_ext.set_defaults(func=cmd_extract_shard)

    p_vsh = sub.add_parser("validate-shard", help="Validate a pack's diagnostics/<shard>.toml against the en slice.")
    p_vsh.add_argument("locale_id", help="Locale ID that owns the shard.")
    p_vsh.add_argument("shard", help=f"Shard name: one of {', '.join(DIAGNOSTIC_SHARDS)}.")
    p_vsh.add_argument("--staged", action="store_true", help="Validate locale/staging/<id>/diagnostics/<shard>.toml.")
    p_vsh.add_argument("--root", default=str(ROOT), help="Repository root path.")
    p_vsh.set_defaults(func=cmd_validate_shard)

    p_pend = sub.add_parser(
        "pending",
        help="List pending surface rows, diagnostics, and stale EBNF renders across translated packs.",
    )
    p_pend.add_argument("locales", nargs="*", help="Translated locale IDs to inspect (default: all translated).")
    p_pend.add_argument("--all", action="store_true", help="Inspect all translated locales in locale/registry.toml.")
    p_pend.add_argument("--root", default=str(ROOT), help="Repository root path.")
    p_pend.add_argument("--json", action="store_true", help="Emit machine-readable JSON manifest.")
    p_pend.add_argument(
        "--fail-if-pending",
        action="store_true",
        help="Exit 1 if any translated pack has pending localization items.",
    )
    p_pend.set_defaults(func=cmd_pending)

    p_prune = sub.add_parser(
        "prune",
        help="Mechanically remove orphaned/retired surface keys and diagnostics from translated packs.",
    )
    p_prune.add_argument("locales", nargs="*", help="Translated locale IDs to prune (default: all translated).")
    p_prune.add_argument("--all", action="store_true", help="Prune all translated locales in locale/registry.toml.")
    p_prune.add_argument("--root", default=str(ROOT), help="Repository root path.")
    p_prune.add_argument("--write", action="store_true", help="Apply removals in place (default: dry-run).")
    p_prune.set_defaults(func=cmd_prune)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
