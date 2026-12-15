#!/usr/bin/env python3
"""Stage-1 gate: central compiler diagnostic code registry invariants.

Validates `crates/radix-diagnostics/src/registry.rs` (the `define_diagnostic_registry!`
table and `RETIRED_DIAGNOSTIC_CODES`) and checks parity with the frozen allocation
baseline (`docs/design/diagnostic-code-allocation.tsv`) when `--baseline` is enabled.

A compiler diagnostic code is a fixed 5-character `[EWI][0-9]{4}` identity allocated
in pure creation order per prefix (`E0001`.., `W0001`.., `I0001`..):
- `E`: `Severity::Error`
- `W`: `Severity::Warning`
- `I`: `Severity::Info`

Once published, a code is immutable and never reused: removed diagnostics move their
code to `RETIRED_DIAGNOSTIC_CODES`.

The gate fails, one line per violation, on:
  a  an active or retired code not matching `[EWI][0-9]{4}` (`0001`..`9999`);
  b  a duplicate code within active or retired tables;
  c  a retired code reused in the active registry;
  d  an invalid or duplicate `DiagnosticId` variant name;
  e  a prefix/severity mismatch (`E`!=Error, `W`!=Warning, `I`!=Info);
  f  an unretired numbering gap inside `0001..N` for any non-empty prefix;
  g  unsorted active entries (required for `O(log n)` binary search);
  h  drift between `registry.rs` and the frozen baseline TSV (when checked);
  i  invalid or duplicate `DEPRECATION_SPECS` metadata (unknown `DiagnosticId`,
     invalid category, empty `since`, malformed `MigrationId`, `retired >= purged`,
     or sunset-ratchet breach where `Edition::LATEST >= purged`);
  j  reintroduction of the retired `legacy_bridge.rs` file;
  k  locale-pack diagnostic keys outside active `DIAGNOSTIC_CODES` (plus the
     temporary `FAULT_CODES` `ERRnnn` allowlist pending #7578) or any retired
     nested `[diagnostics.<CODE>.issues.*]` subtable.

Usage:
  scripta/check-diagnostic-registry.py [--registry <registry.rs>]
                                       [--edition-rs <edition.rs>]
                                       [--baseline <allocation.tsv> | --no-baseline]
                                       [--locale-dir <locale/> | --no-locale-packs]
                                       [--fault-codes-rs <fault_codes.rs>]

Exit codes: 0 clean, 1 violations found, 2 usage or unreadable input.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

if sys.version_info < (3, 11):
    print(
        "check-diagnostic-registry.py: Python 3.11 or newer is required",
        file=sys.stderr,
    )
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "crates/radix-diagnostics/src/registry.rs"
DEFAULT_EDITION_RS = ROOT / "crates/radix-diagnostics/src/edition.rs"
DEFAULT_BASELINE = ROOT / "docs/design/diagnostic-code-allocation.tsv"
DEFAULT_LOCALE_DIR = ROOT / "locale"
DEFAULT_FAULT_CODES_RS = ROOT / "crates/radix-runtime-contract/src/fault_codes.rs"

CODE_RE = re.compile(r"^[EWI](\d{4})$")
FAULT_CODE_RE = re.compile(r'code:\s*"(ERR\d{3})"')
IDENT_RE = re.compile(r"^[A-Z][A-Za-z0-9]*$")
MIGRATION_ID_RE = re.compile(r"^[a-z][a-z0-9-]*$")
ENTRY_RE = re.compile(
    r'^\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*"([^"]*)"\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*,?$'
)
RETIRED_LITERAL_RE = re.compile(r'^"([^"]*)"$')
DEPRECATION_CATEGORIES = frozenset(
    {"Syntax", "Glyph", "Spelling", "Behavior", "Intrinsic", "Api", "ManifestCli"}
)
PREFIX_SEVERITY = {"E": "Error", "W": "Warning", "I": "Info"}
TSV_HEADER = ("code", "diagnostic_id", "severity", "old_code", "old_issue", "status")


def _strip_line_comments(text: str) -> list[str]:
    """Strip `//` line comments and empty lines while keeping non-empty statements."""
    cleaned: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"//.*$", "", raw).strip()
        if line:
            cleaned.append(line)
    return cleaned


def parse_registry(path: Path) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Return `(active_entries, retired_codes)` parsed from `registry.rs`.

    Each active entry is `(diagnostic_id, code, severity)`. Rejects malformed
    rows or unparseable tokens rather than silently skipping them.
    """
    text = path.read_text(encoding="utf-8")

    # Find the macro invocation (skipping `macro_rules! define_diagnostic_registry`).
    invocations = list(re.finditer(r"(?<!macro_rules!\s)define_diagnostic_registry!\s*\{", text))
    if not invocations:
        raise ValueError(f"{path}: no `define_diagnostic_registry! {{ ... }}` invocation found")
    start = invocations[-1].end()
    end = text.find("}", start)
    if end == -1:
        raise ValueError(f"{path}: unterminated `define_diagnostic_registry!` block")
    body = text[start:end]
    entries: list[tuple[str, str, str]] = []
    for line in _strip_line_comments(body):
        match = ENTRY_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"{path}: malformed registry row in `define_diagnostic_registry!`: {line!r}")
        entries.append((match.group(1), match.group(2), match.group(3)))

    retired_match = re.search(
        r"pub const RETIRED_DIAGNOSTIC_CODES\b[^=]*=\s*&\[(.*?)\];",
        text,
        re.DOTALL,
    )
    if retired_match is None:
        raise ValueError(f"{path}: no `pub const RETIRED_DIAGNOSTIC_CODES` declaration")
    retired_body = " ".join(_strip_line_comments(retired_match.group(1))).strip()
    retired: list[str] = []
    if retired_body:
        for raw_token in retired_body.split(","):
            token = raw_token.strip()
            if not token:
                continue
            lit = RETIRED_LITERAL_RE.fullmatch(token)
            if lit is None:
                raise ValueError(f"{path}: malformed token in `RETIRED_DIAGNOSTIC_CODES`: {token!r}")
            retired.append(lit.group(1))
    return entries, retired


CANONICAL_LOCALES = ("en", "la")


def parse_fault_codes(path: Path) -> set[str]:
    """Return runtime `ERRnnn` fault codes declared in `fault_codes.rs` (temporary allowlist pending #7578)."""
    text = path.read_text(encoding="utf-8")
    return set(FAULT_CODE_RE.findall(text))


def check_locale_packs(
    locale_dir: Path,
    active_codes: set[str],
    retired_codes: set[str],
    fault_codes: set[str],
) -> tuple[list[str], int]:
    """Validate every `<locale_dir>/*/pack.toml` diagnostic table against the flat registry.

    Requires both canonical packs (`en` and `la`) to exist and match `active_codes`
    1-to-1 (plus any temporary runtime `ERRnnn` fault codes), and forbids retired
    codes, legacy prefixes, and nested `[diagnostics.<CODE>.issues.*]` subtables
    across every pack in `locale_dir`.
    """
    pack_paths = sorted(locale_dir.glob("*/pack.toml"))
    if not pack_paths:
        raise ValueError(f"{locale_dir}: no */pack.toml files found")

    violations: list[str] = []
    packs_by_locale: dict[str, Path] = {p.parent.name: p for p in pack_paths}
    for required_locale in CANONICAL_LOCALES:
        if required_locale not in packs_by_locale:
            violations.append(
                f"{locale_dir}: missing required canonical locale pack `{required_locale}/pack.toml`"
            )

    for pack_path in pack_paths:
        locale_id = pack_path.parent.name
        try:
            rel = pack_path.relative_to(ROOT).as_posix()
        except ValueError:
            rel = pack_path.as_posix()
        try:
            data = tomllib.loads(pack_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"{rel}: invalid TOML: {exc}") from exc

        diagnostics = data.get("diagnostics", {})
        if not isinstance(diagnostics, dict):
            violations.append(f"{rel}: [diagnostics] must be a TOML table")
            continue

        # Also merge optional sibling `diagnostics/*.toml` shards so sharded packs
        # are checked for retired/unknown codes and forbidden nested `issues.*`.
        shard_dir = pack_path.parent / "diagnostics"
        if shard_dir.is_dir():
            diagnostics = dict(diagnostics)
            for shard in sorted(shard_dir.glob("*.toml")):
                try:
                    shard_data = tomllib.loads(shard.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
                    raise ValueError(f"{shard}: invalid TOML: {exc}") from exc
                shard_diags = shard_data.get("diagnostics", {})
                if not isinstance(shard_diags, dict):
                    violations.append(f"{shard}: [diagnostics] must be a TOML table")
                    continue
                for code, row in shard_diags.items():
                    diagnostics[code] = row

        for code, row in sorted(diagnostics.items()):
            if isinstance(row, dict) and "issues" in row:
                violations.append(
                    f"{rel}: retired nested [diagnostics.{code}.issues.*] subtable is forbidden"
                )
            if code in retired_codes:
                violations.append(f"{rel}: retired diagnostic code present in pack: {code}")
            elif code not in active_codes and code not in fault_codes:
                violations.append(
                    f"{rel}: diagnostic code {code!r} is neither in DIAGNOSTIC_CODES nor the temporary runtime fault allowlist"
                )

        if locale_id in CANONICAL_LOCALES:
            present = set(diagnostics)
            missing = sorted(active_codes - present)
            if missing:
                sample = ", ".join(missing[:10])
                suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
                violations.append(
                    f"{rel}: missing active DIAGNOSTIC_CODES entries: {sample}{suffix}"
                )

    return violations, len(pack_paths)


def parse_editions(path: Path) -> tuple[list[str], str]:
    """Return `(all_editions_in_order, latest_edition)` parsed from `edition.rs`."""
    text = path.read_text(encoding="utf-8")
    all_match = re.search(
        r"pub const ALL\b[^=]*=\s*&\[(.*?)\];",
        text,
        re.DOTALL,
    )
    if all_match is None:
        raise ValueError(f"{path}: no `pub const ALL` edition order declaration found")
    all_editions = re.findall(r"(?:Self|Edition)::([A-Za-z_][A-Za-z0-9_]*)", all_match.group(1))
    if not all_editions:
        raise ValueError(f"{path}: `Edition::ALL` contains zero edition variants")

    latest_match = re.search(
        r"pub const LATEST\b[^=]*=\s*(?:Self|Edition)::([A-Za-z_][A-Za-z0-9_]*)\s*;",
        text,
    )
    if latest_match is None:
        raise ValueError(f"{path}: no `pub const LATEST` edition declaration found")
    return all_editions, latest_match.group(1)


def _parse_option_edition(raw: str, path: Path, field: str) -> str | None:
    value = raw.strip()
    if value == "None":
        return None
    match = re.fullmatch(r"Some\(\s*Edition::([A-Za-z_][A-Za-z0-9_]*)\s*\)", value)
    if match is None:
        raise ValueError(f"{path}: malformed `{field}` in DeprecationSpec: {value!r}")
    return match.group(1)


def _parse_option_migration(raw: str, path: Path) -> str | None:
    value = raw.strip()
    if value == "None":
        return None
    match = re.fullmatch(r'Some\(\s*MigrationId\(\s*"([^"]*)"\s*\)\s*\)', value)
    if match is None:
        raise ValueError(f"{path}: malformed `migration` in DeprecationSpec: {value!r}")
    return match.group(1)


def parse_deprecation_specs(path: Path) -> list[dict[str, str | None]]:
    """Return parsed `DEPRECATION_SPECS` rows from `registry.rs` (empty if table absent)."""
    text = path.read_text(encoding="utf-8")
    decl_match = re.search(
        r"pub const DEPRECATION_SPECS\b[^=]*=\s*&\[(.*?)\];",
        text,
        re.DOTALL,
    )
    if decl_match is None:
        return []

    body = "\n".join(_strip_line_comments(decl_match.group(1))).strip()
    if not body:
        return []

    specs: list[dict[str, str | None]] = []
    pos = 0
    while pos < len(body):
        while pos < len(body) and body[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(body):
            break
        head = re.match(r"DeprecationSpec\s*\{", body[pos:])
        if head is None:
            raise ValueError(
                f"{path}: unexpected token in `DEPRECATION_SPECS`: {body[pos:pos + 40]!r}"
            )
        block_start = pos + head.end()
        block_end = body.find("}", block_start)
        if block_end == -1:
            raise ValueError(f"{path}: unterminated `DeprecationSpec` block in `DEPRECATION_SPECS`")
        block = body[block_start:block_end]
        pos = block_end + 1

        fields: dict[str, str] = {}
        for item in block.split(","):
            entry = item.strip()
            if not entry:
                continue
            if ":" not in entry:
                raise ValueError(f"{path}: malformed field in DeprecationSpec: {entry!r}")
            key, val = entry.split(":", 1)
            fields[key.strip()] = val.strip()

        required = ("diagnostic", "category", "since", "retired", "purged", "migration")
        missing = [k for k in required if k not in fields]
        if missing:
            raise ValueError(f"{path}: DeprecationSpec missing field(s): {', '.join(missing)}")
        extra = sorted(set(fields) - set(required))
        if extra:
            raise ValueError(f"{path}: DeprecationSpec unknown field(s): {', '.join(extra)}")

        diag_m = re.fullmatch(r"DiagnosticId::([A-Za-z_][A-Za-z0-9_]*)", fields["diagnostic"])
        if diag_m is None:
            raise ValueError(f"{path}: malformed `diagnostic` in DeprecationSpec: {fields['diagnostic']!r}")
        cat_m = re.fullmatch(r"DeprecationCategory::([A-Za-z_][A-Za-z0-9_]*)", fields["category"])
        if cat_m is None:
            raise ValueError(f"{path}: malformed `category` in DeprecationSpec: {fields['category']!r}")
        since_m = re.fullmatch(r'"([^"]*)"', fields["since"])
        if since_m is None:
            raise ValueError(f"{path}: malformed `since` in DeprecationSpec: {fields['since']!r}")

        specs.append(
            {
                "diagnostic": diag_m.group(1),
                "category": cat_m.group(1),
                "since": since_m.group(1),
                "retired": _parse_option_edition(fields["retired"], path, "retired"),
                "purged": _parse_option_edition(fields["purged"], path, "purged"),
                "migration": _parse_option_migration(fields["migration"], path),
            }
        )
    return specs


def parse_baseline_tsv_full(
    path: Path,
) -> tuple[list[tuple[str, str, str]], list[str], list[tuple[str, str, str]]]:
    """Return `(active_entries, retired_codes, legacy_rows)` from `diagnostic-code-allocation.tsv`.

    `legacy_rows` contains `(diagnostic_id, old_code, old_issue)` for active entries,
    sorted by `code` (matching `registry.rs` discriminant order).
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path}: baseline TSV is empty")
    header = tuple(lines[0].split("\t"))
    if header != TSV_HEADER:
        raise ValueError(f"{path}: unexpected header {header!r}; expected {TSV_HEADER!r}")
    active_with_legacy: list[tuple[str, str, str, str, str]] = []
    retired: list[str] = []
    for lineno, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != len(TSV_HEADER):
            raise ValueError(f"{path}:{lineno}: expected {len(TSV_HEADER)} columns, got {len(parts)}")
        code, diag_id, severity, old_code, old_issue, status = parts
        if status == "active":
            active_with_legacy.append((code, diag_id, severity, old_code, old_issue))
        elif status == "retired":
            retired.append(code)
        else:
            raise ValueError(f"{path}:{lineno}: invalid status {status!r}")
    active_with_legacy.sort(key=lambda row: row[0])
    active = [(diag_id, code, severity) for code, diag_id, severity, _, _ in active_with_legacy]
    legacy = [(diag_id, old_code, old_issue) for _, diag_id, _, old_code, old_issue in active_with_legacy]
    return active, retired, legacy


def parse_baseline_tsv(path: Path) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Return `(active_entries, retired_codes)` from `diagnostic-code-allocation.tsv`."""
    active, retired, _ = parse_baseline_tsv_full(path)
    return active, retired


def parse_valid_code(code: str) -> tuple[str, int] | None:
    """Parse `[EWI]nnnn` with `0001 <= nnnn <= 9999`, or None."""
    match = CODE_RE.fullmatch(code)
    if match is None:
        return None
    num = int(match.group(1))
    if num == 0:
        return None
    return code[0], num


def check_registry(
    active: list[tuple[str, str, str]],
    retired: list[str],
    baseline: tuple[list[tuple[str, str, str]], list[str]] | None = None,
    deprecation_specs: list[dict[str, str | None]] | None = None,
    editions: tuple[list[str], str] | None = None,
) -> list[str]:
    """Return all registry invariant violations (empty list means clean)."""
    violations: list[str] = []
    if not active:
        violations.append("registry contains zero active diagnostic entries")

    seen_active_codes: set[str] = set()
    seen_ids: set[str] = set()
    nums_by_prefix: dict[str, set[int]] = {"E": set(), "W": set(), "I": set()}
    prev_code: str | None = None

    for diag_id, code, severity in active:
        parsed = parse_valid_code(code)
        if parsed is None:
            violations.append(f"invalid active diagnostic code format: {code!r} ({diag_id})")
        else:
            prefix, num = parsed
            expected_sev = PREFIX_SEVERITY[prefix]
            if severity != expected_sev:
                violations.append(
                    f"prefix/severity mismatch: {code} ({diag_id}) has {severity!r}, expected {expected_sev!r}"
                )
            nums_by_prefix[prefix].add(num)

        if not IDENT_RE.fullmatch(diag_id):
            violations.append(f"invalid DiagnosticId variant name: {diag_id!r} ({code})")
        if diag_id in seen_ids:
            violations.append(f"duplicate DiagnosticId variant: {diag_id}")
        seen_ids.add(diag_id)

        if code in seen_active_codes:
            violations.append(f"duplicate active diagnostic code: {code}")
        seen_active_codes.add(code)

        if prev_code is not None and not (prev_code < code):
            violations.append(f"active registry not strictly sorted by code: {prev_code} before {code}")
        prev_code = code

    seen_retired_codes: set[str] = set()
    for code in retired:
        parsed = parse_valid_code(code)
        if parsed is None:
            violations.append(f"invalid retired diagnostic code format: {code!r}")
        else:
            prefix, num = parsed
            nums_by_prefix[prefix].add(num)
        if code in seen_retired_codes:
            violations.append(f"duplicate retired diagnostic code: {code}")
        seen_retired_codes.add(code)
        if code in seen_active_codes:
            violations.append(f"retired diagnostic code reused in active registry: {code}")

    for prefix, nums in sorted(nums_by_prefix.items()):
        if not nums:
            continue
        highest = max(nums)
        missing = sorted(set(range(1, highest + 1)) - nums)
        if missing:
            sample = ", ".join(f"{prefix}{n:04d}" for n in missing[:10])
            suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
            violations.append(
                f"prefix {prefix} has unretired numbering gap(s) in {prefix}0001..{prefix}{highest:04d}: {sample}{suffix}"
            )

    if baseline is not None:
        base_active, base_retired = baseline
        reg_active_set = set(active)
        base_active_set = set(base_active)
        for row in sorted(base_active_set - reg_active_set, key=lambda r: r[1]):
            violations.append(f"baseline active entry missing or altered in registry.rs: {row[1]} ({row[0]}, {row[2]})")
        for row in sorted(reg_active_set - base_active_set, key=lambda r: r[1]):
            violations.append(f"registry.rs active entry absent from baseline TSV: {row[1]} ({row[0]}, {row[2]})")
        reg_retired_set = set(retired)
        base_retired_set = set(base_retired)
        for code in sorted(base_retired_set - reg_retired_set):
            violations.append(f"baseline retired code missing from registry.rs: {code}")
        for code in sorted(reg_retired_set - base_retired_set):
            violations.append(f"registry.rs retired code absent from baseline TSV: {code}")

    if deprecation_specs:
        edition_order: dict[str, int] = {}
        latest_edition: str | None = None
        if editions is not None:
            all_editions, latest_edition = editions
            edition_order = {name: idx for idx, name in enumerate(all_editions)}
            if latest_edition not in edition_order:
                violations.append(
                    f"Edition::LATEST ({latest_edition}) is not listed in Edition::ALL ({all_editions})"
                )

        seen_spec_ids: set[str] = set()
        for spec in deprecation_specs:
            diag_id = spec["diagnostic"] or ""
            category = spec["category"] or ""
            since = spec["since"] or ""
            ret_ed = spec["retired"]
            purged_ed = spec["purged"]
            migration = spec["migration"]

            if diag_id not in seen_ids:
                violations.append(
                    f"DeprecationSpec references unknown or inactive DiagnosticId: {diag_id}"
                )
            if diag_id in seen_spec_ids:
                violations.append(f"duplicate DeprecationSpec for DiagnosticId: {diag_id}")
            seen_spec_ids.add(diag_id)

            if category not in DEPRECATION_CATEGORIES:
                violations.append(
                    f"DeprecationSpec for {diag_id} has invalid category: {category!r}"
                )
            if not since.strip():
                violations.append(f"DeprecationSpec for {diag_id} has empty `since` version")
            if migration is not None and not MIGRATION_ID_RE.fullmatch(migration):
                violations.append(
                    f"DeprecationSpec for {diag_id} has invalid migration id {migration!r} (expected lowercase kebab-case)"
                )

            if ret_ed is not None and edition_order and ret_ed not in edition_order:
                violations.append(
                    f"DeprecationSpec for {diag_id} references unknown retired edition: {ret_ed}"
                )
            if purged_ed is not None and edition_order and purged_ed not in edition_order:
                violations.append(
                    f"DeprecationSpec for {diag_id} references unknown purged edition: {purged_ed}"
                )
            if (
                ret_ed is not None
                and purged_ed is not None
                and ret_ed in edition_order
                and purged_ed in edition_order
                and edition_order[ret_ed] >= edition_order[purged_ed]
            ):
                violations.append(
                    f"DeprecationSpec for {diag_id} must satisfy retired ({ret_ed}) < purged ({purged_ed})"
                )
            if (
                purged_ed is not None
                and latest_edition is not None
                and purged_ed in edition_order
                and latest_edition in edition_order
                and edition_order[latest_edition] >= edition_order[purged_ed]
            ):
                violations.append(
                    f"sunset ratchet: {diag_id} has purged = Some(Edition::{purged_ed}) <= Edition::LATEST ({latest_edition}); delete its recognizer and move its code to RETIRED_DIAGNOSTIC_CODES"
                )

    return violations


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage-1 gate validating the central [EWI]nnnn diagnostic code registry."
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
        help="Path to registry.rs (default: crates/radix-diagnostics/src/registry.rs).",
    )
    parser.add_argument(
        "--edition-rs",
        type=Path,
        default=DEFAULT_EDITION_RS,
        help="Path to edition.rs (default: crates/radix-diagnostics/src/edition.rs).",
    )
    parser.add_argument(
        "--fault-codes-rs",
        type=Path,
        default=DEFAULT_FAULT_CODES_RS,
        help="Path to fault_codes.rs for the temporary ERRnnn runtime allowlist.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Frozen baseline TSV to cross-check (default: docs/design/diagnostic-code-allocation.tsv if present).",
    )
    group.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip cross-checking against the baseline TSV.",
    )
    locale_group = parser.add_mutually_exclusive_group()
    locale_group.add_argument(
        "--locale-dir",
        type=Path,
        default=None,
        help="Locale directory containing */pack.toml files to validate (default: locale/ when using the default registry).",
    )
    locale_group.add_argument(
        "--no-locale-packs",
        action="store_true",
        help="Skip validating locale/*/pack.toml diagnostic keys.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        active, retired = parse_registry(args.registry)
        deprecation_specs = parse_deprecation_specs(args.registry)
        editions = parse_editions(args.edition_rs) if args.edition_rs.is_file() else None
        baseline = None
        if not args.no_baseline:
            baseline_path = args.baseline if args.baseline is not None else DEFAULT_BASELINE
            if args.baseline is not None or baseline_path.is_file():
                base_active, base_retired = parse_baseline_tsv(baseline_path)
                baseline = (base_active, base_retired)

        locale_dir: Path | None = None
        if not args.no_locale_packs:
            if args.locale_dir is not None:
                locale_dir = args.locale_dir
            elif args.registry.resolve() == DEFAULT_REGISTRY.resolve() and DEFAULT_LOCALE_DIR.is_dir():
                locale_dir = DEFAULT_LOCALE_DIR

        fault_codes = (
            parse_fault_codes(args.fault_codes_rs)
            if locale_dir is not None and args.fault_codes_rs.is_file()
            else set()
        )
    except (OSError, ValueError) as exc:
        print(f"check-diagnostic-registry.py: {exc}", file=sys.stderr)
        return 2

    violations = check_registry(
        active,
        retired,
        baseline=baseline,
        deprecation_specs=deprecation_specs,
        editions=editions,
    )

    legacy_bridge_path = args.registry.with_name("legacy_bridge.rs")
    if legacy_bridge_path.exists():
        violations.append(
            f"retired legacy_bridge.rs must not be reintroduced: {legacy_bridge_path}"
        )

    pack_count = 0
    if locale_dir is not None:
        try:
            pack_violations, pack_count = check_locale_packs(
                locale_dir,
                {code for _, code, _ in active},
                set(retired),
                fault_codes,
            )
        except (OSError, ValueError) as exc:
            print(f"check-diagnostic-registry.py: {exc}", file=sys.stderr)
            return 2
        violations.extend(pack_violations)

    if violations:
        for item in violations:
            print(item, file=sys.stderr)
        return 1

    notes = []
    if baseline is not None:
        notes.append("baseline parity verified")
    if pack_count:
        notes.append(f"{pack_count} locale packs verified")
    suffix = f" ({', '.join(notes)})" if notes else ""
    print(
        f"diagnostic registry ok: {len(active)} active, {len(retired)} retired, "
        f"{len(deprecation_specs)} deprecation spec(s){suffix}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
