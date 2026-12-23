#!/usr/bin/env python3
"""Stage-1 gate: every compiler-managed fault variant has one stable ERR code.

The fault registry is `crates/radix-runtime-contract/src/fault_codes.rs`: one
`FaultCode { code: "ERRnnn", family: "...", variant: "..." },` entry per line
inside `pub const FAULT_CODES`, plus `pub const RETIRED_CODES: &[&str]` for
codes whose variant was removed. The declared variants live in the fault files
(`native/norma/src/fault.fab`) as `union <Name>Fault { Variant { payload }, ... }`
declarations; `#` comment lines are stripped before parsing. The built-in
families of `runtime/faults.fab` are read too, via the second `--faults`
argument the stage-1 gate passes (see the header there).

A code is a flat-space `ERRnnn` identity handed out in creation order: the
number carries no meaning and is never derived from errno or a platform
number. A number is fixed once it reaches main: never edited and never reused,
even after the variant is removed (the code moves to RETIRED_CODES). The used
set plus the retired set must therefore be exactly ERR001..ERRnnn, with no
duplicate code and no duplicate (family, variant) pair.

The gate fails, one line per violation, on:

  a  a variant declared in a union with no registry entry;
  b  a registry entry whose (family, variant) is not declared in any union;
  c  a duplicate code;
  d  a duplicate (family, variant) pair;
  e  a code not matching `ERR` + three digits;
  f  a code listed in RETIRED_CODES that still appears in FAULT_CODES;
  g  a numbering gap not covered by a retired code.

Usage:
  scripta/check-fault-registry.py [--registry <fault_codes.rs>]
                                  [--faults <fault.fab>]...
                                  [--faults <other_fault.fab>]

`--registry` defaults to crates/radix-runtime-contract/src/fault_codes.rs and
`--faults` defaults to native/norma/src/fault.fab, both relative to the
repository root (the script's parent directory). Both flags accept fixture
paths; `--faults` is repeatable so a fixture can split its declarations
across files.

Exit codes: 0 clean, 1 violations found, 2 usage or unreadable input.
"""

import re
import sys
import tomllib

if sys.version_info < (3, 11):
    print(
        "check-fault-registry.py: Python 3.11 or newer is required",
        file=sys.stderr,
    )
    sys.exit(2)

from pathlib import Path

# One `ERR` + exactly three digits. `fullmatch` keeps ERR0012 and ERRA01 out.
CODE_RE = re.compile(r"ERR\d{3}")

# A registry row, in the documented one-entry-per-line form.
ENTRY_RE = re.compile(
    r'FaultCode\s*\{\s*code:\s*"([^"]+)"\s*,\s*'
    r'family:\s*"([^"]+)"\s*,\s*variant:\s*"([^"]+)"\s*\}'
)

# Union header: `union Name {` (the rest of the line may close the union or
# hold inline variants).
UNION_RE = re.compile(r"^\s*union\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{(.*)$")

# A variant is an identifier at the start of a line inside the union braces.
# Faber's canonical formatter may put a payload's opening brace and its fields
# on separate lines, so parse_faults tracks nested payload braces and only
# accepts variant names at the union-member depth.
VARIANT_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)")


def parse_registry(path: Path) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Return (entries, retired codes) parsed from the Rust registry."""
    text = path.read_text(encoding="utf-8")
    table = re.search(r"pub const FAULT_CODES\b.*?;", text, re.DOTALL)
    if table is None:
        raise ValueError(f"{path}: no `pub const FAULT_CODES` declaration")
    entries = ENTRY_RE.findall(table.group(0))
    retired_match = re.search(r"pub const RETIRED_CODES\b.*?;", text, re.DOTALL)
    retired = (
        re.findall(r'"([^"]*)"', retired_match.group(0)) if retired_match else []
    )
    return entries, retired


def inline_variants(family: str, text: str) -> list[tuple[str, str]]:
    """Parse `Name, Other { payload }` variants written on the union header."""
    found = []
    for token in text.split(","):
        match = VARIANT_RE.match(token)
        if match:
            found.append((family, match.group(1)))
    return found


def parse_faults(paths: list[Path]) -> list[tuple[str, str]]:
    """Return the declared (family, variant) pairs across the fault files."""
    declared: list[tuple[str, str]] = []
    for path in paths:
        family = None
        depth = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("#"):
                continue
            if family is None:
                match = UNION_RE.match(line)
                if match is None:
                    continue
                family = match.group(1)
                remainder = match.group(2)
                depth = 1
                if "}" in remainder:
                    declared.extend(inline_variants(family, remainder.split("}", 1)[0]))
                    family = None
                    depth = 0
                elif remainder.strip():
                    declared.extend(inline_variants(family, remainder))
                    depth += remainder.count("{") - remainder.count("}")
                continue

            # Only a member at the union's top level begins a variant; fields
            # inside a multiline payload are one level deeper and are ignored.
            if depth == 1 and line.strip().startswith("}"):
                family = None
                depth = 0
                continue
            if depth == 1:
                match = VARIANT_RE.match(line)
                if match:
                    declared.append((family, match.group(1)))
            depth += line.count("{") - line.count("}")
    return declared


def audit(
    entries: list[tuple[str, str, str]],
    retired: list[str],
    declared: list[tuple[str, str]],
    packs: list[Path] | None = None,
) -> list[str]:
    """Return one violation line per defect, in check order."""
    violations: list[str] = []
    declared_set = set(declared)
    seen_codes: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()

    for code, family, variant in entries:
        if CODE_RE.fullmatch(code) is None:
            violations.append(f'malformed code "{code}" (expected ERRnnn)')
        if code in seen_codes:
            violations.append(f"duplicate code {code}")
        seen_codes.add(code)
        pair = (family, variant)
        if pair in seen_pairs:
            violations.append(f"duplicate registry entry {family}::{variant}")
        seen_pairs.add(pair)

    for code in dict.fromkeys(retired):
        if code in seen_codes:
            violations.append(f"retired code {code} is still in FAULT_CODES")

    reported = set()
    for code, family, variant in entries:
        pair = (family, variant)
        if pair not in declared_set and pair not in reported:
            reported.add(pair)
            violations.append(
                f"registry entry {code} {family}::{variant} is not declared "
                "in any fault union"
            )

    for family, variant in dict.fromkeys(declared):
        if (family, variant) not in seen_pairs:
            violations.append(f"variant {family}::{variant} has no registry entry")

    for pack in packs or []:
        try:
            data = load_pack_document(pack)
        except (OSError, tomllib.TOMLDecodeError, PackShardError) as err:
            violations.append(f"locale pack {pack}: cannot read TOML ({err})")
            continue
        diagnostics = data.get("diagnostics", {})
        for code in dict.fromkeys(code for code, _, _ in entries):
            row = diagnostics.get(code)
            if not isinstance(row, dict) or not isinstance(row.get("message"), str):
                violations.append(f"locale pack {pack}: missing diagnostics.{code} message row")

    used = {int(code[3:]) for code in seen_codes if CODE_RE.fullmatch(code) is not None}
    retired_numbers = {
        int(code[3:]) for code in retired if CODE_RE.fullmatch(code) is not None
    }
    covered = used | retired_numbers
    if covered:
        for number in range(1, max(covered) + 1):
            if number not in covered:
                violations.append(
                    f"gap at ERR{number:03d}: neither registered nor retired"
                )
    return violations


def parse_args(argv: list[str]) -> tuple[Path, list[Path], list[Path], list[Path]] | None:
    """Return (registry, fault files, required packs, syntax-only packs), or None on usage error."""
    registry = None
    faults: list[Path] = []
    packs: list[Path] = []
    all_locales = False
    args = argv[1:]
    while args:
        arg = args[0]
        if arg == "--registry" and len(args) >= 2:
            registry = Path(args[1])
            args = args[2:]
        elif arg == "--faults" and len(args) >= 2:
            faults.append(Path(args[1]))
            args = args[2:]
        elif arg == "--pack" and len(args) >= 2:
            packs.append(Path(args[1]))
            args = args[2:]
        elif arg == "--all-locales":
            all_locales = True
            args = args[1:]
        else:
            print(
                "usage: check-fault-registry.py [--registry <fault_codes.rs>] "
                "[--faults <fault.fab>]... [--pack <pack.toml>]... [--all-locales]",
                file=sys.stderr,
            )
            return None
    root = Path(__file__).resolve().parent.parent
    if registry is None:
        registry = root / "crates/radix-runtime-contract/src/fault_codes.rs"
    if not faults:
        faults = [root / "native/norma/src/fault.fab"]
    syntax_only_packs: list[Path] = []
    if not packs:
        with (root / "locale" / "registry.toml").open("rb") as fh:
            registry_data = tomllib.load(fh)
        for entry in registry_data.get("locales", []):
            pack_path = root / "locale" / entry["id"] / "pack.toml"
            role = entry.get("role", "core" if entry["id"] in ("en", "la") else "translated")
            if all_locales or role == "core":
                packs.append(pack_path)
            else:
                syntax_only_packs.append(pack_path)
    return registry, faults, packs, syntax_only_packs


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


def main(argv: list[str]) -> int:
    parsed = parse_args(argv)
    if parsed is None:
        return 2
    registry_path, fault_paths, pack_paths, syntax_only_packs = parsed
    try:
        entries, retired = parse_registry(registry_path)
        declared = parse_faults(fault_paths)
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    violations = audit(entries, retired, declared, pack_paths)
    for pack in syntax_only_packs:
        try:
            load_pack_document(pack)
        except (OSError, tomllib.TOMLDecodeError, PackShardError) as err:
            violations.append(f"locale pack {pack}: cannot read TOML ({err})")
    if violations:
        for violation in violations:
            print(f"violation: {violation}")
        print(
            f"error: {len(violations)} fault registry violation(s)",
            file=sys.stderr,
        )
        return 1

    codes = {code for code, _, _ in entries}
    covered = {int(code[3:]) for code in codes if CODE_RE.fullmatch(code) is not None}
    span = f"ERR001..ERR{max(covered):03d}" if covered else "none"
    print(
        f"ok: {len(codes)} fault code(s) cover {len(set(declared))} variant(s) "
        f"({span})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
