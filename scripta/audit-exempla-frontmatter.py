#!/usr/bin/env python3
"""Audit exempla corpus files for required +++ TOML frontmatter.

Authority: EBNF.md file frontmatter rules and exempla explain-parity keys
(`term`, `kind`, `category`, …) in design topic: exempla-explain-merge
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXEMPLA = ROOT / "corpus" / "reference"
DELIMITER = "+++"
TOML_MARKER = "+++ toml"
BOM = "\ufeff"

RECOMMENDED_KEYS = ("term", "kind")
GRAMMAR_SCHEMA = "faber-grammar/v1"
DEFAULT_GRAMMAR_SPINE = ROOT / "grammar" / "sources" / "grammar.jsonl"
DEFAULT_COVERAGE_WAIVERS = ROOT / "scripta" / "grammar-coverage-waivers.toml"


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


@dataclass(frozen=True)
class FrontmatterIssue:
    path: str
    code: str
    detail: str


def parse_scalar(raw: str) -> object:
    if raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if raw == "true":
        return True
    if raw == "false":
        return False
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        items = re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', inner)
        if len(items) * 2 + max(0, len(items) - 1) <= len(inner):
            return items
    raise ValueError(f"unsupported frontmatter value: {raw!r}")


def load_frontmatter_toml(text: str) -> dict[str, object]:
    # Frontmatter is TOML, case tables included (`[case]`, `[case.expect]`,
    # which carry a case's known results since corpus/ became their home).
    # Parse it as TOML when the interpreter can; the line parser below is the
    # fallback for interpreters without tomllib and knows flat keys only.
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = None
    if tomllib is not None:
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"invalid frontmatter TOML: {error}") from None
    out: dict[str, object] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_-]*) = (.+)$", stripped)
        if not match:
            raise ValueError(f"unsupported frontmatter line: {stripped!r}")
        key, raw = match.group(1), match.group(2).strip()
        out[key] = parse_scalar(raw)
    return out


def load_grammar_records(path: Path) -> list[dict[str, object]]:
    """Load validated canonical grammar spine records from JSONL."""
    records: list[dict[str, object]] = []
    ids: set[str] = set()
    if not path.is_file():
        raise ValueError(f"grammar spine does not exist: {path}")
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as err:
            raise ValueError(f"{path}:{line_number}: invalid JSONL: {err}") from err
        if record.get("schema") != GRAMMAR_SCHEMA:
            raise ValueError(
                f"{path}:{line_number}: expected schema {GRAMMAR_SCHEMA!r}"
            )
        identifier = record.get("id")
        if not isinstance(identifier, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", identifier
        ):
            raise ValueError(f"{path}:{line_number}: invalid grammar id {identifier!r}")
        if identifier in ids:
            raise ValueError(f"{path}:{line_number}: duplicate grammar id {identifier!r}")
        ids.add(identifier)
        records.append(record)
    if not records:
        raise ValueError(f"{path}: grammar spine is empty")
    return records


def load_grammar_spine(path: Path) -> set[str]:
    """Load the canonical @grammar-2 IDs from the generated JSONL spine."""
    return {str(record["id"]) for record in load_grammar_records(path)}


def grammar_coverage_issues(
    records: list[dict[str, object]],
    cited_ids: set[str],
    waivers: dict[str, str],
) -> list[FrontmatterIssue]:
    """Check citations for live rewrite productions and exact waiver use."""
    live_ids = {
        str(record["id"])
        for record in records
        if record.get("region") == "rewrite" and record.get("status") == "live"
    }
    issues: list[FrontmatterIssue] = []
    for identifier in sorted(set(waivers) - live_ids):
        issues.append(
            FrontmatterIssue(
                "grammar-coverage-waivers.toml",
                "invalid-grammar-coverage-waiver",
                f"waiver names a non-live rewrite id: {identifier}",
            )
        )
    for identifier in sorted(set(waivers) & cited_ids):
        issues.append(
            FrontmatterIssue(
                "grammar-coverage-waivers.toml",
                "cited-grammar-coverage-waiver",
                f"waived id is cited by the corpus: {identifier}",
            )
        )
    for identifier in sorted(live_ids - cited_ids - set(waivers)):
        issues.append(
            FrontmatterIssue(
                "grammar.jsonl",
                "uncovered-live-grammar-id",
                f"live rewrite production has no corpus exemplum: {identifier}",
            )
        )
    return issues


def load_coverage_waivers(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise ValueError(f"grammar coverage waiver file does not exist: {path}")
    try:
        import tomllib
    except ModuleNotFoundError:
        raise ValueError("TOML support is required to read grammar coverage waivers") from None
    try:
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"invalid grammar coverage waiver TOML: {error}") from None
    rows = parsed.get("waiver", [])
    if not isinstance(rows, list):
        raise ValueError("grammar coverage waivers must use [[waiver]] entries")
    waivers: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each grammar coverage waiver must be a table")
        identifier, reason = row.get("id"), row.get("reason")
        if not isinstance(identifier, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", identifier
        ):
            raise ValueError(f"invalid grammar coverage waiver id: {identifier!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"grammar coverage waiver {identifier} needs a reason")
        if identifier in waivers:
            raise ValueError(f"duplicate grammar coverage waiver: {identifier}")
        waivers[identifier] = reason
    return waivers


def validate_grammar_tags(
    parsed: dict[str, object],
    *,
    path: str,
    grammar_ids: set[str],
    require: bool = False,
) -> list[FrontmatterIssue]:
    """Validate an exemplum's grammar tag schema against the live spine."""
    raw = parsed.get("grammar")
    if raw is None:
        if require:
            return [
                FrontmatterIssue(
                    path,
                    "missing-grammar-tags",
                    "missing grammar = [production_id, ...]",
                )
            ]
        return []
    if not isinstance(raw, list) or not raw or any(
        not isinstance(item, str) for item in raw
    ):
        return [
            FrontmatterIssue(
                path,
                "invalid-grammar-tags",
                "grammar must be a non-empty array of strings",
            )
        ]
    duplicates = sorted({item for item in raw if raw.count(item) > 1})
    issues: list[FrontmatterIssue] = []
    if duplicates:
        issues.append(
            FrontmatterIssue(
                path,
                "duplicate-grammar-id",
                "duplicate grammar id(s): " + ", ".join(duplicates),
            )
        )
    unknown = sorted(set(raw) - grammar_ids)
    if unknown:
        issues.append(
            FrontmatterIssue(
                path,
                "unknown-grammar-id",
                "unknown grammar id(s): " + ", ".join(unknown),
            )
        )
    return issues


def audit_file(
    path: Path,
    *,
    grammar_ids: set[str] | None = None,
    require_grammar: bool = False,
    cited_grammar_ids: set[str] | None = None,
) -> list[FrontmatterIssue]:
    try:
        rel = path.relative_to(EXEMPLA).as_posix()
    except ValueError:
        rel = display_path(path)
    text = path.read_text(encoding="utf-8")
    issues: list[FrontmatterIssue] = []

    if text.startswith(BOM):
        issues.append(FrontmatterIssue(rel, "byte-order-mark", "UTF-8 BOM before opening +++"))
        text = text[len(BOM) :]

    first_line = text.splitlines()[0] if text else ""
    # The header is the line-1 bare `+++` pair or a line-1 `+++ toml` section (file sections).
    if first_line not in (DELIMITER, TOML_MARKER):
        if DELIMITER in text:
            issues.append(
                FrontmatterIssue(
                    rel,
                    "opening-delimiter-not-line-1",
                    "+++ must be the first line of the file",
                )
            )
        else:
            issues.append(FrontmatterIssue(rel, "missing-frontmatter", "file does not open with +++"))
        return issues

    # The header ends at the next line starting with `+++`: the closing bare `+++` of the pair,
    # or the next section marker after `+++ toml`.
    close = text.find(f"\n{DELIMITER}", len(first_line))
    if close < 0:
        issues.append(FrontmatterIssue(rel, "unterminated-frontmatter", "no closing +++ delimiter"))
        return issues

    body = text[len(first_line) + 1 : close]
    if not body.strip():
        issues.append(FrontmatterIssue(rel, "empty-frontmatter", "+++ block has no TOML keys"))
        return issues

    try:
        parsed = load_frontmatter_toml(body)
    except ValueError as err:
        issues.append(FrontmatterIssue(rel, "invalid-frontmatter", str(err)))
        return issues

    missing = [key for key in RECOMMENDED_KEYS if key not in parsed]
    if missing:
        issues.append(
            FrontmatterIssue(
                rel,
                "missing-recommended-keys",
                "missing " + ", ".join(missing),
            )
        )
    # An exemplum that lists `explains` terms becomes a `faber explain` entry, and a non-canonical
    # entry must name the canonical term it redirects to, or the embedded reference fails to load at
    # run time and every `faber explain` fails. This mirrors Registry::validate_references in
    # crates/faber/src/explain.rs; checking it here catches it without a build (an English
    # demonstration of free/pure once shipped this way and failed only the release check).
    if parsed.get("explains") and parsed.get("canonical") is False and not parsed.get("canonical_term"):
        issues.append(
            FrontmatterIssue(
                rel,
                "explains-without-canonical-term",
                "lists explains terms with canonical = false but names no canonical_term: "
                "drop explains (the canonical exemplum owns the term) or add canonical_term",
            )
        )
    if grammar_ids is not None:
        raw_grammar = parsed.get("grammar")
        if cited_grammar_ids is not None and isinstance(raw_grammar, list):
            cited_grammar_ids.update(item for item in raw_grammar if isinstance(item, str))
        issues.extend(
            validate_grammar_tags(
                parsed,
                path=rel,
                grammar_ids=grammar_ids,
                require=require_grammar,
            )
        )
    return issues


def collect_fab_files(inputs: list[str]) -> list[Path]:
    if not inputs:
        return sorted(EXEMPLA.rglob("*.fab"))
    files: set[Path] = set()
    for raw in inputs:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        if candidate.is_dir():
            files.update(candidate.rglob("*.fab"))
        elif candidate.is_file() and candidate.suffix == ".fab":
            files.add(candidate)
        else:
            raise ValueError(f"corpus path is not a .fab file or directory: {raw}")
    return sorted(files)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when any selected exemplum has an actionable issue",
    )
    parser.add_argument(
        "--grammar-spine",
        type=Path,
        help=(
            "validate grammar = [...] tags against this grammar.jsonl spine; "
            "defaults to grammar/sources/grammar.jsonl when supplied"
        ),
    )
    parser.add_argument(
        "--require-grammar",
        action="store_true",
        help="require grammar = [...] on every selected exemplum",
    )
    parser.add_argument(
        "--require-coverage",
        action="store_true",
        help="require every live rewrite production to be cited on a full-corpus run",
    )
    parser.add_argument(
        "--coverage-waivers",
        type=Path,
        default=DEFAULT_COVERAGE_WAIVERS,
        help="TOML waiver list for --require-coverage",
    )
    parser.add_argument("paths", nargs="*", help="corpus .fab file or directory (default: all)")
    args = parser.parse_args()

    spine_path = args.grammar_spine
    if (args.require_grammar or args.require_coverage) and spine_path is None:
        spine_path = DEFAULT_GRAMMAR_SPINE
    grammar_ids = load_grammar_spine(spine_path) if spine_path is not None else None

    fab_files = collect_fab_files(args.paths)
    issues: list[FrontmatterIssue] = []
    cited_grammar_ids: set[str] = set()
    for path in fab_files:
        issues.extend(
            audit_file(
                path,
                grammar_ids=grammar_ids,
                require_grammar=args.require_grammar,
                cited_grammar_ids=(
                    cited_grammar_ids if args.require_coverage and not args.paths else None
                ),
            )
        )
    if args.require_coverage and not args.paths:
        records = load_grammar_records(spine_path or DEFAULT_GRAMMAR_SPINE)
        issues.extend(
            grammar_coverage_issues(
                records,
                cited_grammar_ids,
                load_coverage_waivers(args.coverage_waivers),
            )
        )

    by_code: dict[str, list[FrontmatterIssue]] = {}
    for issue in issues:
        by_code.setdefault(issue.code, []).append(issue)

    print("=== Exempla frontmatter audit ===")
    print(f"corpus: {len(fab_files)} .fab files under {display_path(EXEMPLA)}")
    print()

    sections = [
        ("Missing +++ frontmatter", "missing-frontmatter"),
        ("Malformed frontmatter", "opening-delimiter-not-line-1"),
        ("Unterminated frontmatter", "unterminated-frontmatter"),
        ("Invalid frontmatter TOML", "invalid-frontmatter"),
        ("UTF-8 BOM before frontmatter", "byte-order-mark"),
        ("Empty frontmatter body", "empty-frontmatter"),
        ("Missing recommended explain keys", "missing-recommended-keys"),
        ("Non-canonical explain entries without canonical_term", "explains-without-canonical-term"),
        ("Missing grammar tags", "missing-grammar-tags"),
        ("Invalid grammar tag schema", "invalid-grammar-tags"),
        ("Duplicate grammar IDs", "duplicate-grammar-id"),
        ("Unknown grammar IDs", "unknown-grammar-id"),
        ("Uncovered live rewrite grammar IDs", "uncovered-live-grammar-id"),
        ("Invalid grammar coverage waivers", "invalid-grammar-coverage-waiver"),
        ("Cited waived grammar IDs", "cited-grammar-coverage-waiver"),
    ]

    actionable_codes = {
        "missing-frontmatter",
        "opening-delimiter-not-line-1",
        "unterminated-frontmatter",
        "invalid-frontmatter",
        "byte-order-mark",
        "empty-frontmatter",
        "explains-without-canonical-term",
        "missing-grammar-tags",
        "invalid-grammar-tags",
        "duplicate-grammar-id",
        "unknown-grammar-id",
        "uncovered-live-grammar-id",
        "invalid-grammar-coverage-waiver",
        "cited-grammar-coverage-waiver",
    }

    actionable = 0
    for title, code in sections:
        rows = sorted(by_code.get(code, []), key=lambda row: row.path)
        print(f"--- {title} ---")
        if rows:
            for row in rows:
                print(f"  - {row.path}: {row.detail}")
            if code in actionable_codes:
                actionable += len(rows)
        else:
            print("  (none)")
        print()

    if actionable:
        print(f"summary: {actionable} file(s) need frontmatter fixes")
        return 1 if args.strict else 0

    advisory = len(issues)
    if advisory:
        print(f"summary: frontmatter present; {advisory} advisory item(s) on recommended keys")
        return 0

    print("summary: all exempla files have valid +++ frontmatter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
