#!/usr/bin/env python3
"""Audit structured diagnostic identity vs legacy prose emit/assert patterns.

Companion to radix-hygiene ``non_renderer_tests_do_not_assert_diagnostic_text``.
Reports likely violations of the reader-locale diagnostic contract:

- production emit sites that still choose human prose or legacy_message args
- non-renderer tests that assert message/help/rendered diagnostic text

Analysis-only by default; pass --strict to exit 1 when actionable findings remain.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATES = ROOT / "crates"

SKIP_DIR_NAMES = {".codex", ".git", "target"}

PRODUCTION_EXEMPT_RELS = {
    "crates/radix-diagnostics/src/diagnostic.rs",
    "crates/radix-module/src/diagnostics/render.rs",
    "crates/radix-module/src/diagnostics/catalog_test.rs",
}

TEST_EXEMPT_RELS = {
    "crates/radix-hygiene/tests/scanner.rs",
    "crates/radix-module/src/diagnostics/render_test.rs",
    "crates/radix-diagnostics/src/diagnostic_test.rs",
    "crates/radix-module/src/locale_test.rs",
    "crates/radix-module/src/locale_test/library_test.rs",
    "crates/radix-module/src/locale_test/pack_test.rs",
    "crates/radix-module/src/locale_test/surface_test.rs",
    "crates/radix-module/src/locale_test/translation_test.rs",
    # Renderer-contract (locale-pack surface): flat [EWI]nnnn template rendering
    # through the installed en/la packs — same class as locale_test.rs.
    "crates/radix-semantic/src/passes/typecheck/queue_stack_test.rs",
    "crates/radix-semantic/src/passes/typecheck/list_operator_test.rs",
    "crates/radix-semantic/src/passes/typecheck/tensor_permute_locale_test.rs",
    "crates/faber-cli-core/src/diagnostic_explain_test.rs",
    "crates/faber-cli-core/src/explain_test.rs",
    "crates/faber-cli-core/src/reference_test.rs",
    "crates/faber-cli-core/src/reference_parse_test.rs",
    "crates/faber-cli-core/src/package_text_contract_test.rs",
}

TEST_COMPACT_PATTERNS = [
    "assertion_message(",
    ".message.contains(",
    ".message.starts_with(",
    ".message.ends_with(",
    ".message.is_empty(",
    ".message.as_str(",
    ".message.clone(",
    ".help.contains(",
    ".help.as_deref(",
    "assert!(.message",
    "assert!(.help",
    "assert!(!.message",
    "assert!(!.help",
    "assert_eq!(.message",
    "assert_eq!(.help",
    "assert_ne!(.message",
    "assert_ne!(.help",
    "assert_eq!(diagnostic.message",
    "assert_eq!(diagnostic.help",
    "assert_eq!(diag.message",
    "assert_eq!(diag.help",
    "assert_ne!(diagnostic.message",
    "assert_ne!(diagnostic.help",
    "assert_ne!(diag.message",
    "assert_ne!(diag.help",
    ".message==",
    ".message!=",
    ".help==",
    ".help!=",
]

FLAT_DIAGNOSTIC_CODE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[EWI][0-9]{4}(?![A-Za-z0-9])")

LEGACY_DIAGNOSTIC_CODE_PREFIXES = (
    "LEX",
    "PARSE",
    "SEM",
    "WARN",
    "LOCALE",
    "READER",
    "PKG",
    "CODEGEN",
    "MIR",
    "AIR",
    "ABI",
)

SUBPROCESS_DIAGNOSTIC_PHRASES = (
    "import cycle detected",
    "package MIR does not yet support library imports",
    "unsafe archive entry",
    "archive package root must contain",
)

DIAGNOSTIC_PROSE_WORDS = (
    " requires ",
    " must ",
    " cannot ",
    " unknown ",
    " invalid ",
    " unsupported",
    " not supported",
    " not implemented",
    " mismatch",
    " reserved",
    " outside",
    " only ",
    " expected ",
    " failed",
)


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    code: str
    detail: str


def rel_posix(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        # Paths outside the repository root.
        return path.as_posix()


def scrub_rust_source(content: str) -> str:
    """Remove comments and string/char literals for compact pattern scans."""
    out: list[str] = []
    i = 0
    n = len(content)
    while i < n:
        ch = content[i]
        nxt = content[i + 1] if i + 1 < n else ""

        if ch == "/" and nxt == "/":
            i += 2
            while i < n and content[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (content[i] == "*" and content[i + 1] == "/"):
                i += 1
            i = min(i + 2, n)
            continue
        if ch == '"':
            i += 1
            while i < n:
                if content[i] == "\\":
                    i += 2
                    continue
                if content[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "r" and nxt in ('"', "#"):
            hash_count = 0
            i += 1
            if content[i] == "#":
                while i < n and content[i] == "#":
                    hash_count += 1
                    i += 1
            if i < n and content[i] == '"':
                i += 1
                while i < n:
                    if hash_count and content[i : i + hash_count + 1] == "#" * hash_count + '"':
                        i += hash_count + 1
                        break
                    if not hash_count and content[i] == '"':
                        i += 1
                        break
                    i += 1
            continue
        if ch == "'":
            i += 1
            while i < n:
                if content[i] == "\\":
                    i += 2
                    continue
                if content[i] == "'":
                    i += 1
                    break
                i += 1
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def compact(content: str) -> str:
    return "".join(ch for ch in scrub_rust_source(content) if not ch.isspace())


def is_rust_test_file(path: Path) -> bool:
    if path.suffix != ".rs":
        return False
    if "tests" in path.parts:
        return True
    rel = rel_posix(path)
    if rel.startswith("private/corpus-matrix/src/exempla_e2e/"):
        return True
    name = path.name
    return name.endswith("_test.rs") or name.endswith(".test.rs") or name == "test_gate.rs"


def is_mir_lane(path: Path) -> bool:
    rel = rel_posix(path)
    return "/mir/" in rel or "/faber/src/script/" in rel or rel.startswith("faber/src/script/")


def iter_rust_files() -> list[Path]:
    files: list[Path] = []
    roots = [CRATES]
    for root in roots:
        for path in sorted(root.rglob("*.rs")):
            if any(part in SKIP_DIR_NAMES for part in path.parts):
                continue
            files.append(path)
    return files


def statement_window(lines: list[str], start: int, *, max_lines: int = 12) -> str:
    chunk: list[str] = []
    for offset in range(max_lines):
        idx = start + offset
        if idx >= len(lines):
            break
        chunk.append(lines[idx])
        joined = "\n".join(chunk)
        if ";" in lines[idx] or joined.count("(") <= joined.count(")"):
            if joined.rstrip().endswith(";") or joined.rstrip().endswith(")"):
                break
    return "\n".join(chunk)


def has_with_code(window: str) -> bool:
    return (
        ".with_code(" in window
        or ".with_id(" in window
        or "Diagnostic::from_id(" in window
        or "Diagnostic::from_id_bridged" in window
    )


def has_issue_arg(window: str) -> bool:
    return 'with_arg("issue"' in window or 'DiagnosticArg::new("issue"' in window


def prose_diagnostic_emit(line: str) -> bool:
    return "Diagnostic::error(" in line or "Diagnostic::warning(" in line


def prose_message_emit(line: str) -> bool:
    if not prose_diagnostic_emit(line):
        return False
    if "format!(" in line:
        return True
    return bool(re.search(r'Diagnostic::(?:error|warning)\(\s*"', line))


def contains_diagnostic_code_token(line: str) -> bool:
    if FLAT_DIAGNOSTIC_CODE_TOKEN_RE.search(line):
        return True
    return any(
        prefix in line and any(ch.isdigit() for ch in line)
        for prefix in LEGACY_DIAGNOSTIC_CODE_PREFIXES
    )


def contains_diagnostic_prose_word(line: str) -> bool:
    return any(word in line for word in DIAGNOSTIC_PROSE_WORDS)


def contains_rendered_diagnostic_text(line: str) -> bool:
    if 'contains("error[' in line or 'contains("warning[' in line:
        return True
    if ".contains(\"" in line and contains_diagnostic_code_token(line):
        return True
    if (
        "diagnostics.contains(\"shape=" in line
        or "diagnostics.contains(&format!(\"shape=" in line
        or "assert_eq!(error.shape," in line
    ) and contains_diagnostic_prose_word(line):
        return True
    if ".contains(\"" in line and any(phrase in line for phrase in SUBPROCESS_DIAGNOSTIC_PHRASES):
        return True
    return False


def has_allow_diagnostic_render_text(lines: list[str], index: int) -> bool:
    allowed = range(max(1, index - 2), index + 1)
    return any("ALLOW_DIAGNOSTIC_RENDER_TEXT" in lines[i - 1] for i in allowed if i <= len(lines))


def audit_test_file(path: Path, content: str, compacted: str) -> list[Finding]:
    rel = rel_posix(path)
    if rel in TEST_EXEMPT_RELS:
        return []

    findings: list[Finding] = []
    lines = content.splitlines()

    for pattern in TEST_COMPACT_PATTERNS:
        if pattern in compacted:
            findings.append(
                Finding(
                    rel,
                    0,
                    "test_message_or_help_assertion",
                    f"compact source matches `{pattern}`",
                )
            )

    for index, line in enumerate(lines, start=1):
        compact_line = compact(line)
        for assertion in ("assert!(", "assert_eq!(", "assert_ne!("):
            if assertion not in compact_line:
                continue
            if ".message" in compact_line or ".help" in compact_line:
                findings.append(
                    Finding(
                        rel,
                        index,
                        "test_message_or_help_assertion",
                        f"{assertion} touches diagnostic message/help field",
                    )
                )

        for assertion in ("assert!(", "assert_eq!(", "assert_ne!("):
            if assertion not in line:
                continue
            if (
                "diagnostics.contains(\"shape=" in line
                or "diagnostics.contains(&format!(\"shape=" in line
                or "error.shape" in line
            ) and contains_diagnostic_prose_word(line):
                if has_allow_diagnostic_render_text(lines, index):
                    continue
                findings.append(
                    Finding(
                        rel,
                        index,
                        "test_rendered_shape_prose",
                        "assertion matches diagnostic shape prose",
                    )
                )

        if not contains_rendered_diagnostic_text(line):
            continue
        if has_allow_diagnostic_render_text(lines, index):
            continue
        findings.append(
            Finding(
                rel,
                index,
                "test_rendered_text_assertion",
                "assertion matches rendered diagnostic text",
            )
        )

    return dedupe_findings(findings)


def audit_production_file(path: Path, content: str) -> list[Finding]:
    rel = rel_posix(path)
    if rel in PRODUCTION_EXEMPT_RELS:
        return []

    findings: list[Finding] = []
    lines = content.splitlines()
    mir_lane = is_mir_lane(path)

    for index, line in enumerate(lines, start=1):
        if 'DiagnosticArg::new("legacy_message"' in line or 'with_arg("legacy_message"' in line:
            findings.append(
                Finding(
                    rel,
                    index,
                    "legacy_message_arg",
                    "emit site attaches legacy_message arg",
                )
            )

        if ".with_help(" in line and "render" not in rel:
            findings.append(
                Finding(
                    rel,
                    index,
                    "emit_with_help",
                    "emit site attaches help prose instead of reader-pack template",
                )
            )

        if not prose_message_emit(line):
            continue
        if mir_lane:
            continue

        window = statement_window(lines, index - 1)
        if has_with_code(window):
            continue

        if has_issue_arg(window):
            findings.append(
                Finding(
                    rel,
                    index,
                    "hybrid_prose_with_issue",
                    "Diagnostic carries issue arg but still chooses prose at emit site",
                )
            )
        else:
            findings.append(
                Finding(
                    rel,
                    index,
                    "prose_diagnostic_emit",
                    "Diagnostic::error/warning uses prose without with_code",
                )
            )

    return dedupe_findings(findings)


def dedupe_findings(findings: list[Finding]) -> list[Finding]:
    seen: set[tuple[str, int, str, str]] = set()
    out: list[Finding] = []
    for finding in findings:
        key = (finding.path, finding.line, finding.code, finding.detail)
        if key in seen:
            continue
        seen.add(key)
        out.append(finding)
    return sorted(out, key=lambda row: (row.code, row.path, row.line, row.detail))


def audit_rust_file(path: Path, content: str) -> tuple[list[Finding], list[Finding]]:
    """Audit one file, compacting only test sources that consume the result."""
    if is_rust_test_file(path):
        return [], audit_test_file(path, content, compact(content))
    return audit_production_file(path, content), []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when actionable diagnostic-identity findings remain",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable findings after the human report",
    )
    args = parser.parse_args()

    production_findings: list[Finding] = []
    test_findings: list[Finding] = []
    rust_files = iter_rust_files()

    for path in rust_files:
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as err:
            print(f"warning: could not read {rel_posix(path)}: {err}", file=sys.stderr)
            continue

        production, tests = audit_rust_file(path, content)
        production_findings.extend(production)
        test_findings.extend(tests)

    by_code: dict[str, list[Finding]] = {}
    for finding in production_findings + test_findings:
        by_code.setdefault(finding.code, []).append(finding)

    sections = [
        ("Legacy message args at emit sites", "legacy_message_arg", "production"),
        ("Emit sites attaching help prose", "emit_with_help", "production"),
        ("Hybrid prose + issue emit sites", "hybrid_prose_with_issue", "production"),
        ("Prose Diagnostic emit without code", "prose_diagnostic_emit", "production"),
        ("Test message/help field assertions", "test_message_or_help_assertion", "tests"),
        ("Test rendered shape prose assertions", "test_rendered_shape_prose", "tests"),
        ("Test rendered diagnostic text assertions", "test_rendered_text_assertion", "tests"),
    ]

    print("=== Diagnostic identity audit ===")
    print(f"scope: {len(rust_files)} Rust files under {CRATES.relative_to(ROOT).as_posix()}")
    print("policy: structured flat [EWI]nnnn DiagnosticId/args at emit sites; renderer owns prose")
    print("note: MIR/systems lane prose emits are excluded from production actionable rows")
    print()

    actionable = 0
    for title, code, lane in sections:
        rows = by_code.get(code, [])
        print(f"--- {title} ({lane}) ---")
        if rows:
            for row in rows:
                location = f"{row.path}:{row.line}" if row.line else row.path
                print(f"  - {location}: {row.detail}")
            actionable += len(rows)
        else:
            print("  (none)")
        print()

    print("--- Informational ---")
    print("  - hygiene enforcement: cargo test -p radix-hygiene non_renderer_tests_do_not_assert_diagnostic_text")
    print("  - renderer tests are allowlisted; integration tests may use ALLOW_DIAGNOSTIC_RENDER_TEXT")
    print("  - normalization boundary files are exempt: diagnostics/diagnostic.rs, diagnostics/render.rs")
    print()

    if actionable:
        print(f"summary: {actionable} likely diagnostic-identity drift item(s)")
        if args.json:
            import json

            payload = {
                "actionable": actionable,
                "findings": [
                    {
                        "path": row.path,
                        "line": row.line,
                        "code": row.code,
                        "detail": row.detail,
                    }
                    for row in production_findings + test_findings
                ],
            }
            print(json.dumps(payload, indent=2))
        return 1 if args.strict else 0

    print("summary: no advisory diagnostic-identity drift detected under current heuristics")
    if args.json:
        import json

        print(json.dumps({"actionable": 0, "findings": []}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
