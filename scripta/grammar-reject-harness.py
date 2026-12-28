#!/usr/bin/env python3
"""Run corpus reject exempla against the Faber checker.

Each selected ``.fab`` carries its reject oracle in its ``+++ toml`` header as
``diagnostics = ["CODE:issue", ...]`` (operator decision 2026-11-04): the stable
diagnostic identities the checker must draw, one token per list entry.  Token
entries normalize the shapes the retired ``.expected`` sidecars wrote — a bare
``CODE:issue``, the checker wrapper ``error[CODE:issue]`` and the runner's
dotted ``error: CODE.issue`` — and a file whose header carries no ``diagnostics``
key is not a reject oracle and is skipped.  Paths and rendered prose are
deliberately not part of the oracle.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

# The script directory is sys.path[0] when this file runs as a script.
from fab_sections import diagnostics_from_header

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = Path(__file__).with_name("audit-exempla-frontmatter.py")
DEFAULT_SPINE = ROOT / "grammar" / "sources" / "grammar.jsonl"
ALLOCATION_TSV = ROOT / "docs" / "design" / "diagnostic-code-allocation.tsv"
FLAT_CODE_RE = re.compile(r"^[EWI][0-9]{4}$")


def load_flat_to_legacy() -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not ALLOCATION_TSV.is_file():
        return mapping
    with ALLOCATION_TSV.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("status") != "active":
                continue
            code = row.get("code", "")
            old_code = row.get("old_code", "")
            old_issue = row.get("old_issue", "")
            if code and old_code:
                mapping[code] = f"{old_code}:{old_issue}" if old_issue else old_code
    return mapping


def output_contains_token(output: str, token: str, flat_to_legacy: dict[str, str]) -> bool:
    if token in output:
        return True
    if FLAT_CODE_RE.match(token):
        legacy = flat_to_legacy.get(token)
        if legacy and legacy in output:
            return True
    return False


def load_audit_module():
    spec = importlib.util.spec_from_file_location("audit_exempla_frontmatter", AUDIT_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {AUDIT_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def collect_files(inputs: list[str]) -> list[Path]:
    if not inputs:
        raise ValueError("select at least one reject .fab or directory")
    files: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        if not path.is_absolute():
            path = ROOT / path
        if path.is_dir():
            files.update(path.rglob("*.fab"))
        elif path.is_file() and path.suffix == ".fab":
            files.add(path)
        else:
            raise ValueError(f"not a .fab file or directory: {raw}")
    return sorted(files)


def frontmatter(text: str) -> str:
    """The header TOML text: the line-1 bare `+++` pair or a `+++ toml` section."""
    if not text.startswith(("+++\n", "+++ toml\n")):
        raise ValueError("file does not start with +++ frontmatter")
    start = text.find("\n") + 1
    close = text.find("\n+++", start - 1)
    if close < 0:
        raise ValueError("frontmatter has no closing +++")
    return text[start:close]


def header_tokens(path: Path) -> list[str] | None:
    """The file's reject-oracle tokens from its `diagnostics` header key.

    `None` when the header carries no key (not a reject oracle). Entries
    normalize the sidecar shapes (`error[CODE:issue]`, `error: CODE.issue`) to
    the canonical `CODE:issue`, the same comparison the sidecar checker made:
    each token must appear in the checker output, and the canonical form is a
    substring of the checker's rendered `error[CODE:issue]` line.
    """
    text = path.read_text(encoding="utf-8")
    table = tomllib.loads(frontmatter(text))
    return diagnostics_from_header(table)


def faber_binary(value: str | None) -> Path | str:
    if value:
        return value
    env = os.environ.get("FABER_BIN")
    if env:
        return env
    debug = ROOT / "target" / "debug" / "faber-bare"
    if debug.is_file():
        return debug
    installed = shutil.which("faber")
    if installed:
        return installed
    raise ValueError("Faber checker not found; set FABER_BIN or pass --faber")


def display(path: Path) -> str:
    try:
        return path.relative_to(ROOT / "corpus").as_posix()
    except ValueError:
        try:
            return path.relative_to(ROOT).as_posix()
        except ValueError:
            return str(path)


def run_one(
    path: Path,
    *,
    binary: Path | str,
    grammar_ids: set[str],
    audit,
    flat_to_legacy: dict[str, str],
) -> str | None | bool:
    relative = display(path)
    try:
        tokens = header_tokens(path)
    except (ValueError, tomllib.TOMLDecodeError) as err:
        return f"{relative}: {err}"
    if tokens is None:
        return False  # not a reject oracle: no `diagnostics` header key

    issues = audit.audit_file(path, grammar_ids=grammar_ids, require_grammar=True)
    actionable = [issue for issue in issues if issue.code != "missing-recommended-keys"]
    if actionable:
        return "; ".join(f"{issue.code}: {issue.detail}" for issue in actionable)

    result = subprocess.run(
        [str(binary), "check", str(path)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    if result.returncode == 0:
        return f"{relative}: checker unexpectedly accepted reject fixture"
    missing = [
        token
        for token in tokens
        if not output_contains_token(output, token, flat_to_legacy)
    ]
    if missing:
        return f"{relative}: missing diagnostic token(s): {', '.join(missing)}"
    print(f"  ok {relative} ({', '.join(tokens)})")
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="reject .fab file or corpus directory")
    parser.add_argument("--faber", help="Faber checker binary (default: FABER_BIN or target/debug/faber-bare)")
    parser.add_argument("--grammar-spine", type=Path, default=DEFAULT_SPINE)
    args = parser.parse_args(argv)

    try:
        audit = load_audit_module()
        grammar_ids = audit.load_grammar_spine(args.grammar_spine)
        binary = faber_binary(args.faber)
        files = collect_files(args.paths)
    except (OSError, ValueError) as err:
        print(f"grammar reject harness: {err}", file=sys.stderr)
        return 2

    flat_to_legacy = load_flat_to_legacy()
    failures: list[str] = []
    oracles = 0
    skipped = 0
    print(f"=== grammar reject harness ({len(files)} file(s)) ===")
    for path in files:
        try:
            failure = run_one(
                path,
                binary=binary,
                grammar_ids=grammar_ids,
                audit=audit,
                flat_to_legacy=flat_to_legacy,
            )
        except (OSError, ValueError) as err:
            failure = f"{path}: {err}"
        if failure is False:
            skipped += 1  # no `diagnostics` header key: not a reject oracle
            continue
        oracles += 1
        if failure:
            failures.append(failure)
            print(f"  FAIL {failure}")

    if failures:
        print(f"summary: {len(failures)} reject fixture(s) failed")
        return 1
    if not oracles:
        print("grammar reject harness: no file carries a diagnostics header key", file=sys.stderr)
        return 2
    print(
        f"summary: {oracles} reject fixture(s) rejected with expected "
        f"diagnostics ({skipped} without a diagnostics key skipped)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
