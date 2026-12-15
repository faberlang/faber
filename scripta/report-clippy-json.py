#!/usr/bin/env python3
"""Render a complete clippy inventory from cargo --message-format=json.

Reads a JSONL cargo stream and prints every compiler error once, grouped by
package. Cargo human output is truncated by terminals and agents; this file
is the durable record. Exits 1 when any error is present, 0 when the stream
contains no compiler errors, 2 when the log is missing or unreadable.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def crate_name(package_id: str) -> str:
    if not package_id:
        return "<unknown>"
    name = package_id.split(" ", 1)[0]
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    for sep in ("@", "#"):
        if sep in name:
            name = name.split(sep, 1)[0]
    if name.startswith("path+"):
        name = name[len("path+") :]
    return name or "<unknown>"


def primary_span(message: dict) -> dict | None:
    for span in message.get("spans") or []:
        if span.get("is_primary"):
            return span
    spans = message.get("spans") or []
    return spans[0] if spans else None


def lint_code(message: dict) -> str:
    code = message.get("code") or {}
    return code.get("code") or ""


def is_inventory_error(record: dict) -> bool:
    if record.get("reason") != "compiler-message":
        return False
    message = record.get("message") or {}
    level = message.get("level")
    if level == "warning":
        return lint_code(message).startswith("clippy::")
    if level != "error":
        return False
    # Cargo's "could not compile `foo`" note has no lint code and no span.
    if not lint_code(message) and not (message.get("spans") or []):
        return False
    return True


def load_diagnostics(path: Path) -> tuple[list[dict], list[dict]]:
    errors: list[dict] = []
    warnings: list[dict] = []
    seen: set[tuple[str, str, int, str, str, str]] = set()
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not is_inventory_error(record):
                continue
            message = record["message"]
            span = primary_span(message) or {}
            file_name = span.get("file_name") or ""
            line = int(span.get("line_start") or 0)
            code = lint_code(message)
            text = (message.get("message") or "").strip()
            crate = crate_name(record.get("package_id") or "")
            level = message.get("level")
            key = (level, crate, file_name, line, code, text)
            if key in seen:
                continue
            seen.add(key)
            item = {
                "crate": crate,
                "file": file_name,
                "line": line,
                "code": code,
                "message": text,
            }
            (warnings if level == "warning" else errors).append(item)
    return errors, warnings


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: report-clippy-json.py <cargo-jsonl>", file=sys.stderr)
        return 2
    path = Path(argv[1])
    if not path.is_file():
        print(f"error: clippy log missing: {path}", file=sys.stderr)
        return 2
    try:
        errors, warnings = load_diagnostics(path)
    except OSError as exc:
        print(f"error: cannot read {path}: {exc}", file=sys.stderr)
        return 2

    print(f"=== stage 2 · clippy inventory ({path}) ===")
    if not errors:
        print("0 errors")
    else:
        by_crate: dict[str, list[dict]] = defaultdict(list)
        for item in errors:
            by_crate[item["crate"]].append(item)

        crate_names = sorted(by_crate)
        print(f"{len(errors)} errors in {len(crate_names)} packages")
        print()
        for crate in crate_names:
            items = by_crate[crate]
            print(f"{crate}  ({len(items)})")
            for item in items:
                where = item["file"]
                if item["line"]:
                    where = f"{where}:{item['line']}"
                code = item["code"] or "error"
                print(f"  {where}  {code}  {item['message']}")
            print()

    if warnings:
        warnings_by_crate: dict[str, list[dict]] = defaultdict(list)
        for item in warnings:
            warnings_by_crate[item["crate"]].append(item)

        warning_crate_names = sorted(warnings_by_crate)
        print(f"warnings in {len(warning_crate_names)} packages")
        print()
        for crate in warning_crate_names:
            items = warnings_by_crate[crate]
            print(f"{crate}  ({len(items)})")
            for item in items:
                where = item["file"]
                if item["line"]:
                    where = f"{where}:{item['line']}"
                print(f"  {where}  {item['code']}  {item['message']}")
            print()
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
