#!/usr/bin/env python3
"""Focused fixture and live parity checks for the diagnostic identity audit."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("audit-diagnostic-identity.py")
SPEC = importlib.util.spec_from_file_location("diagnostic_identity_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)


def json_payload(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "actionable" in value and "findings" in value:
            return value
    raise AssertionError(f"no diagnostic audit JSON payload in {path}")


def normalized(payload: dict) -> tuple[int, tuple[tuple[object, ...], ...]]:
    findings = tuple(
        sorted(
            (
                row["path"],
                row["line"],
                row["code"],
                row["detail"],
            )
            for row in payload["findings"]
        )
    )
    return payload["actionable"], findings


def fixture() -> None:
    root = audit.ROOT
    production_path = root / "crates/example/src/production.rs"
    test_path = root / "crates/example/tests/example.rs"
    production = 'fn emit() { Diagnostic::error("invalid input"); }\n'
    test = 'fn check() { assert!(diag.message.contains("invalid")); }\n'
    original_compact = audit.compact
    with (
        mock.patch.object(audit, "compact", wraps=original_compact) as compact,
        mock.patch.object(audit, "audit_production_file", wraps=audit.audit_production_file) as prod_audit,
        mock.patch.object(audit, "audit_test_file", wraps=audit.audit_test_file) as test_audit,
    ):
        audit.audit_rust_file(production_path, production)
        audit.audit_rust_file(test_path, test)
        full_source_calls = [call.args[0] for call in compact.call_args_list]
        assert full_source_calls.count(production) == 0
        assert full_source_calls.count(test) == 1
        assert prod_audit.call_args.args == (production_path, production)
        assert test_audit.call_args.args[:2] == (test_path, test)

    assert audit.contains_diagnostic_code_token('assert!(rendered.contains("E0820"));')
    assert audit.contains_diagnostic_code_token('assert!(rendered.contains("W0010"));')
    assert audit.contains_diagnostic_code_token('assert!(rendered.contains("I0001"));')
    assert audit.contains_diagnostic_code_token('assert!(rendered.contains("SEM010"));')
    assert not audit.contains_diagnostic_code_token('assert!(rendered.contains("ITEM0001"));')
    assert audit.has_with_code('Diagnostic::from_id(DiagnosticId::TypeMismatch, "m")')
    assert audit.has_with_code('Diagnostic::error("m").with_id(DiagnosticId::TypeMismatch)')

    # Exercise the public strict/non-strict exit contract against one finite
    # production finding, without scanning the live tree.
    source = 'fn emit() { Diagnostic::error("invalid input"); }\n'
    with tempfile.TemporaryDirectory(prefix="diagnostic-identity-fixture-") as temp:
        strict_path = Path(temp) / "strict.rs"
        strict_path.write_text(source, encoding="utf-8")
        with mock.patch.object(audit, "iter_rust_files", return_value=[strict_path]):
            with mock.patch.object(sys, "argv", [str(SCRIPT), "--strict"]):
                assert audit.main() == 1
            with mock.patch.object(sys, "argv", [str(SCRIPT)]):
                assert audit.main() == 0
    print("fixture: production source not compacted; test source compacted; strict exit preserved")


def compare_live(baseline: Path) -> None:
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="diagnostic-identity-live-") as temp:
        current = Path(temp) / "current.json"
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--json"],
            check=False,
            stdout=current.open("w", encoding="utf-8"),
            stderr=subprocess.PIPE,
            text=True,
            timeout=45,
        )
        if result.returncode != 0:
            raise AssertionError(f"live audit exited {result.returncode}: {result.stderr}")
        before = normalized(json_payload(baseline))
        after = normalized(json_payload(current))
        assert before == after, f"normalized live findings changed: before={before[0]}, after={after[0]}"
        print(f"live parity: actionable={after[0]}, normalized findings unchanged")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true", help="run the finite behavior fixture")
    parser.add_argument("--compare-live", type=Path, help="compare normalized findings to a prior --json receipt")
    args = parser.parse_args()
    if not args.fixture and args.compare_live is None:
        parser.error("select --fixture and/or --compare-live")
    if args.fixture:
        fixture()
    if args.compare_live is not None:
        compare_live(args.compare_live)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
