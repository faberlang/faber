#!/usr/bin/env python3
"""Fixture tests for scripta/check-diagnostic-registry.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("check-diagnostic-registry.py")


def make_registry(
    entries: list[str],
    retired: list[str] | None = None,
    deprecation_specs: list[str] | None = None,
) -> str:
    retired_block = ", ".join(f'"{c}"' for c in (retired or []))
    rows = "\n".join(f"    {row}," for row in entries)
    specs_block = ""
    if deprecation_specs is not None:
        inner = "\n".join(f"    {spec}," for spec in deprecation_specs)
        specs_block = f"\npub const DEPRECATION_SPECS: &[DeprecationSpec] = &[\n{inner}\n];\n"
    return f"""
macro_rules! define_diagnostic_registry {{
    ($(($variant:ident, $code:literal, $severity:ident),)*) => {{}};
}}

pub const RETIRED_DIAGNOSTIC_CODES: &[&str] = &[{retired_block}];
{specs_block}
define_diagnostic_registry! {{
{rows}
}}
""".lstrip()


def run_gate(
    registry_text: str,
    baseline_text: str | None = None,
    create_legacy_bridge: bool = False,
    edition_text: str | None = None,
    locale_packs: dict[str, str] | None = None,
    fault_codes_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        reg = tmp / "registry.rs"
        reg.write_text(registry_text, encoding="utf-8")
        cmd = [sys.executable, str(SCRIPT), "--registry", str(reg)]
        if edition_text is not None:
            ed = tmp / "edition.rs"
            ed.write_text(edition_text, encoding="utf-8")
            cmd.extend(["--edition-rs", str(ed)])
        if baseline_text is not None:
            base = tmp / "baseline.tsv"
            base.write_text(baseline_text, encoding="utf-8")
            cmd.extend(["--baseline", str(base)])
        else:
            cmd.append("--no-baseline")
        if create_legacy_bridge:
            (tmp / "legacy_bridge.rs").write_text("// retired\n", encoding="utf-8")
        if locale_packs is not None:
            locale_dir = tmp / "locale"
            for locale_id, pack_text in locale_packs.items():
                pack_path = locale_dir / locale_id / "pack.toml"
                pack_path.parent.mkdir(parents=True, exist_ok=True)
                pack_path.write_text(pack_text, encoding="utf-8")
            cmd.extend(["--locale-dir", str(locale_dir)])
        if fault_codes_text is not None:
            fault_rs = tmp / "fault_codes.rs"
            fault_rs.write_text(fault_codes_text, encoding="utf-8")
            cmd.extend(["--fault-codes-rs", str(fault_rs)])
        return subprocess.run(cmd, capture_output=True, text=True, check=False)


class CheckDiagnosticRegistryTests(unittest.TestCase):
    def test_valid_registry_with_retired_gap_passes(self) -> None:
        reg = make_registry(
            [
                '(FirstError, "E0001", Error)',
                '(ThirdError, "E0003", Error)',
                '(FirstInfo, "I0001", Info)',
                '(FirstWarn, "W0001", Warning)',
            ],
            retired=["E0002"],
        )
        proc = run_gate(reg)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("4 active, 1 retired", proc.stdout)

    def test_rejects_invalid_code_format_and_zero_code(self) -> None:
        reg = make_registry(
            [
                '(ZeroCode, "E0000", Error)',
                '(LegacyCode, "SEM010", Error)',
                '(FiveDigit, "E00001", Error)',
            ]
        )
        proc = run_gate(reg)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("E0000", proc.stderr)
        self.assertIn("SEM010", proc.stderr)
        self.assertIn("E00001", proc.stderr)

    def test_rejects_prefix_severity_mismatch(self) -> None:
        reg = make_registry(
            [
                '(WrongSev, "E0001", Warning)',
                '(WrongWarn, "W0001", Info)',
            ]
        )
        proc = run_gate(reg)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("prefix/severity mismatch", proc.stderr)

    def test_rejects_duplicate_code_and_duplicate_id(self) -> None:
        reg = make_registry(
            [
                '(Alpha, "E0001", Error)',
                '(Alpha, "E0001", Error)',
            ]
        )
        proc = run_gate(reg)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("duplicate active diagnostic code: E0001", proc.stderr)
        self.assertIn("duplicate DiagnosticId variant: Alpha", proc.stderr)

    def test_rejects_retired_code_reuse(self) -> None:
        reg = make_registry(
            [
                '(Reused, "E0001", Error)',
            ],
            retired=["E0001"],
        )
        proc = run_gate(reg)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("retired diagnostic code reused", proc.stderr)

    def test_rejects_empty_active_and_retired_code_literals(self) -> None:
        reg_empty_retired = make_registry(
            [
                '(FirstError, "E0001", Error)',
            ],
            retired=[""],
        )
        proc = run_gate(reg_empty_retired)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("invalid retired diagnostic code format: ''", proc.stderr)

        matching_tsv = (
            "code\tdiagnostic_id\tseverity\told_code\told_issue\tstatus\n"
            "E0001\tFirstError\tError\tSEM001\t\tactive\n"
        )
        proc_with_base = run_gate(reg_empty_retired, baseline_text=matching_tsv)
        self.assertEqual(proc_with_base.returncode, 1)
        self.assertIn("invalid retired diagnostic code format: ''", proc_with_base.stderr)

        reg_empty_active = make_registry(
            [
                '(EmptyCode, "", Error)',
            ]
        )
        proc_active = run_gate(reg_empty_active)
        self.assertEqual(proc_active.returncode, 1)
        self.assertIn("invalid active diagnostic code format: ''", proc_active.stderr)

    def test_rejects_unretired_numbering_gap(self) -> None:
        reg = make_registry(
            [
                '(First, "E0001", Error)',
                '(Third, "E0003", Error)',
            ]
        )
        proc = run_gate(reg)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("unretired numbering gap", proc.stderr)
        self.assertIn("E0002", proc.stderr)

    def test_rejects_unsorted_active_codes(self) -> None:
        reg = make_registry(
            [
                '(Second, "E0002", Error)',
                '(First, "E0001", Error)',
            ]
        )
        proc = run_gate(reg)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("not strictly sorted", proc.stderr)

    def test_baseline_parity_pass_and_drift_detection(self) -> None:
        reg = make_registry(
            [
                '(FirstError, "E0001", Error)',
                '(FirstWarn, "W0001", Warning)',
            ]
        )
        matching_tsv = (
            "code\tdiagnostic_id\tseverity\told_code\told_issue\tstatus\n"
            "E0001\tFirstError\tError\tSEM001\t\tactive\n"
            "W0001\tFirstWarn\tWarning\tWARN001\t\tactive\n"
        )
        ok_proc = run_gate(reg, baseline_text=matching_tsv)
        self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
        self.assertIn("baseline parity verified", ok_proc.stdout)

        drifted_tsv = (
            "code\tdiagnostic_id\tseverity\told_code\told_issue\tstatus\n"
            "E0001\tRenamedError\tError\tSEM001\t\tactive\n"
            "W0001\tFirstWarn\tWarning\tWARN001\t\tactive\n"
        )
        bad_proc = run_gate(reg, baseline_text=drifted_tsv)
        self.assertEqual(bad_proc.returncode, 1)
        self.assertIn("baseline active entry missing or altered", bad_proc.stderr)

    def test_rejects_reintroduced_legacy_bridge_file(self) -> None:
        reg = make_registry(
            [
                '(FirstError, "E0001", Error)',
                '(FirstWarn, "W0001", Warning)',
            ]
        )
        bad_proc = run_gate(reg, create_legacy_bridge=True)
        self.assertEqual(bad_proc.returncode, 1)
        self.assertIn("retired legacy_bridge.rs must not be reintroduced", bad_proc.stderr)

    def test_locale_pack_validation_accepts_flat_and_fault_codes_and_rejects_legacy_or_nested(
        self,
    ) -> None:
        reg = make_registry(
            [
                '(FirstError, "E0001", Error)',
                '(ThirdError, "E0003", Error)',
                '(FirstWarn, "W0001", Warning)',
            ],
            retired=["E0002"],
        )
        faults = 'pub const FAULT_CODES: &[FaultCode] = &[FaultCode { code: "ERR001" }];\n'

        ok_proc = run_gate(
            reg,
            locale_packs={
                "en": (
                    '[diagnostics.E0001]\nmessage = "ok"\n'
                    '[diagnostics.E0003]\nmessage = "ok"\n'
                    '[diagnostics.W0001]\nmessage = "warn"\n'
                    '[diagnostics.ERR001]\nmessage = "fault"\n'
                ),
                "la": (
                    '[diagnostics.E0001]\nmessage = "ok"\n'
                    '[diagnostics.E0003]\nmessage = "ok"\n'
                    '[diagnostics.W0001]\nmessage = "warn"\n'
                ),
            },
            fault_codes_text=faults,
        )
        self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
        self.assertIn("2 locale packs verified", ok_proc.stdout)

        bad_proc = run_gate(
            reg,
            locale_packs={
                "en": (
                    '[diagnostics.E0001]\nmessage = "ok"\n'
                    '[diagnostics.E0001.issues.legacy_slug]\nmessage = "bad"\n'
                    '[diagnostics.SEM010]\nmessage = "legacy"\n'
                    '[diagnostics.E0002]\nmessage = "retired"\n'
                    '[diagnostics.E9999]\nmessage = "unknown"\n'
                ),
                "la": (
                    '[diagnostics.E0001]\nmessage = "ok"\n'
                    '[diagnostics.E0003]\nmessage = "ok"\n'
                    '[diagnostics.W0001]\nmessage = "warn"\n'
                ),
            },
            fault_codes_text=faults,
        )
        self.assertEqual(bad_proc.returncode, 1)
        self.assertIn("retired nested [diagnostics.E0001.issues.*]", bad_proc.stderr)
        self.assertIn("diagnostic code 'SEM010'", bad_proc.stderr)
        self.assertIn("retired diagnostic code present in pack: E0002", bad_proc.stderr)
        self.assertIn("diagnostic code 'E9999'", bad_proc.stderr)
        self.assertIn("missing active DIAGNOSTIC_CODES entries: E0003, W0001", bad_proc.stderr)

    def test_locale_pack_validation_requires_canonical_packs_and_rejects_empty_table(
        self,
    ) -> None:
        reg = make_registry(
            [
                '(FirstError, "E0001", Error)',
                '(FirstWarn, "W0001", Warning)',
            ]
        )
        missing_la = run_gate(
            reg,
            locale_packs={
                "en": (
                    '[diagnostics.E0001]\nmessage = "ok"\n'
                    '[diagnostics.W0001]\nmessage = "warn"\n'
                ),
            },
        )
        self.assertEqual(missing_la.returncode, 1)
        self.assertIn("missing required canonical locale pack `la/pack.toml`", missing_la.stderr)

        empty_diagnostics = run_gate(
            reg,
            locale_packs={
                "en": "[diagnostics]\n",
                "la": "[diagnostics]\n",
            },
        )
        self.assertEqual(empty_diagnostics.returncode, 1)
        self.assertIn("en/pack.toml: missing active DIAGNOSTIC_CODES entries: E0001, W0001", empty_diagnostics.stderr)
        self.assertIn("la/pack.toml: missing active DIAGNOSTIC_CODES entries: E0001, W0001", empty_diagnostics.stderr)

    def test_valid_deprecation_specs_pass(self) -> None:
        edition_rs = (
            "pub const ALL: &'static [Self] = &[Self::Balbus, Self::Hyginus, Self::Frontinus];\n"
            "pub const LATEST: Self = Self::Hyginus;\n"
        )
        reg = make_registry(
            [
                '(IoFormDeprecated, "I0001", Info)',
            ],
            deprecation_specs=[
                'DeprecationSpec { diagnostic: DiagnosticId::IoFormDeprecated, category: DeprecationCategory::Syntax, since: "1.28", retired: Some(Edition::Hyginus), purged: Some(Edition::Frontinus), migration: Some(MigrationId("io-console-form")) }'
            ],
        )
        proc = run_gate(reg, edition_text=edition_rs)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("1 deprecation spec(s)", proc.stdout)

    def test_rejects_unknown_and_duplicate_deprecation_spec_diagnostic(self) -> None:
        reg = make_registry(
            [
                '(IoFormDeprecated, "I0001", Info)',
            ],
            deprecation_specs=[
                'DeprecationSpec { diagnostic: DiagnosticId::IoFormDeprecated, category: DeprecationCategory::Syntax, since: "1.28", retired: None, purged: None, migration: None }',
                'DeprecationSpec { diagnostic: DiagnosticId::IoFormDeprecated, category: DeprecationCategory::Syntax, since: "1.28", retired: None, purged: None, migration: None }',
                'DeprecationSpec { diagnostic: DiagnosticId::MissingDiag, category: DeprecationCategory::Api, since: "2.0", retired: None, purged: None, migration: None }',
            ],
        )
        proc = run_gate(reg)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("duplicate DeprecationSpec for DiagnosticId: IoFormDeprecated", proc.stderr)
        self.assertIn("unknown or inactive DiagnosticId: MissingDiag", proc.stderr)

    def test_rejects_invalid_category_empty_since_and_bad_migration_id(self) -> None:
        reg = make_registry(
            [
                '(IoFormDeprecated, "I0001", Info)',
            ],
            deprecation_specs=[
                'DeprecationSpec { diagnostic: DiagnosticId::IoFormDeprecated, category: DeprecationCategory::Bogus, since: "", retired: None, purged: None, migration: Some(MigrationId("Bad_Id")) }'
            ],
        )
        proc = run_gate(reg)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("invalid category", proc.stderr)
        self.assertIn("empty `since` version", proc.stderr)
        self.assertIn("invalid migration id", proc.stderr)

    def test_rejects_retired_not_before_purged_and_enforces_sunset_ratchet(self) -> None:
        edition_rs = (
            "pub const ALL: &'static [Self] = &[Self::Balbus, Self::Hyginus];\n"
            "pub const LATEST: Self = Self::Hyginus;\n"
        )
        reg = make_registry(
            [
                '(BadOrder, "I0001", Info)',
                '(OverduePurge, "I0002", Info)',
            ],
            deprecation_specs=[
                'DeprecationSpec { diagnostic: DiagnosticId::BadOrder, category: DeprecationCategory::Syntax, since: "1.28", retired: Some(Edition::Hyginus), purged: Some(Edition::Balbus), migration: None }',
                'DeprecationSpec { diagnostic: DiagnosticId::OverduePurge, category: DeprecationCategory::Glyph, since: "1.20", retired: Some(Edition::Balbus), purged: Some(Edition::Hyginus), migration: None }',
            ],
        )
        proc = run_gate(reg, edition_text=edition_rs)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("must satisfy retired (Hyginus) < purged (Balbus)", proc.stderr)
        self.assertIn(
            "sunset ratchet: OverduePurge has purged = Some(Edition::Hyginus) <= Edition::LATEST (Hyginus)",
            proc.stderr,
        )


if __name__ == "__main__":
    unittest.main()
