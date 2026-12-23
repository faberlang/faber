#!/usr/bin/env python3
"""Fixture test for scripta/check-fault-registry.py (run under python3 -I).

Builds a registry fixture and a fault-union fixture in a temp dir, runs the
gate as an isolated subprocess (`python3 -I`) with --registry/--faults, and
asserts exit status plus the offending code or variant token. Assertions
never depend on message wording beyond that token. The last case runs the
gate on the real tree and requires exit 0.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-fault-registry.py"


def run_gate(registry: Path | None = None, faults: list[Path] | None = None,
             packs: list[Path] | None = None):
    argv = [sys.executable, "-I", str(GATE)]
    if registry is not None:
        argv += ["--registry", str(registry)]
    for path in faults or []:
        argv += ["--faults", str(path)]
    for path in packs or []:
        argv += ["--pack", str(path)]
    return subprocess.run(argv, capture_output=True, text=True, check=False)


def registry_text(entries, retired=()) -> str:
    rows = "".join(
        f'    FaultCode {{ code: "{code}", family: "{family}", '
        f'variant: "{variant}" }},\n'
        for code, family, variant in entries
    )
    retired_rows = "".join(f'"{code}", ' for code in retired)
    return (
        "pub const FAULT_CODES: &[FaultCode] = &[\n"
        f"{rows}"
        "];\n\n"
        "pub const RETIRED_CODES: &[&str] = &["
        f"{retired_rows}"
        "];\n"
    )


def fault_text(family, variants) -> str:
    rows = "".join(
        f"    {name}" + (" { string path }" if payload else "") + ",\n"
        for name, payload in variants
    )
    return f"union {family} {{\n{rows}}}\n"


class CheckFaultRegistry(unittest.TestCase):
    def fixture(self, registry: str, fab: str) -> tuple[Path, Path]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        registry_path = root / "fault_codes.rs"
        registry_path.write_text(registry, encoding="utf-8")
        fab_path = root / "fault.fab"
        fab_path.write_text(fab, encoding="utf-8")
        return registry_path, fab_path

    def test_clean_fixture_passes(self):
        registry, fab = self.fixture(
            registry_text(
                [
                    ("ERR001", "IoFault", "NotFound"),
                    ("ERR002", "IoFault", "Closed"),
                ]
            ),
            fault_text("IoFault", [("NotFound", True), ("Closed", False)]),
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_clean_fixture_passes(self):
        registry, fab = self.fixture(
            registry_text(
                [
                    ("ERR001", "IoFault", "NotFound"),
                    ("ERR002", "IoFault", "Closed"),
                ]
            ),
            fault_text("IoFault", [("NotFound", True), ("Closed", False)]),
        )
        packs = []
        for locale in range(8):
            path = registry.parent / f"pack-{locale}.toml"
            path.write_text('[diagnostics.ERR001]\nmessage = "missing"\n\n'
                            '[diagnostics.ERR002]\nmessage = "closed"\n', encoding="utf-8")
            packs.append(path)
        result = run_gate(registry, [fab], packs)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_empty_diagnostic_shard_passes(self):
        registry, fab = self.fixture(
            registry_text([("ERR001", "IoFault", "NotFound")]),
            fault_text("IoFault", [("NotFound", True)]),
        )
        pack_dir = registry.parent / "xx"
        (pack_dir / "diagnostics").mkdir(parents=True)
        pack_path = pack_dir / "pack.toml"
        pack_path.write_text(
            '[diagnostics.ERR001]\nmessage = "missing"\n', encoding="utf-8"
        )
        # An empty/comments-only shard merges with no rows (as in Rust).
        (pack_dir / "diagnostics" / "empty.toml").write_text(
            "# no rows yet\n", encoding="utf-8"
        )
        result = run_gate(registry, [fab], [pack_path])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_locale_row_fails(self):
        registry, fab = self.fixture(
            registry_text([("ERR001", "IoFault", "NotFound")]),
            fault_text("IoFault", [("NotFound", True)]),
        )
        packs = []
        for locale in range(8):
            path = registry.parent / f"pack-{locale}.toml"
            path.write_text("" if locale == 3 else
                            '[diagnostics.ERR001]\nmessage = "missing"\n', encoding="utf-8")
            packs.append(path)
        result = run_gate(registry, [fab], packs)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("ERR001", result.stdout)

    def test_canonical_multiline_payload_variants_pass(self):
        registry, fab = self.fixture(
            registry_text(
                [
                    ("ERR001", "IoFault", "NotFound"),
                    ("ERR002", "IoFault", "Permission"),
                    ("ERR003", "IoFault", "Closed"),
                ]
            ),
            """union IoFault {
    NotFound {
        string path
    },
    Permission {
        string path
    },
    Closed
}
""",
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_registry_entry_fails(self):
        registry, fab = self.fixture(
            registry_text([("ERR001", "IoFault", "NotFound")]),
            fault_text("IoFault", [("NotFound", True), ("Permission", True)]),
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Permission", result.stdout)

    def test_undeclared_registry_entry_fails(self):
        registry, fab = self.fixture(
            registry_text(
                [
                    ("ERR001", "IoFault", "NotFound"),
                    ("ERR002", "IoFault", "Ghost"),
                ]
            ),
            fault_text("IoFault", [("NotFound", True)]),
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Ghost", result.stdout)

    def test_duplicate_code_fails(self):
        registry, fab = self.fixture(
            registry_text(
                [
                    ("ERR001", "IoFault", "NotFound"),
                    ("ERR001", "IoFault", "Permission"),
                ]
            ),
            fault_text("IoFault", [("NotFound", True), ("Permission", True)]),
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("ERR001", result.stdout)

    def test_duplicate_entry_fails(self):
        registry, fab = self.fixture(
            registry_text(
                [
                    ("ERR001", "IoFault", "NotFound"),
                    ("ERR002", "IoFault", "NotFound"),
                ]
            ),
            fault_text("IoFault", [("NotFound", True)]),
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("NotFound", result.stdout)

    def test_malformed_code_fails(self):
        registry, fab = self.fixture(
            registry_text([("ERR12", "IoFault", "NotFound")]),
            fault_text("IoFault", [("NotFound", True)]),
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("ERR12", result.stdout)

    def test_retired_code_in_table_fails(self):
        registry, fab = self.fixture(
            registry_text([("ERR001", "IoFault", "NotFound")], retired=["ERR001"]),
            fault_text("IoFault", [("NotFound", True)]),
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("ERR001", result.stdout)

    def test_numbering_gap_fails(self):
        registry, fab = self.fixture(
            registry_text(
                [
                    ("ERR001", "IoFault", "NotFound"),
                    ("ERR003", "IoFault", "Permission"),
                ]
            ),
            fault_text("IoFault", [("NotFound", True), ("Permission", True)]),
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("ERR002", result.stdout)

    def test_retired_code_fills_gap_passes(self):
        registry, fab = self.fixture(
            registry_text(
                [
                    ("ERR001", "IoFault", "NotFound"),
                    ("ERR003", "IoFault", "Permission"),
                ],
                retired=["ERR002"],
            ),
            fault_text("IoFault", [("NotFound", True), ("Permission", True)]),
        )
        result = run_gate(registry, [fab])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_multiple_fault_files_pass(self):
        registry_text_value = registry_text(
            [
                ("ERR001", "IoFault", "NotFound"),
                ("ERR002", "NetFault", "Refused"),
            ]
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        registry = root / "fault_codes.rs"
        registry.write_text(registry_text_value, encoding="utf-8")
        io_fab = root / "fault.fab"
        io_fab.write_text(
            fault_text("IoFault", [("NotFound", True)]), encoding="utf-8"
        )
        net_fab = root / "net_fault.fab"
        net_fab.write_text(
            fault_text("NetFault", [("Refused", False)]), encoding="utf-8"
        )
        result = run_gate(registry, [io_fab, net_fab])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_real_tree_passes(self):
        # The gate runs with the same fault files as the stage-1 gate
        # (scripta/check-static-gates): Norma's I/O faults and the built-in
        # families of runtime/faults.fab.
        root = GATE.parent.parent
        result = run_gate(
            faults=[root / "native/norma/src/fault.fab", root / "runtime/faults.fab"]
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
