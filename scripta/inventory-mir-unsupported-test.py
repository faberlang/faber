#!/usr/bin/env python3
"""Fixture tests for the MIR unsupported-site inventory."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = "inventory-mir-unsupported.py"
TSV = "inventory-mir-unsupported.classifications.tsv"
MD = "mir-unsupported-inventory.md"


class InventoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "scripta").mkdir()
        for name in (SCRIPT, TSV, MD):
            shutil.copy2(ROOT / "scripta" / name, self.root / "scripta" / name)
        for crate in ("radix-mir-fragment", "radix-mir-lower", "radix-mir-monomorphize"):
            shutil.copytree(ROOT / "crates" / crate / "src", self.root / "crates" / crate / "src")
        spec = importlib.util.spec_from_file_location("inventory_fixture", self.root / "scripta" / SCRIPT)
        self.inventory = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.inventory)

    def run_inventory(self, *args):
        return subprocess.run([sys.executable, str(self.root / "scripta" / SCRIPT), *args],
                              capture_output=True, text=True)

    def test_gate_wiring(self):
        gates = (ROOT / "scripta/check-static-gates").read_text().splitlines()
        self.assertIn("gate python3 scripta/inventory-mir-unsupported-test.py", gates)
        self.assertIn("gate python3 scripta/inventory-mir-unsupported.py --check", gates)

    def test_render_and_check(self):
        result = self.run_inventory()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_inventory("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("inventory is current", result.stdout)

    def test_keys_survive_line_drift(self):
        inv = self.inventory
        crate = "radix-mir-lower"
        before = list(inv.sites(crate))
        path = self.root / "crates" / crate / "src/lower.rs"
        path.write_text("// inserted line\n" + path.read_text())
        after = list(inv.sites(crate))
        self.assertEqual({inv.key(row) for row in before}, {inv.key(row) for row in after})
        old = [row for row in before if row[0].endswith("/src/lower.rs")]
        new = [row for row in after if row[0].endswith("/src/lower.rs")]
        self.assertTrue(old)
        self.assertEqual([(inv.key(row), row[1] + 1) for row in old],
                         [(inv.key(row), row[1]) for row in new])
        result = self.run_inventory()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stale_classification_rejected(self):
        with (self.root / "scripta" / TSV).open("a") as stream:
            stream.write("missing.rs\tmissing_function\tMirError::unsupported\tmissing message\tunknown\tfixture\n")
        result = self.run_inventory()
        self.assertEqual(result.returncode, 1)
        self.assertIn("stale classification key(s)", result.stderr)
        self.assertIn("missing_function", result.stderr)

    def test_deterministic_render(self):
        result = self.run_inventory()
        self.assertEqual(result.returncode, 0, result.stderr)
        first = (self.root / "scripta" / MD).read_bytes()
        result = self.run_inventory()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(first, (self.root / "scripta" / MD).read_bytes())


if __name__ == "__main__":
    unittest.main()
