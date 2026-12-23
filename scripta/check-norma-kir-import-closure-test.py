#!/usr/bin/env python3
"""Regression tests for the KIR reader's transitive import guard."""
import importlib.machinery
import importlib.util
from pathlib import Path
import tempfile
import unittest

loader = importlib.machinery.SourceFileLoader(
    "kir_import_closure", str(Path(__file__).with_name("check-norma-kir-import-closure"))
)
spec = importlib.util.spec_from_loader(loader.name, loader)
closure = importlib.util.module_from_spec(spec)
loader.exec_module(closure)


class ClosureTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "native/norma/src"
        self.example = self.root / "native/norma/exempla/kir-reader/src/main.fab"
        self.write(self.example, 'import from "norma:kir" let kir')
        self.write(self.source / "kir.fab", 'import from "norma:json" let json')
        self.write(self.source / "json.fab", "# pure")

    def write(self, path, code):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("+++ toml\nlocale = \"en\"\n\n+++ faber\n" + code + "\n")

    def test_transitive_forbidden_and_native_imports(self):
        self.assertEqual(closure.check(self.root), 3)
        for bad in ('import from "norma:mir" let mir',
                    'import from "backend:metal" let metal',
                    'import from "norma:kir/../mir" let mir',
                    'import rust "unsafe" ffi',
                    'importa rust "unsafe" ffi',
                    "return call 'solum:lege' (x)",
                    'import from "../outside" let outside'):
            with self.subTest(bad=bad):
                self.write(self.source / "json.fab", bad)
                with self.assertRaises(ValueError):
                    closure.check(self.root)

    def test_missing_module_and_foreign_section(self):
        self.write(self.source / "json.fab", 'import from "norma:json/missing" let x')
        with self.assertRaisesRegex(ValueError, "missing module"):
            closure.check(self.root)
        self.write(self.source / "json.fab", "+++ rust\nfn bad() {}")
        with self.assertRaisesRegex(ValueError, "non-Faber section"):
            closure.check(self.root)

    def test_test_sections_are_not_runtime_imports(self):
        self.write(self.source / "json.fab", '+++ faber test\nimport from "norma:mir" let mir')
        self.assertEqual(closure.check(self.root), 3)


if __name__ == "__main__":
    unittest.main()
