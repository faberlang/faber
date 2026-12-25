"""Regression cases for public Faber package isolation."""
from pathlib import Path
import os
import runpy
import tempfile
import unittest

members = runpy.run_path(str(Path(__file__).with_name("check-public-emitters")))["members"]


class PublicEmitterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.files = set()
        self.put("faber.toml", '[workspace]\nmembers=["demo"]')
        self.put("demo/faber.toml", '[package]\nname="faber-emit-demo"\n[paths]\nsource="src"\nentry="main.fab"\n[build]\nkind="bin"')
        self.put("demo/edge-probe.json", '{"source":"main { }"}')
        self.put("demo/src/main.fab", 'import from "norma:console"\nimport from "./lib"')
        self.put("demo/src/lib.fab", "main { }")

    def put(self, rel, text):
        path = self.root / "emitters" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        self.files.add("emitters/" + rel)

    def test_public_package(self):
        self.assertEqual(members(self.root, self.files), ["demo"])

    def test_underscore_member_name_allowed(self):
        self.put("faber.toml", '[workspace]\nmembers=["demo", "x86_64"]')
        self.put("x86_64/faber.toml", '[package]\nname="faber-emit-x86_64"\n[paths]\nsource="src"\nentry="main.fab"\n[build]\nkind="bin"')
        self.put("x86_64/edge-probe.json", '{"source":"main { }"}')
        self.put("x86_64/src/main.fab", 'import from "norma:console"\nmain { }')
        self.assertEqual(members(self.root, self.files), ["demo", "x86_64"])

    def test_faber_stdlib_imports_allowed(self):
        self.put("demo/src/main.fab", 'import from "faber:emitter/protocol"\nimport from "faber:emitter/cli"\nimport from "faber:emitter/writer"\nimport from "norma:console"')
        self.assertEqual(members(self.root, self.files), ["demo"])

    def test_undeclared_or_cargo_source(self):
        for path in ("private/faber.toml", "demo/Cargo.toml", "demo/src/old.rs"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.put(path, "")
                members(self.root, self.files)
            self.files.remove("emitters/" + path)

    def test_escaping_imports(self):
        src = self.root / "emitters/demo/src"
        sibling = self.root / "emitters/sibling/src/lib"
        outside = self.root / "other"
        for module in (os.path.relpath(sibling, src), os.path.relpath(outside, src), "sibling:lib"):
            self.put("demo/src/main.fab", f'import from "{module}"')
            with self.subTest(module=module), self.assertRaises(ValueError):
                members(self.root, self.files)

    def test_latin_import_boundary(self):
        self.put("demo/src/main.fab", 'importa ex "../helper"')
        with self.assertRaises(ValueError):
            members(self.root, self.files)

    def test_duplicate_members(self):
        self.put("faber.toml", '[workspace]\nmembers=["demo","demo"]')
        with self.assertRaises(ValueError):
            members(self.root, self.files)

    def test_symlink_and_external_probe(self):
        self.put("demo/edge-probe.json", '{"fixture":"../faber.toml"}')
        with self.assertRaises(ValueError):
            members(self.root, self.files)
        self.put("demo/edge-probe.json", '{"source":"main { }"}')
        (self.root / "emitters/demo/src/linked").symlink_to("main.fab")
        self.files.add("emitters/demo/src/linked")
        with self.assertRaises(ValueError):
            members(self.root, self.files)


if __name__ == "__main__":
    unittest.main()
