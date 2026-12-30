"""Source guard for the wasm emitter's d64 value type mapping."""

import pathlib
import re
import unittest


class EmitStateKindTest(unittest.TestCase):
    def test_vector_matrix_handle_mappings(self):
        src = pathlib.Path(__file__).resolve().parent.parent / "src"
        types = (src / "emit_types.fab").read_text(encoding="utf-8")
        state = (src / "emit_state.fab").read_text(encoding="utf-8")

        def body(source, name):
            match = re.search(rf"fn {name}\(.*?\) → (?:string|signed|bool) \{{(.*?)\n\}}", source, re.DOTALL)
            self.assertIsNotNone(match, name)
            return match.group(1)

        compute = body(types, "compute_type_kind")
        ref = re.search(r'if head ≡ "ref" and kn ≽ 3 \{(.*?)\n    \}', compute, re.DOTALL)
        self.assertIsNotNone(ref)
        for kind in ("vector", "matrix"):
            with self.subTest(kind=kind):
                self.assertIn(f'if head ≡ "{kind}" then return "{kind}"', compute)
                self.assertRegex(ref.group(1), rf'ik ≡ "{kind}"[^\n]*\{{\s*return ik')
                self.assertIn(f'k ≡ "{kind}"', body(types, "is_handle_kind"))
                self.assertRegex(body(types, "wasm_val_type_of_kind"), rf'k ≡ "{kind}"[^\n]*then return binary\.VAL_I32')
                self.assertIn(f'k ≡ "{kind}"', body(state, "is_i32_handle_kind"))
                self.assertRegex(body(state, "host_kind_code"), rf'k ≡ "{kind}"[^\n]*\{{\s*return 3')

    def test_d64_is_an_i32_without_changing_handle_classification(self):
        source = (pathlib.Path(__file__).resolve().parent.parent / "src" / "emit_state.fab").read_text(encoding="utf-8")
        def body(name):
            match = re.search(rf"fn {name}\(string k\) → (?:signed|bool) \{{(.*?)\n\}}", source, re.DOTALL)
            self.assertIsNotNone(match, name)
            return match.group(1)

        self.assertRegex(body("host_kind_code"), r'k ≡ "d64"[^\n]*\{\s*return 3')
        self.assertRegex(body("wty_for_kind"), r'if k ≡ "d64" or is_i32_handle_kind\(k\) \{\s*return binary\.VAL_I32\s*\}')
        self.assertNotIn('"d64"', body("is_i32_handle_kind"))


if __name__ == "__main__":
    unittest.main()
