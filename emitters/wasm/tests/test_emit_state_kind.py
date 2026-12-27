"""Source guard for the wasm emitter's d64 value type mapping."""

import pathlib
import re
import unittest


class EmitStateKindTest(unittest.TestCase):
    def test_d64_is_an_i32_without_changing_handle_classification(self):
        source = (pathlib.Path(__file__).resolve().parent.parent / "src" / "emit_state.fab").read_text(encoding="utf-8")
        def body(name):
            match = re.search(rf"fn {name}\(string k\) → (?:signed|bool) \{{(.*?)\n\}}", source, re.DOTALL)
            self.assertIsNotNone(match, name)
            return match.group(1)

        self.assertRegex(body("host_kind_code"), r'k ≡ "d64"[^\n]*\{\s*return 3')
        self.assertRegex(body("wty_for_kind"), r'if k ≡ "d64" or is_i32_handle_kind\(k\) then return binary\.VAL_I32')
        self.assertNotIn('"d64"', body("is_i32_handle_kind"))


if __name__ == "__main__":
    unittest.main()
