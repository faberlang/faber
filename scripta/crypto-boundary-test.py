#!/usr/bin/env python3
"""Run the Ed25519 carry regression in the crypto module's own scope.

Inline Faber test sections cannot access private declarations. Assemble a
standalone program from the current module body so this regression exercises
those declarations without adding a public test-only API.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent

BOUNDARY_MAIN = """
main {
    let list<signed> a ← [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    let list<signed> b ← [65534, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535]
    let list<signed> result ← fe_sub(fe_mul(a, fe_one()), fe_mul(b, fe_one()))
    let list<signed> expected ← [65481, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 32767]
    let list<signed> canonical ← fe_canonical(result)
    for exclusive 16 let i {
        assert result[i] ≽ 0
        assert result[i] ≺ 65536
        assert canonical[i] ≡ expected[i]
    }
}
"""


class CryptoBoundaryTest(unittest.TestCase):
    def test_field_subtraction_carry_boundary(self):
        source = (ROOT / "native/norma/src/crypto.fab").read_text(encoding="utf-8")
        module, separator, _ = source.partition("+++ faber test")
        self.assertTrue(separator, "crypto's test-section boundary is missing")
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "main.fab"
            program.write_text(module + BOUNDARY_MAIN, encoding="utf-8")
            subprocess.run(
                ["faber", "run", "--no-package", "--library-home", str(ROOT / "native"), str(program)],
                cwd=ROOT,
                check=True,
            )


if __name__ == "__main__":
    unittest.main()
