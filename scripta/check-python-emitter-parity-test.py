#!/usr/bin/env python3
"""Exercise the parity gate against isolated manifests, without plugins."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent / 'check-python-emitter-parity'
HEADER = '''[plugins]
faber = "emitters/python/target/faber-emit-python"
rust = "emitters-rs/python/target/release/faber-emit-python"
[inputs]
'''


class ParityGateTest(unittest.TestCase):
    def run_gate(self, row, header=HEADER):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'case.fab').write_text('')
            manifest = root / 'manifest.toml'
            manifest.write_text(header + row + '\n')
            return subprocess.run([sys.executable, str(SCRIPT), str(manifest), '--root', str(root)],
                                  capture_output=True, text=True)

    def test_gap_free_and_unrecorded(self):
        result = self.run_gate('"case.fab" = ["unrecorded", "ok"]')
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_gate('"case.fab" = ["refuse", "refuse"]')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_gaps_in_both_directions_and_each_verb(self):
        for verb in ('emit', 'build', 'build-files'):
            for faber, rust in (('ok', 'refuse'), ('refuse', 'ok')):
                with self.subTest(verb=verb, faber=faber):
                    values = ', '.join(f'"{v}" = "{faber if v == verb else "unrecorded"}"' for v in ('emit', 'build', 'build-files'))
                    result = self.run_gate(f'"case.fab" = [{{{values}}}, "{rust}"]')
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(verb, result.stderr)

    def test_stale_path(self):
        self.assertNotEqual(self.run_gate('"missing.fab" = ["ok", "ok"]').returncode, 0)

    def test_name_only_header(self):
        header = HEADER.replace('emitters/python/target/faber-emit-python', 'faber-emit-python')
        self.assertNotEqual(self.run_gate('"case.fab" = ["ok", "ok"]', header).returncode, 0)

    def test_invalid_outcomes(self):
        self.assertNotEqual(self.run_gate('"case.fab" = ["typo", "ok"]').returncode, 0)
        self.assertNotEqual(self.run_gate('"case.fab" = [{emit = "ok"}, "ok"]').returncode, 0)


if __name__ == '__main__':
    unittest.main()
