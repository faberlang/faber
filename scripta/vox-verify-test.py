#!/usr/bin/env python3
import hashlib
import json
import pathlib
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / 'scripta/vox-verify'
FIXTURE = ROOT / 'scripta/vox-fixtures/adapter.py'
INPUT = ROOT / 'scripta/vox-fixtures/input.txt'


def adapter(mode):
    return shlex.join([sys.executable, str(FIXTURE), mode])


def run(rust='ok', wasm='ok', ts='ok', extra=()):
    args = [sys.executable, str(VERIFY), '--corpus', str(INPUT), '--wasm', str(INPUT)]
    for leg, mode in [('rust', rust), ('wasm', wasm), ('ts', ts)]:
        if mode is not None:
            args += ['--' + leg + '-adapter', adapter(mode)]
    return subprocess.run(args + list(extra), capture_output=True, text=True)


class VerifyTest(unittest.TestCase):
    def test_success_and_worklet(self):
        result = run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('passed 2/2', result.stdout)
        self.assertIn('elapsed/audio 0.5', result.stdout)
        self.assertIn('worklet: not measured', result.stdout)
        self.assertEqual(run(extra=['--corpus', str(INPUT.parent)]).returncode, 0)
        result = run(extra=['--worklet-adapter', adapter('ok')])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('worklet vs rust: case count and checksum match', result.stdout)
        self.assertEqual(run(extra=['--worklet-adapter', adapter('null')]).returncode, 1)

    def test_failures(self):
        for mode in ('mismatch', 'partial', 'exit', 'missing', 'nonfinite', 'bool', 'null', 'stdout-bytes', 'stderr-bytes', 'badcount', 'badaudio', 'badelapsed', 'badjson', 'differentcount'):
            with self.subTest(mode=mode):
                result = run(ts=mode)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertNotIn('Traceback', result.stderr)
        self.assertEqual(run(extra=['--ts-adapter', '/nonexistent/adapter']).returncode, 1)

    def test_inputs_and_tolerances(self):
        for extra in (['--atol', '-1'], ['--rtol', 'NaN'], ['--corpus', '/nonexistent'], ['--ts-adapter', "'"], ['--ts-adapter', '']):
            self.assertEqual(run(extra=extra).returncode, 2)
        self.assertEqual(run(ts='mismatch', extra=['--atol', '1', '--rtol', '0']).returncode, 0)
        self.assertEqual(run(ts='mismatch', extra=['--atol', '0.999', '--rtol', '0']).returncode, 1)
        self.assertEqual(run(ts='mismatch', extra=['--atol', '0', '--rtol', '0.5']).returncode, 0)
        self.assertEqual(run(ts='mismatch', extra=['--atol', '0', '--rtol', '0.49']).returncode, 1)
        self.assertEqual(run(ts='exit', extra=['--atol', '-1']).returncode, 2)

    def test_extreme_numbers(self):
        zero = ['--atol', '0', '--rtol', '0']
        result = run(rust='tiny', wasm='zero', ts='tiny', extra=zero)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('E+400', result.stdout)
        self.assertEqual(run(rust='huge', wasm='huge', ts='huge', extra=zero).returncode, 0)
        self.assertEqual(run(rust='huge', wasm='zero', ts='huge', extra=zero).returncode, 1)
        self.assertEqual(run(rust='largeint', wasm='largeint', ts='largeint', extra=zero).returncode, 0)
        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = pathlib.Path(tmp) / 'large.json'
            result = run(rust='largeint', wasm='largeint', ts=None, extra=zero + ['--receipt-out', str(receipt_path)])
            self.assertEqual(result.returncode, 0, result.stderr)
            doc = json.loads(receipt_path.read_text(encoding='utf-8'))
            self.assertEqual(doc['status'], 'pass')
            self.assertEqual(doc['legs']['wasm']['checksum'], '1' + '0' * 5000)

    def test_provenance_surfaces_and_receipt_output(self):
        expected_sha256 = hashlib.sha256(INPUT.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = pathlib.Path(tmp) / 'vox-receipt.json'
            result = run(
                rust='ok',
                wasm='ok',
                ts=None,
                extra=[
                    '--worklet-adapter', adapter('ok'),
                    '--wasm-surface', 'page',
                    '--faber-sha', 'ABCDEF1234',
                    '--plugin-sha', '0123456789abcdef',
                    '--host-sha', 'fedcba9876543210',
                    '--receipt-out', str(receipt_path),
                ],
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('provenance: faber=abcdef1234 plugin=0123456789abcdef host=fedcba9876543210', result.stdout)
            self.assertIn('surfaces: page, worklet', result.stdout)
            self.assertIn('ts: not measured', result.stdout)
            doc = json.loads(receipt_path.read_text(encoding='utf-8'))
            self.assertEqual(doc['schema'], 'vox-verify-receipt-v1')
            self.assertEqual(doc['status'], 'pass')
            self.assertEqual(doc['provenance'], {
                'faber_sha': 'abcdef1234',
                'plugin_sha': '0123456789abcdef',
                'host_sha': 'fedcba9876543210',
                'wasm_sha256': expected_sha256,
            })
            self.assertEqual(doc['execution_surfaces'], ['page', 'worklet'])
            self.assertEqual(doc['legs']['wasm']['surface'], 'page')
            self.assertEqual(doc['legs']['worklet']['surface'], 'worklet')
            self.assertEqual(doc['legs']['ts']['status'], 'not_measured')
            self.assertEqual(doc['comparisons']['wasm']['status'], 'match')
            self.assertEqual(doc['comparisons']['worklet']['status'], 'match')
            self.assertEqual(doc['failures'], [])

        worklet_only = run(rust='ok', wasm=None, ts=None, extra=['--worklet-adapter', adapter('ok')])
        self.assertEqual(worklet_only.returncode, 0, worklet_only.stderr)
        self.assertIn('surfaces: worklet', worklet_only.stdout)
        self.assertIn('wasm: not measured', worklet_only.stdout)
        self.assertIn('ts: not measured', worklet_only.stdout)

    def test_wasm_changes_during_adapters_fail_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            wasm = tmp / 'input.wasm'
            script = tmp / 'adapter.py'
            receipt_path = tmp / 'receipt.json'
            script.write_text(
                "import pathlib, sys\n"
                "w = pathlib.Path(sys.argv[-1])\n"
                "assert w.read_bytes() == b'original'\n"
                "if sys.argv[1] == 'change':\n"
                "    w.write_bytes(b'changed')\n"
                "elif sys.argv[1] == 'delete':\n"
                "    w.unlink()\n"
                "print('{\"case_count\":1,\"passed\":1,\"checksum\":1,\"elapsed_seconds\":1,\"audio_seconds\":1}')\n",
                encoding='utf-8',
            )
            for mode, diagnostic in [
                ('change', 'provenance: Wasm input changed after wasm adapter'),
                ('delete', 'provenance: cannot hash Wasm input after wasm adapter'),
            ]:
                with self.subTest(mode=mode):
                    wasm.write_bytes(b'original')
                    result = run(rust=None, wasm=None, ts=None, extra=[
                        '--wasm', str(wasm), '--corpus', str(tmp),
                        '--rust-adapter', shlex.join([sys.executable, str(script), 'ok']),
                        '--wasm-adapter', shlex.join([sys.executable, str(script), mode]),
                        '--receipt-out', str(receipt_path),
                    ])
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(diagnostic, result.stderr)
                    doc = json.loads(receipt_path.read_text(encoding='utf-8'))
                    self.assertEqual(doc['status'], 'fail')
                    self.assertTrue(any(diagnostic in failure for failure in doc['failures']))
                    self.assertEqual(doc['provenance']['wasm_sha256'], hashlib.sha256(b'original').hexdigest())

    def test_wasm_restored_by_later_adapter_still_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            wasm = tmp / 'input.wasm'
            wasm.write_bytes(b'original')
            script = tmp / 'adapter.py'
            script.write_text(
                "import pathlib, sys\n"
                "w = pathlib.Path(sys.argv[-1])\n"
                "w.write_bytes(b'changed' if sys.argv[1] == 'change' else b'original')\n"
                "print('{\"case_count\":1,\"passed\":1,\"checksum\":1,\"elapsed_seconds\":1,\"audio_seconds\":1}')\n",
                encoding='utf-8',
            )
            receipt_path = tmp / 'receipt.json'
            result = run(rust=None, wasm=None, ts=None, extra=[
                '--wasm', str(wasm),
                '--rust-adapter', shlex.join([sys.executable, str(script), 'change']),
                '--wasm-adapter', shlex.join([sys.executable, str(script), 'restore']),
                '--receipt-out', str(receipt_path),
            ])
            self.assertEqual(result.returncode, 1, result.stderr)
            diagnostic = 'provenance: Wasm input changed after rust adapter'
            self.assertIn(diagnostic, result.stderr)
            doc = json.loads(receipt_path.read_text(encoding='utf-8'))
            self.assertEqual(doc['status'], 'fail')
            self.assertIn(diagnostic, doc['failures'])
            self.assertEqual(doc['provenance']['wasm_sha256'], hashlib.sha256(b'original').hexdigest())
            self.assertEqual(wasm.read_bytes(), b'original')

    def test_provenance_and_surface_input_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_parent = pathlib.Path(tmp) / 'nope' / 'receipt.json'
            for kwargs, extra in [
                ({'wasm': None, 'ts': None}, []),
                ({'wasm': None, 'ts': 'ok'}, ['--wasm-surface', 'page']),
                ({}, ['--wasm-surface', 'browser']),
                ({}, ['--faber-sha', 'not-a-sha']),
                ({}, ['--faber-sha', 'abcdef1\n']),
                ({}, ['--plugin-sha', '123456']),
                ({}, ['--host-sha', 'a' * 41]),
                ({}, ['--receipt-out', tmp]),
                ({}, ['--receipt-out', str(pathlib.Path(tmp) / 'dir') + '/']),
                ({}, ['--receipt-out', str(missing_parent)]),
                ({}, ['--receipt-out', '   ']),
            ]:
                with self.subTest(kwargs=kwargs, extra=extra):
                    result = run(**kwargs, extra=extra)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn('invalid input:', result.stderr)
                    self.assertFalse(missing_parent.exists())

    def test_receipt_cannot_alias_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            corpus, wasm = root / 'corpus', root / 'module.wasm'
            corpus.write_bytes(b'original corpus')
            wasm.write_bytes(b'original wasm')
            marker = root / 'invoked'
            script = "import pathlib,sys; pathlib.Path(sys.argv[1]).touch(); print('{\"case_count\":1,\"passed\":1,\"checksum\":1,\"elapsed_seconds\":1,\"audio_seconds\":1}')"
            sentinel = shlex.join([sys.executable, '-c', script, str(marker)])
            for input_path in (corpus, wasm):
                symlink = root / (input_path.name + '.symlink')
                hardlink = root / (input_path.name + '.hardlink')
                symlink.symlink_to(input_path)
                hardlink.hardlink_to(input_path)
                for destination in (input_path, symlink, hardlink):
                    with self.subTest(input=input_path.name, destination=destination.name):
                        result = run(ts=None, extra=[
                            '--corpus', str(corpus), '--wasm', str(wasm),
                            '--rust-adapter', sentinel, '--wasm-adapter', sentinel,
                            '--receipt-out', str(destination),
                        ])
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertIn('invalid input:', result.stderr)
                        self.assertFalse(marker.exists())
                        self.assertEqual(corpus.read_bytes(), b'original corpus')
                        self.assertEqual(wasm.read_bytes(), b'original wasm')

            destination = root / 'independent.json'
            destination.write_bytes(b'old receipt')
            result = run(ts=None, extra=[
                '--corpus', str(corpus), '--wasm', str(wasm),
                '--rust-adapter', sentinel, '--wasm-adapter', sentinel,
                '--receipt-out', str(destination),
            ])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(marker.exists())
            self.assertEqual(json.loads(destination.read_text())['schema'], 'vox-verify-receipt-v1')
            self.assertEqual(corpus.read_bytes(), b'original corpus')
            self.assertEqual(wasm.read_bytes(), b'original wasm')

    def test_diagnosable_failures_and_failure_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = pathlib.Path(tmp) / 'fail-receipt.json'
            result = run(
                rust='ok',
                wasm='mismatch',
                ts='differentcount',
                extra=['--wasm-surface', 'page', '--receipt-out', str(receipt_path)],
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn('wasm vs rust: mismatch: checksum delta 1 > tolerance 0.000002', result.stderr)
            self.assertIn('ts vs rust: mismatch: case_count 3 != rust 2', result.stderr)
            doc = json.loads(receipt_path.read_text(encoding='utf-8'))
            self.assertEqual(doc['status'], 'fail')
            self.assertEqual(doc['comparisons']['wasm']['status'], 'mismatch')
            self.assertFalse(doc['comparisons']['wasm']['checksum_match'])
            self.assertFalse(doc['comparisons']['ts']['count_match'])
            self.assertEqual(len(doc['failures']), 2)

            rust_fail_receipt = pathlib.Path(tmp) / 'rust-fail.json'
            rust_fail = run(rust='exit', wasm='ok', ts=None, extra=['--receipt-out', str(rust_fail_receipt)])
            self.assertEqual(rust_fail.returncode, 1)
            self.assertIn('rust: adapter failure: exit 3: (no output)', rust_fail.stderr)
            self.assertIn('comparison skipped: rust reference adapter failed', rust_fail.stderr)
            rust_doc = json.loads(rust_fail_receipt.read_text(encoding='utf-8'))
            self.assertEqual(rust_doc['status'], 'fail')
            self.assertEqual(rust_doc['comparisons']['wasm']['status'], 'skipped')

        stdout_exit = run(ts='stdout-exit')
        self.assertEqual(stdout_exit.returncode, 1)
        self.assertIn('ts: adapter failure: exit 4: adapter failed on stdout', stdout_exit.stderr)

        missing = run(ts='missing')
        self.assertEqual(missing.returncode, 1)
        self.assertIn("missing required field 'checksum'", missing.stderr)

        partial = run(ts='partial')
        self.assertEqual(partial.returncode, 1)
        self.assertIn('ts: partial pass (1/2)', partial.stderr)

        bad_stdout = run(ts='stdout-bytes')
        self.assertEqual(bad_stdout.returncode, 1)
        self.assertIn('non-UTF-8 stdout', bad_stdout.stderr)

        bad_stderr = run(ts='stderr-bytes')
        self.assertEqual(bad_stderr.returncode, 1)
        self.assertIn('non-UTF-8 stderr', bad_stderr.stderr)


if __name__ == '__main__':
    unittest.main()
