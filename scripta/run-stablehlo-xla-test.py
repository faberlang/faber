#!/usr/bin/env python3
import contextlib
import importlib.util
import io
import json
import tempfile
import sys
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('stablehlo_xla', ROOT / 'run-stablehlo-xla.py')
xla = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xla)
FIXTURES = ROOT / 'fixtures/stablehlo-xla'


def fake_runner(text, inputs, platform):
    assert 'func.func public @main' in text
    return {'dense': [('f32', [2, 2], [19, 22, 43, 50])]}, 'fake', 'fake'


class HarnessTest(unittest.TestCase):
    def setUp(self):
        self.argv = ['--mlir', str(FIXTURES / 'matmul.mlir'), '--cases', str(FIXTURES / 'matmul-cases.json'),
                     '--reference', str(FIXTURES / 'matmul-reference.json'), '--entry', 'dense']

    def run_harness(self, argv, runner=fake_runner):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = xla.main(argv, runner)
        return status, out.getvalue(), err.getvalue()

    def test_suite_invokes_real_pipeline_tests_and_propagates_failure(self):
        ok = mock.Mock(returncode=0, stdout='test result: ok. 1 passed; 0 failed;', stderr='')
        bad = mock.Mock(returncode=9, stdout='', stderr='')
        with mock.patch.object(xla.subprocess, 'run', side_effect=[ok, bad]) as run:
            status, _, err = self.run_harness(['--suite', '--backend', 'tpu'])
        self.assertEqual(status, 1)
        self.assertEqual(run.call_count, 2)
        self.assertIn('stablehlo_generated_gradient_reference', err)
        for call in run.call_args_list:
            self.assertEqual(call.kwargs['env']['STABLEHLO_XLA_PLATFORM'], 'tpu')
            self.assertEqual(call.kwargs['env']['STABLEHLO_XLA_PYTHON'], sys.executable)
            self.assertIn('radix-module', call.args[0])

    def test_suite_rejects_a_filter_matching_no_tests(self):
        empty = mock.Mock(returncode=0, stdout='test result: ok. 0 passed; 0 failed;', stderr='')
        with mock.patch.object(xla.subprocess, 'run', return_value=empty):
            status, _, err = self.run_harness(['--suite'])
        self.assertEqual(status, 1)
        self.assertIn('suite failed', err)

    def test_self_test_runs_every_fixture_and_propagates_options(self):
        seen = []
        def runner(text, inputs, platform):
            name = next(iter(inputs))
            seen.append((name, platform, text))
            fixture = {'dense': 'matmul', 'softmax': 'softmax', 'stencil': 'stencil'}[name]
            expected = xla.cases(json.loads((FIXTURES / f'{fixture}-reference.json').read_text()), 'outputs')
            return expected, 'fake', 'fake'
        status, out, err = self.run_harness(['--self-test', '--platform', 'tpu'], runner)
        self.assertEqual(status, 0)
        self.assertEqual([(name, platform) for name, platform, _ in seen],
                         [('dense', 'tpu'), ('softmax', 'tpu'), ('stencil', 'tpu')])
        for (_, _, text), entry in zip(seen, ('dense', 'softmax', 'step')):
            self.assertIn('func.func public @main', text)
            self.assertIn(f'func.call @"{entry}"', text)
        receipts = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(len(receipts), 3)
        self.assertTrue(all(receipt['passed'] for receipt in receipts))
        self.assertIn('self-test: softmax', err)

    def test_self_test_propagates_failure_and_runs_remaining_cases(self):
        seen = []
        def runner(text, inputs, platform):
            name = next(iter(inputs))
            seen.append(name)
            if name == 'softmax':
                raise RuntimeError('backend failure')
            fixture = {'dense': 'matmul', 'stencil': 'stencil'}[name]
            return xla.cases(json.loads((FIXTURES / f'{fixture}-reference.json').read_text()), 'outputs'), 'fake', 'fake'
        status, _, err = self.run_harness(['--self-test'], runner)
        self.assertEqual(status, 2)
        self.assertEqual(seen, ['dense', 'softmax', 'stencil'])
        self.assertIn('backend failure', err)

    def test_self_test_reports_mismatch_and_honors_tolerance(self):
        def runner(text, inputs, platform):
            name = next(iter(inputs))
            fixture = {'dense': 'matmul', 'softmax': 'softmax', 'stencil': 'stencil'}[name]
            expected = xla.cases(json.loads((FIXTURES / f'{fixture}-reference.json').read_text()), 'outputs')
            if name == 'softmax':
                expected[name][0][2][0] += 0.01
            return expected, 'fake', 'fake'
        self.assertEqual(self.run_harness(['--self-test'], runner)[0], 1)
        self.assertEqual(self.run_harness(['--self-test', '--atol', '0.02'], runner)[0], 0)

    def test_self_test_rejects_invalid_tolerance(self):
        status, out, err = self.run_harness(['--self-test', '--atol=-inf'])
        self.assertEqual(status, 2)
        self.assertEqual(out, '')
        self.assertIn('tolerances must be finite and nonnegative', err)

    def test_self_test_rejects_conflicting_input(self):
        with self.assertRaises(SystemExit) as error, contextlib.redirect_stderr(io.StringIO()):
            xla.main(['--self-test', '--mlir', 'other.mlir'], fake_runner)
        self.assertEqual(error.exception.code, 2)

    def test_pass_and_receipt(self):
        status, out, _ = self.run_harness(self.argv)
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(out)['case_count'], 1)
        self.assertTrue(json.loads(out)['passed'])

    def test_output_file_is_written_only_on_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'outputs.json'
            status, _, _ = self.run_harness(self.argv + ['--outputs', str(path)])
            self.assertEqual(status, 0)
            expected = json.loads((FIXTURES / 'matmul-reference.json').read_text())
            self.assertEqual(json.loads(path.read_text()), expected)
            path.unlink()
            def wrong(*_):
                return {'dense': [('f32', [2, 2], [0, 0, 0, 0])]}, 'fake', 'fake'
            self.assertEqual(self.run_harness(self.argv + ['--outputs', str(path)], wrong)[0], 1)
            self.assertFalse(path.exists())

    def test_mismatch_does_not_cancel_in_checksum(self):
        def wrong(*_):
            return {'dense': [('f32', [2, 2], [20, 21, 43, 50])]}, 'fake', 'fake'
        status, out, _ = self.run_harness(self.argv, wrong)
        self.assertEqual(status, 1)
        self.assertIn('element 0', json.loads(out)['mismatch'])

    def test_short_result_cannot_pass_by_zip_truncation(self):
        actual = {'case': [('f32', [2], [1.0])]}
        expected = {'case': [('f32', [2], [1.0, 2.0])]}
        self.assertIn('element count', xla.compare(actual, expected, 1e-5, 1e-4))

    def test_nonfinite_output_fails(self):
        def wrong(*_):
            return {'dense': [('f32', [2, 2], [float('nan'), 22, 43, 50])]}, 'fake', 'fake'
        self.assertEqual(self.run_harness(self.argv, wrong)[0], 1)

    def test_invalid_inputs_and_tolerance(self):
        for tensor in [{'dtype': 'f32', 'shape': [2], 'data': [1]},
                       {'dtype': 'f32', 'shape': [1], 'data': [float('nan')]},
                       {'dtype': 'i32', 'shape': [1], 'data': [2**31]}]:
            with self.assertRaises(ValueError):
                xla.tensor(tensor)
        self.assertEqual(self.run_harness(self.argv + ['--atol', 'nan'])[0], 2)
        self.assertEqual(self.run_harness(self.argv + ['--rtol', '-1'])[0], 2)

    def test_invalid_reference_and_duplicate_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ref.json'
            ref = json.loads((FIXTURES / 'matmul-reference.json').read_text())
            ref['cases'].append(ref['cases'][0])
            path.write_text(json.dumps(ref))
            argv = self.argv.copy()
            argv[argv.index('--reference') + 1] = str(path)
            self.assertEqual(self.run_harness(argv)[0], 2)

    def test_wrapper_and_reject_injection(self):
        inputs = xla.cases(json.loads((FIXTURES / 'matmul-cases.json').read_text()), 'inputs')
        expected = xla.cases(json.loads((FIXTURES / 'matmul-reference.json').read_text()), 'outputs')
        text = (FIXTURES / 'matmul.mlir').read_text()
        wrapped = xla.wrapper(text, 'dense', inputs, expected)
        self.assertIn('func.call @"dense"', wrapped)
        with self.assertRaises(ValueError):
            xla.wrapper(text, 'dense" ) }', inputs, expected)

    def test_companion_wrapper_unpacks_tuple_and_inserts_unit(self):
        inputs = xla.cases(json.loads((FIXTURES / 'tuple-cases.json').read_text()), 'inputs')
        expected = xla.cases(json.loads((FIXTURES / 'tuple-reference.json').read_text()), 'outputs')
        text = (FIXTURES / 'tuple.mlir').read_text()
        wrapped = xla.wrapper(text, 'gradient', inputs, expected, True, [1])
        self.assertIn('func.call @"gradient"(%arg0, %unit, %arg1)', wrapped)
        self.assertIn('"stablehlo.get_tuple_element"(%result) <{index = 1 : i32}>', wrapped)
        for positions in ([3], [1, 1], [-1]):
            with self.assertRaises(ValueError):
                xla.wrapper(text, 'gradient', inputs, expected, True, positions)
        with self.assertRaises(ValueError):
            xla.wrapper(text, 'gradient', inputs, expected)

    def test_stencil_wrapper_preserves_integer_scalar_arguments(self):
        inputs = xla.cases(json.loads((FIXTURES / 'stencil-cases.json').read_text()), 'inputs')
        expected = xla.cases(json.loads((FIXTURES / 'stencil-reference.json').read_text()), 'outputs')
        text = (FIXTURES / 'stencil.mlir').read_text()
        wrapped = xla.wrapper(text, 'step', inputs, expected)
        self.assertIn('tensor<5xf32>, tensor<i32>, tensor<i32>', wrapped)

    def test_tolerance_and_shape(self):
        a = {'x': [('f32', [1], [100.01])]}
        b = {'x': [('f32', [1], [100.0])]}
        self.assertIsNone(xla.compare(a, b, 0.001, 0.001))
        self.assertIsNotNone(xla.compare(a, b, 0, 0))
        self.assertIsNotNone(xla.compare(a, {'x': [('f32', [], [100.01])]}, 1, 1))

    def test_integer_outputs_compare_exactly(self):
        a = {'x': [('i32', [1], [1000001])]}
        b = {'x': [('i32', [1], [1000000])]}
        self.assertIsNotNone(xla.compare(a, b, 1, 1))

    def test_reference_adapter_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / 'adapter.py'
            expected = (FIXTURES / 'matmul-reference.json').read_text()
            adapter.write_text('import sys\nsys.stdin.read()\nprint(' + repr(expected) + ')\n')
            argv = self.argv[:4] + ['--entry', 'dense', '--reference-adapter', sys.executable, str(adapter)]
            self.assertEqual(self.run_harness(argv)[0], 0)
            adapter.write_text('import sys\nsys.exit(7)\n')
            status, _, err = self.run_harness(argv)
            self.assertEqual(status, 1)
            self.assertIn('7', err)
            argv[-2:] = [str(Path(tmp) / 'missing')]
            self.assertEqual(self.run_harness(argv)[0], 1)

    def test_existing_main_is_rejected(self):
        inputs = xla.cases(json.loads((FIXTURES / 'matmul-cases.json').read_text()), 'inputs')
        expected = xla.cases(json.loads((FIXTURES / 'matmul-reference.json').read_text()), 'outputs')
        for spelling in ('@main', '@"main"'):
            with self.assertRaises(ValueError):
                xla.wrapper(f'module {{ func.func public {spelling}() {{}} }}', 'dense', inputs, expected)

    def test_missing_backend_is_exit_two(self):
        def missing(*_):
            raise ImportError('jax missing')
        status, _, err = self.run_harness(self.argv, missing)
        self.assertEqual(status, 2)
        self.assertIn('jax missing', err)


if __name__ == '__main__':
    unittest.main()
