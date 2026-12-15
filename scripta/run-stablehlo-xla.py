#!/usr/bin/env python3
"""Run a StableHLO module with PJRT and compare complete output tensors."""
import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path


def tensor(value):
    if not isinstance(value, dict) or set(value) != {'dtype', 'shape', 'data'}:
        raise ValueError('tensor must contain dtype, shape and data')
    dtype = value['dtype']
    if dtype not in ('f32', 'i32'):
        raise ValueError('tensor dtype must be f32 or i32')
    shape, data = value['shape'], value['data']
    if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError('invalid tensor shape')
    if not isinstance(data, list) or len(data) != math.prod(shape):
        raise ValueError('tensor data length does not match shape')
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in data):
        raise ValueError('tensor data must be finite numbers')
    if dtype == 'f32' and any(abs(x) > 3.4028234663852886e38 for x in data):
        raise ValueError('f32 tensor data out of range')
    if dtype == 'i32' and any(type(x) is not int or not -(2**31) <= x < 2**31 for x in data):
        raise ValueError('i32 tensor data out of range')
    return dtype, shape, data


def cases(value, key):
    if not isinstance(value, dict) or set(value) != {'cases'} or not isinstance(value['cases'], list) or not value['cases']:
        raise ValueError('expected nonempty cases list')
    result = {}
    for case in value['cases']:
        if not isinstance(case, dict) or set(case) != {'name', key} or not isinstance(case['name'], str) or not case['name'] or case['name'] in result:
            raise ValueError('invalid or duplicate case name')
        if not isinstance(case[key], list) or not case[key]:
            raise ValueError('case tensors must be a nonempty list')
        result[case['name']] = [tensor(t) for t in case[key]]
    return result


def compare(actual, expected, atol, rtol):
    if actual.keys() != expected.keys():
        raise ValueError('reference case names differ from inputs')
    for name in actual:
        got, want = actual[name], expected[name]
        if len(got) != len(want):
            return f'{name}: output count differs'
        for index, ((dtype, shape, data), (ref_dtype, ref_shape, ref)) in enumerate(zip(got, want)):
            if dtype != ref_dtype:
                return f'{name}: output {index} dtype {dtype} != {ref_dtype}'
            if shape != ref_shape:
                return f'{name}: output {index} shape {shape} != {ref_shape}'
            if len(data) != len(ref):
                return f'{name}: output {index} element count {len(data)} != {len(ref)}'
            for i, (a, b) in enumerate(zip(data, ref)):
                if not math.isfinite(a) or (a != b if dtype == 'i32' else abs(a-b) > atol + rtol * abs(b)):
                    return f'{name}: output {index} element {i}: {a} != {b}'
    return None


def wrapper(text, entry, inputs, expected, tuple_output=False, unit_args=()):
    # PJRT requires @main, while Faber preserves the source function name.
    if entry == 'main':
        if tuple_output or unit_args:
            raise ValueError('tuple-output and unit-arg require a named entry')
        return text
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', entry):
        raise ValueError('entry must be a simple MLIR symbol')
    if re.search(r'func\.func\s+(?:(?:public|private|nested)\s+)?@(?:main\b|"main")', text):
        raise ValueError('module already has a main function')
    signatures = {(tuple((t[0], tuple(t[1])) for t in inputs[name]),
                   tuple((t[0], tuple(t[1])) for t in expected[name])) for name in inputs}
    if len(signatures) != 1:
        raise ValueError('all cases must have the same input and output signatures')
    ins, outs = signatures.pop()
    if not tuple_output and len(outs) != 1:
        raise ValueError('multiple outputs require --tuple-output')
    if len(set(unit_args)) != len(unit_args) or any(i < 0 or i >= len(ins) + len(unit_args) for i in unit_args):
        raise ValueError('unit argument positions must be unique and in range')
    def ty(t):
        dtype, shape = t
        return 'tensor<' + ''.join(str(n) + 'x' for n in shape) + dtype + '>'
    argtypes = [ty(t) for t in ins]
    outtypes = [ty(t) for t in outs]
    params = ', '.join(f'%arg{i}: {t}' for i, t in enumerate(argtypes))
    call_args = [f'%arg{i}' for i in range(len(ins))]
    call_types = argtypes.copy()
    for index in sorted(unit_args):
        call_args.insert(index, '%unit')
        call_types.insert(index, 'tuple<>')
    result_types = ', '.join(outtypes)
    result_type = f'tuple<{result_types}>' if tuple_output else outtypes[0]
    main_result = f'({result_types})' if len(outs) > 1 else outtypes[0]
    body = f'\n  func.func public @main({params}) -> {main_result} {{\n'
    if unit_args:
        body += '    %unit = "stablehlo.tuple"() : () -> tuple<>\n'
    body += (f'    %result = func.call @"{entry}"({", ".join(call_args)}) : '
             f'({", ".join(call_types)}) -> {result_type}\n')
    if tuple_output:
        for index, output_type in enumerate(outtypes):
            body += (f'    %out{index} = "stablehlo.get_tuple_element"(%result) '
                     f'<{{index = {index} : i32}}> : ({result_type}) -> {output_type}\n')
        values = ', '.join(f'%out{i}' for i in range(len(outs)))
    else:
        values = '%result'
    body += f'    return {values} : {result_types}\n  }}\n'
    end = text.rfind('}')
    if end < 0 or text[end+1:].strip():
        raise ValueError('expected a single MLIR module')
    return text[:end] + body + text[end:]


def execute(text, inputs, platform):
    import jax
    import jaxlib
    import numpy as np
    from jax.extend import backend
    client = backend.get_backend(platform)
    device = client.local_devices()[0]
    executable = client.compile_and_load(text, [device])
    result = {}
    for name, tensors in inputs.items():
        args = [jax.device_put(np.asarray(data, dtype={'f32': np.float32, 'i32': np.int32}[dtype]).reshape(shape), device) for dtype, shape, data in tensors]
        outputs = executable.execute(args)
        result[name] = [({'float32': 'f32', 'int32': 'i32'}.get(str(np.asarray(out).dtype), str(np.asarray(out).dtype)), list(np.asarray(out).shape), np.asarray(out).ravel().tolist()) for out in outputs]
    return result, jax.__version__, jaxlib.__version__


def main(argv=None, runner=execute):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='run the bundled smoke fixtures')
    parser.add_argument('--suite', action='store_true', help='run the source-pipeline parity tests')
    parser.add_argument('--mlir', type=Path)
    parser.add_argument('--cases', type=Path)
    ref = parser.add_mutually_exclusive_group()
    ref.add_argument('--reference', type=Path)
    ref.add_argument('--reference-adapter', nargs='+', help='command receiving case JSON on stdin')
    parser.add_argument('--outputs', type=Path, help='write verified output tensors as case JSON')
    parser.add_argument('--entry', default='main', help='Faber function to call (default: main)')
    parser.add_argument('--tuple-output', action='store_true', help='unpack the entry tuple return')
    parser.add_argument('--unit-arg', action='append', type=int, default=[], metavar='INDEX',
                        help='insert an empty tuple at this zero-based argument position')
    parser.add_argument('--platform', '--backend', choices=['cpu', 'tpu'], default='cpu')
    parser.add_argument('--atol', type=float, default=1e-5)
    parser.add_argument('--rtol', type=float, default=1e-4)
    args = parser.parse_args(argv)
    if args.suite:
        if (args.self_test or args.mlir or args.cases or args.reference or args.reference_adapter or
                args.entry != 'main' or args.tuple_output or args.unit_arg or args.outputs or
                args.atol != 1e-5 or args.rtol != 1e-4):
            parser.error('--suite cannot be combined with input, entry or tolerance options')
        return run_suite(args.platform)
    if args.self_test:
        if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
            print('stablehlo verification error: tolerances must be finite and nonnegative', file=sys.stderr)
            return 2
        if (args.mlir or args.cases or args.reference or args.reference_adapter or
                args.entry != 'main' or args.tuple_output or args.unit_arg or args.outputs):
            parser.error('--self-test cannot be combined with input or entry options')
        fixtures = Path(__file__).resolve().parent / 'fixtures/stablehlo-xla'
        statuses = []
        for name, entry in (('matmul', 'dense'), ('softmax', 'softmax'), ('stencil', 'step')):
            print(f'self-test: {name}', file=sys.stderr)
            args.mlir = fixtures / f'{name}.mlir'
            args.cases = fixtures / f'{name}-cases.json'
            args.reference = fixtures / f'{name}-reference.json'
            args.entry = entry
            statuses.append(verify(args, runner))
        return max(statuses)
    if not args.mlir or not args.cases or not (args.reference or args.reference_adapter):
        parser.error('--mlir, --cases and a reference are required unless using --self-test')
    return verify(args, runner)


def run_suite(platform):
    root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env.update(STABLEHLO_XLA_PYTHON=sys.executable, STABLEHLO_XLA_PLATFORM=platform)
    for name in ('driver::stablehlo_output::parity_tests::stablehlo_forward_reference_pjrt',
                 'driver::stablehlo_output::tests::stablehlo_generated_gradient_reference'):
        command = ['cargo', 'test', '--locked', '-p', 'radix-module', '--no-default-features', '--features', 'external-emitter-tests',
                   '--lib', name, '--', '--exact', '--nocapture']
        try:
            result = subprocess.run(command, cwd=root, env=env, check=False, capture_output=True, text=True)
        except OSError as exc:
            print(f'suite failed to start: {exc}', file=sys.stderr)
            return 2
        print(result.stdout, end='')
        print(result.stderr, end='', file=sys.stderr)
        if result.returncode or 'test result: ok. 1 passed; 0 failed;' not in result.stdout:
            print(f'suite failed: {name} (status {result.returncode})', file=sys.stderr)
            return 1
    return 0


def verify(args, runner):
    try:
        if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
            raise ValueError('tolerances must be finite and nonnegative')
        text = args.mlir.read_text()
        case_text = args.cases.read_text()
        inputs = cases(json.loads(case_text), 'inputs')
        if args.reference:
            reference = args.reference.read_text()
        else:
            try:
                proc = subprocess.run(args.reference_adapter, input=case_text, text=True, capture_output=True, check=False)
            except OSError as exc:
                print(f'reference adapter failed: {exc}', file=sys.stderr)
                return 1
            if proc.returncode:
                print(f'reference adapter failed ({proc.returncode}): {proc.stderr.strip()}', file=sys.stderr)
                return 1
            reference = proc.stdout
        expected = cases(json.loads(reference), 'outputs')
        if inputs.keys() != expected.keys():
            raise ValueError('reference case names differ from inputs')
        text = wrapper(text, args.entry, inputs, expected, args.tuple_output, args.unit_arg)
        actual, jax_version, jaxlib_version = runner(text, inputs, args.platform)
        mismatch = compare(actual, expected, args.atol, args.rtol)
        if mismatch is None and args.outputs:
            output_cases = [{'name': name, 'outputs': [{'dtype': dtype, 'shape': shape, 'data': data}
                             for dtype, shape, data in tensors]} for name, tensors in actual.items()]
            args.outputs.write_text(json.dumps({'cases': output_cases}, allow_nan=False))
        print(json.dumps({'case_count': len(inputs), 'cases': list(inputs), 'passed': mismatch is None, 'platform': args.platform,
                          'jax_version': jax_version, 'jaxlib_version': jaxlib_version, 'mismatch': mismatch}))
        return int(mismatch is not None)
    except (OSError, ValueError, ImportError, RuntimeError, IndexError, TypeError, OverflowError) as exc:
        print(f'stablehlo verification error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
