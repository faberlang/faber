#!/usr/bin/env python3
"""Opt-in native integer boundary benchmarks with independently checked results."""

import argparse
import hashlib
import itertools
import json
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

WIDTHS = tuple(w + delta for w in (64, 128, 256, 512) for delta in (-1, 0, 1))
OPERATIONS = ("add", "multiply", "divide", "remainder", "store")
INPUTS = ("small", "high")
REPRESENTATIONS = ("fixed", "inf")
SYMBOLS = {"add": "+", "multiply": "*", "divide": "/", "remainder": "%", "store": "+"}


def operands(width, input_kind):
    if input_kind == "small":
        return 43, 7
    return (1 << (width - 1)) + 17, (1 << (width - 2)) + 3


def evaluate(operation, a, b):
    if operation in ("add", "store"):
        return a + b
    if operation == "multiply":
        return a * b
    if operation == "divide":
        return a // b
    return a % b


def widths_for(width, operation, representation):
    """Conservative static result bounds for unsigned inputs, before the store."""
    expression = {"add": width + 1, "store": width + 1, "multiply": 2 * width,
                  "divide": width, "remainder": width}[operation]
    if representation == "inf":
        return {"operand_bits": None, "expression_bound_bits": None, "return_bits": None}
    result = width if operation == "store" else expression
    return {"operand_bits": width, "expression_bound_bits": expression, "return_bits": result}


def source_for(width, operation, input_kind, representation, iterations):
    a, b = operands(width, input_kind)
    if representation == "inf":
        operand = result = "inf"
    else:
        bounds = widths_for(width, operation, representation)
        operand = f"unsigned[{width}]"
        result = f"unsigned[{bounds['return_bits']}]"
    expression = f"a {SYMBOLS[operation]} b"
    if operation == "store":
        body = f"{{\n    let {result} checked ← {expression}\n    return checked\n}}"
    else:
        body = f"∴ {expression}"
    return f'''import from "norma:console"
import from "norma:time"

fn compute({operand} a, {operand} b) → {result} {body}

main {{
    let {operand} a ← {a}
    let {operand} b ← {b}
    mut {result} forward ← 0
    mut {result} reverse ← 0
    mut u32 i ← 0
    let int start ← time.monotonic()
    for ∞ while i ≺ {iterations} {{
        forward ← forward ⊻ compute(a, b)
        reverse ← reverse ⊻ compute(b, a)
        i ← i + 1
    }}
    let int elapsed ← time.monotonic() - start
    console.out ⇇ "§\\n"(forward)
    console.out ⇇ "§\\n"(reverse)
    console.out ⇇ "§\\n"(elapsed)
}}
'''


def expected_values(width, operation, input_kind, iterations):
    a, b = operands(width, input_kind)
    forward = evaluate(operation, a, b)
    reverse = evaluate(operation, b, a)
    if iterations % 2 == 0:
        return 0, 0
    return forward, reverse


def store_overflow_source(width):
    maximum = (1 << width) - 1
    return f'''import from "norma:console"
fn compute(unsigned[{width}] a, unsigned[{width}] b) → unsigned[{width}] {{
    let unsigned[{width}] checked ← a + b
    return checked
}}
main {{
    let unsigned[{width}] a ← {maximum}
    let unsigned[{width}] b ← 1
    let unsigned[{width}] result ← compute(a, b)
    console.out ⇇ "§\\n"(result)
}}
'''


def check_store_trap(process, width):
    message = process.stdout + process.stderr
    return (process.returncode != 0 and "integer overflow" in message
            and "checked" in message and str(1 << width) in message)


def verify_store(compiler, directory, width, jit):
    path = directory / f"overflow-w{width}.fab"
    path.write_text(store_overflow_source(width))
    result = {}
    if jit:
        process = invoke([compiler, "run", "-t", "clif-jit", str(path)])
        result["jit"] = ({"status": "ok"} if check_store_trap(process, width)
                         else {"status": "unexpected", "exit_code": process.returncode,
                               "stdout": process.stdout, "stderr": process.stderr})
    process = invoke([compiler, "build", "-t", "clif", str(path), "-o", str(directory / f"overflow-w{width}")])
    if process.returncode:
        result["native"] = failure("build", process)
    else:
        binary = process.stdout.strip().splitlines()[-1]
        process = invoke([binary])
        result["native"] = ({"status": "ok"} if check_store_trap(process, width)
                            else {"status": "unexpected", "exit_code": process.returncode,
                                  "stdout": process.stdout, "stderr": process.stderr})
    return result


def parse_output(output, expected):
    lines = output.strip().splitlines()
    if len(lines) != 3:
        raise ValueError(f"expected two results and elapsed nanoseconds, got {output!r}")
    forward, reverse, elapsed = map(int, lines)
    if (forward, reverse) != expected or elapsed < 0:
        raise ValueError(f"incorrect result or clock reading: {output!r}; expected {expected!r}")
    return elapsed


def hir_widths(hir):
    """Read the compute expression's types from the debug HIR type table."""
    try:
        table = hir.split("      types\n", 1)[1].split("\n    )", 1)[0]
        entries = re.findall(r"^      \(([^\n]*)", table, re.MULTILINE)
        compute = hir.split('          "compute"\n', 1)[1]
        span = r"\(span\s+\d+\s+\d+\)"
        expression = rf"\(\s*expression\s+\d+\s+{span}\s+(\d+)"
        pattern = rf"{expression}\s+\(\s*binary\s+\w+\s+{expression}.*?{expression}"
        match = re.search(pattern, compute, re.DOTALL)
        if not match:
            raise ValueError("binary expression not found")

        def width(index):
            entry = entries[int(index)]
            if "int inf" in entry or entry == "primitive int)":
                return "inf"
            explicit = re.search(r"(?:unsigned|signed)-bits (\d+)", entry)
            shorthand = re.search(r"int [ui](\d+)", entry)
            if explicit or shorthand:
                return int((explicit or shorthand).group(1))
            raise ValueError(f"unrecognized type {entry}")

        return {"result": width(match[1]), "operands": [width(match[2]), width(match[3])]}
    except (IndexError, ValueError) as error:
        return {"status": "unavailable", "detail": str(error)}


def invoke(command):
    return subprocess.run(command, capture_output=True, text=True)


def failure(stage, process):
    return {"status": f"{stage}_failed", "exit_code": process.returncode,
            "stdout": process.stdout, "stderr": process.stderr}


def save_evidence(directory, name, source, obj, binary, compiler, source_path):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.fab").write_text(source)
    evidence = {}
    hir = invoke([compiler, "debug", "hir", str(source_path)])
    hir_path = directory / f"{name}.hir.txt"
    hir_path.write_text(hir.stdout + hir.stderr)
    evidence["hir"] = {"file": hir_path.name, "exit_code": hir.returncode}
    for label, tool, options in (
        ("symbols", "nm", ["-u"]),
        ("disassembly", "llvm-objdump", ["-d", "-r"]),
    ):
        executable = shutil.which(tool)
        if executable is None:
            evidence[label] = "tool unavailable"
            continue
        process = invoke([executable, *options, str(obj)])
        path = directory / f"{name}.{label}.txt"
        path.write_text(process.stdout + process.stderr)
        evidence[label] = {"file": path.name, "exit_code": process.returncode}
    # Inspect the linked helper only when the object actually references it.
    disassembly = directory / f"{name}.disassembly.txt"
    objdump = shutil.which("llvm-objdump")
    nm = shutil.which("nm")
    if objdump and nm and disassembly.exists() and "wide_limbs_binop" in disassembly.read_text():
        symbols = invoke([nm, "-g", str(binary)])
        matches = [line.split()[-1] for line in symbols.stdout.splitlines()
                   if line.split() and line.split()[-1].endswith("faber_clif_v1_wide_limbs_binop")]
        if matches:
            process = invoke([objdump, f"--disassemble-symbols={matches[0]}", "-d", str(binary)])
            path = directory / f"{name}.wide-binop.txt"
            path.write_text(process.stdout + process.stderr)
            evidence["linked_wide_binop"] = {"file": path.name, "exit_code": process.returncode}
    return evidence


def run_case(compiler, directory, case, iterations, runs, jit, evidence_dir):
    width, operation, input_kind, representation = case
    name = f"w{width}-{operation}-{input_kind}-{representation}"
    source = source_for(*case, iterations)
    path = directory / f"{name}.fab"
    path.write_text(source)
    expected = expected_values(width, operation, input_kind, iterations)
    a, b = operands(width, input_kind)
    result = {"case": name, **widths_for(width, operation, representation),
              "input_actual_bits": [a.bit_length(), b.bit_length()],
              "result_actual_bits": [evaluate(operation, a, b).bit_length(),
                                     evaluate(operation, b, a).bit_length()],
              "expected": [str(x) for x in expected]}
    hir = invoke([compiler, "debug", "hir", str(path)])
    result["hir_widths"] = (hir_widths(hir.stdout) if not hir.returncode
                            else failure("hir", hir))
    if jit:
        process = invoke([compiler, "run", "-t", "clif-jit", str(path)])
        if process.returncode:
            result["jit"] = failure("run", process)
        else:
            try:
                parse_output(process.stdout, expected)
                result["jit"] = {"status": "ok"}
            except ValueError as error:
                result["jit"] = {"status": "invalid_output", "detail": str(error)}
    output_dir = directory / name
    process = invoke([compiler, "build", "-t", "clif", str(path), "-o", str(output_dir)])
    if process.returncode:
        result.update(failure("build", process))
        return result
    lines = process.stdout.strip().splitlines()
    if not lines:
        result.update(status="missing_binary", detail=process.stderr)
        return result
    binary = Path(lines[-1])
    if not binary.is_file():
        result.update(status="missing_binary", detail=process.stdout)
        return result
    if evidence_dir:
        obj = output_dir / f"{name}.o"
        result["evidence"] = (save_evidence(evidence_dir, name, source, obj, binary, compiler, path)
                              if obj.is_file() else {"status": "object unavailable"})
    samples = []
    for _ in range(runs + 1):
        process = invoke([str(binary)])
        if process.returncode:
            result.update(failure("run", process))
            return result
        try:
            samples.append(parse_output(process.stdout, expected))
        except ValueError as error:
            result.update(status="invalid_output", detail=str(error))
            return result
    measured = samples[1:]
    result.update(status="ok", samples_ns=samples, median_ns=statistics.median(measured),
                  spread_ns=max(measured) - min(measured))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, type=Path)
    parser.add_argument("--revision", required=True, help="compiler revision or build identity")
    parser.add_argument("--width", action="append", type=int, choices=WIDTHS)
    parser.add_argument("--operation", action="append", choices=OPERATIONS)
    parser.add_argument("--input", action="append", choices=INPUTS)
    parser.add_argument("--representation", action="append", choices=REPRESENTATIONS)
    parser.add_argument("--iterations", type=int, default=10001)
    parser.add_argument("--runs", type=int, default=5, help="measured runs after one warmup")
    parser.add_argument("--jit", action="store_true", help="also verify results with JIT")
    parser.add_argument("--evidence-dir", type=Path, help="save native objects' symbol and disassembly reports")
    args = parser.parse_args()
    if not 1 <= args.iterations <= 2**32 - 1 or args.iterations % 2 == 0 or args.runs < 1:
        parser.error("iterations must be an odd positive u32 and runs must be positive")
    compiler = str(args.compiler.resolve())
    cases = itertools.product(args.width or WIDTHS, args.operation or OPERATIONS,
                              args.input or INPUTS, args.representation or REPRESENTATIONS)
    with tempfile.TemporaryDirectory(prefix="faber-integer-boundaries-") as temp:
        results = [run_case(compiler, Path(temp), case, args.iterations, args.runs,
                            args.jit, args.evidence_dir) for case in cases]
        store_checks = {str(width): verify_store(compiler, Path(temp), width, args.jit)
                        for width in (args.width or WIDTHS)
                        if "store" in (args.operation or OPERATIONS)
                        and "fixed" in (args.representation or REPRESENTATIONS)}
    print(json.dumps({"compiler_revision": args.revision,
                      "compiler_version": invoke([compiler, "--version"]).stdout.strip(),
                      "compiler_sha256": hashlib.sha256(Path(compiler).read_bytes()).hexdigest(),
                      "platform": {"system": platform.system(), "architecture": platform.machine()},
                      "iterations": args.iterations,
                      "measured_runs": args.runs, "results": results,
                      "store_overflow_checks": store_checks}, indent=2))
    return int(any(r["status"] != "ok" or r.get("jit", {}).get("status", "ok") != "ok"
                   for r in results)
               or any(check["status"] != "ok" for checks in store_checks.values()
                      for check in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
