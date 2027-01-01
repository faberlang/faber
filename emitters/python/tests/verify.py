#!/usr/bin/env python3
"""Exercise live HIR schema, package dispatch, build, and explicit refusals."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

HEADER_RE = re.compile(r"\(header\s+(\d+)\s+(\d+)\)")

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = Path(os.environ.get("PYTHON_EMITTER", ROOT / "target/faber-emit-python"))
FABER = os.environ.get("FABER", "faber")


def run(*cmd, data=None, env=None, status=0):
    result = subprocess.run(cmd, input=data, capture_output=True, text=True,
                            env=env, timeout=60)
    assert result.returncode == status, (cmd, result.returncode, result.stderr)
    return result


def refuse(doc, expect=None):
    result = run(PLUGIN, "emit", data=doc, status=2)
    assert result.stdout == ""
    payload = json.loads(result.stderr)
    assert payload["issue"] == "python_unsupported", payload
    if expect is not None:
        assert expect in payload["message"], (expect, payload)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    caps = json.loads(run(PLUGIN, "capabilities").stdout)
    assert isinstance(caps["schema_versions"].get("hir"), int), caps
    assert caps["host_float_widen"] is True
    assert "library_output_extension" not in caps
    assert "package_omit_local_providers" not in caps
    assert caps["package_files_v1"]
    assert caps["supports_package"] and caps["supports_build"]
    assert caps["distinct_build_verb"] and not caps["supports_run"]
    source = root / "main.fab"
    source.write_text('''import from "norma:console"
fn greeting() → string { return "hello" }
main { console.out ⇇ "§\\n"(greeting()) }
''')
    hir = run(FABER, "emit", "--target", "hir", source).stdout
    hir_hdr = HEADER_RE.search(hir)
    assert hir_hdr is not None, hir[:200]
    hir_ver, hir_shape = int(hir_hdr.group(1)), hir_hdr.group(2)
    assert caps["schema_versions"] == {"hir": hir_ver}, (caps["schema_versions"], hir_ver)
    code = run(PLUGIN, "emit", data=hir).stdout
    script = root / "program.py"
    script.write_text(code)
    assert run("python3", script).stdout == "hello\n"
    assert run(FABER, "run", source).stdout == "hello\n"
    assert run(PLUGIN, "build", data=hir).stdout == code
    scalar = root / "scalar.fab"
    scalar.write_text("fn twice(signed n) → signed { return n * 2 }\nmain { let signed x ← twice(21) }\n")
    scalar_hir = run(FABER, "emit", "--target", "hir", scalar).stdout
    scalar_script = root / "scalar.py"
    scalar_script.write_text(run(PLUGIN, "emit", data=scalar_hir).stdout)
    check = "import runpy,sys; m=runpy.run_path(sys.argv[1]); assert m['fab_4096'](21)==42"
    run("python3", "-c", check, scalar_script)
    refuse(hir.replace(f"(header {hir_ver} ", "(header 999 ", 1))
    refuse(hir.replace(f"(header {hir_ver} {hir_shape})", "(header 169 8636301201451487047)", 1))
    refuse(hir + hir)
    refuse(hir.replace("+++ sexp hir sha256:", "+++ sexp hir sha256:bad", 1))
    refuse("+++ sexp hir\n(artifact)")
    # Primitive float locals now execute. Keep the negative check on a valid
    # program using a provider outside the supported surface.
    floating = root / "floating.fab"
    floating.write_text('main { let float x ← 1.5 }\n')
    floating_doc = run(FABER, "emit", "--target", "hir", floating).stdout
    script.write_text(run(PLUGIN, "emit", data=floating_doc).stdout)
    assert not run("python3", script).stdout
    unsupported = root / "unsupported.fab"
    unsupported.write_text('import from "norma:fs"\nmain { let _ lines ← fs.read_lines("/tmp/missing") }\n')
    refuse(run(FABER, "emit", "--target", "hir", unsupported).stdout)

    power = root / "power.fab"
    power.write_text('import from "norma:console"\nmain { console.out ⇇ "§"(3.power(4)) }\n')
    power_doc = run(FABER, "emit", "--target", "hir", power).stdout
    script.write_text(run(PLUGIN, "emit", data=power_doc).stdout)
    assert run("python3", script).stdout == "81"

    gap_src = root / "gap.fab"
    gap_src.write_text('import from "norma:time"\nmain { let _ t ← time.now() }\n')
    request = run(FABER, "emit", "--target", "hir", gap_src).stdout
    gap = run(PLUGIN, "emit", data=request, status=2)
    assert not gap.stdout and json.loads(gap.stderr)["category"] == "not_yet"

    # Use real producer output for both executable and malformed-wire checks.
    def mutate(doc, old, new, expect=None):
        assert old in doc
        changed = doc.replace(old, new, 1)
        prefix, section = changed.split("+++ sexp hir sha256:", 1)
        _, body = section.split("\n", 1)
        digest = hashlib.sha256(body.encode()).hexdigest()
        refuse(f"{prefix}+++ sexp hir sha256:{digest}\n{body}", expect=expect)

    refuse(scalar_hir.replace("(int 21)", "(int 22)", 1), expect="digest mismatch")
    mutate(scalar_hir, f"(header {hir_ver} ", "(header 999 ", expect="unsupported HIR schema")
    mutate(scalar_hir, f"(header {hir_ver} {hir_shape})", "(header 169 8636301201451487047)", expect="unsupported HIR schema")
    mutate(scalar_hir, f"(header {hir_ver} {hir_shape})", f"(header {hir_ver} 8636301201451487047)", expect="unsupported HIR shape")
    mutate(scalar_hir, f"(header {hir_ver} {hir_shape})", f"(header {hir_ver} 0)", expect="unsupported HIR shape")
    for bad in ("(def user 995904)", "(def hir-synthetic 1073741824)", "(def builtin 0)"):
        mutate(scalar_hir, "(path (def hir-synthetic 0))", f"(path {bad})", expect="definition offset outside band")
    mutate(scalar_hir, "(path (def hir-synthetic 0))", "(path (def hir-synthetic 99))", expect="unresolved definition")
    mutate(scalar_hir, "(primitive decimal)", "(primitive decimal)\n      (space (def user 0))", expect="unsupported space type")
    mutate(scalar_hir, "(primitive decimal)", "(primitive decimal)\n      (point (named (def user 0)))", expect="unsupported space type")
    space_item = '(item 99 (def user 99) (annotations) (space "Grid" (type-params) #nil (axes (axis (def user 100) "x" 1 (expression 0 (span 0 0) 1 (literal (int 1))) (annotations) 0 (span 0 0))) (axis-lookup (entry "x" (def user 100))) (constraints) (methods) (method-lookup)) (span 0 0))'
    mutate(scalar_hir, "(\n    module\n    (\n      items", f"(\n    module\n    (\n      items\n      {space_item}", expect="unsupported module item")
    loop_src = root / "loop.fab"
    loop_src.write_text("main { for ∞ { break } }\n")
    loop_hir = run(FABER, "emit", "--target", "hir", loop_src).stdout
    mutate(loop_hir, "(break)", '(break (target (coords (coord (def hir-synthetic 3) "i")) (lane 12)))', expect="unsupported targeted break")
    cont_src = root / "cont.fab"
    cont_src.write_text("main { for ∞ { continue } }\n")
    cont_hir = run(FABER, "emit", "--target", "hir", cont_src).stdout
    mutate(cont_hir, "(continue)", '(continue (target (coords (coord (def hir-synthetic 3) "i")) (sequential 57 0)))', expect="unsupported targeted continue")

    def execute(name, body, stdin=b"", status=0):
        src = root / (name + ".fab")
        src.write_text('import from "norma:console"\n' + body)
        doc = run(FABER, "emit", "--target", "hir", src).stdout
        wire = root / (name + ".hir")
        wire.write_text(doc)
        program = root / (name + ".py")
        program.write_text(run(PLUGIN, "build", wire).stdout)
        result = subprocess.run(["python3", program], input=stdin, capture_output=True, timeout=10)
        assert result.returncode == status, (name, result)
        return result.stdout, result.stderr

    # Exercise real HIR lowerings and compare observable output with clif-jit.
    def parity(name, body, expected, hir_tags):
        generated = execute(name, body)
        src = root / (name + ".fab")
        hir = run(FABER, "emit", "--target", "hir", src).stdout
        for tag in hir_tags:
            assert tag in hir, (name, tag)
        reference = run(FABER, "run", src)
        assert generated == (reference.stdout.encode(), b"") == (expected, b"")

    # This corpus scan has block expressions inside its scan term bodies.
    scan_case = (ROOT.parents[1] / "corpus/behavior/scan/inclusive-exclusive-and-descending-sum-scans-keep-source-order/main.fab")
    # Keep the Latin locale metadata used by this case.
    scan_source = scan_case.read_text().split("+++ text stdout")[0]
    scan_src = root / "scan_parity.fab"
    scan_src.write_text(scan_source)
    scan_hir = run(FABER, "emit", "--target", "hir", scan_src).stdout
    assert "block-expr" in scan_hir and "scan" in scan_hir
    scan_py = root / "scan_parity.py"
    scan_py.write_text(run(PLUGIN, "emit", data=scan_hir).stdout)
    scan_output = "[1.0, 3.0, 6.0, 10.0]\n[0.0, 1.0, 3.0, 6.0]\n[10.0, 9.0, 7.0, 4.0]\n[9.0, 7.0, 4.0, 0.0]\n"
    assert run("python3", scan_py).stdout == run(FABER, "run", scan_src).stdout == scan_output

    parity("indexed_parity", r'''

@ radix { lane = "air" }
fn gather_signed(tf32[2, 3] x, tensor<i32, [2]> ids) → tf32[2, 2] {
    return x.gather(axis 1, ids)
}
@ radix { lane = "air" }
fn overwrite(tf32[2, 3] x, tensor<i32, [2]> ids, tf32[2, 2] updates) → tf32[2, 3] {
    return x.scatter(axis 1, ids, updates)
}
main {
    let tf32[2, 3] x ← [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]] ↦ tensor<f32, [2, 3]>
    let tensor<i32, [2]> ids ← [1, 1] ↦ tensor<i32, [2]>
    let tf32[2, 2] updates ← [[2.0, 3.0], [4.0, 5.0]] ↦ tensor<f32, [2, 2]>
    let tf32[2, 2] a ← gather_signed(x, ids)
    let tf32[2, 3] b ← overwrite(x, ids, updates)
    console.out ⇇ "§ §\n"(a[[1, 1]], b[[0, 1]])
}
''', b"50.0 3.0\n", ("gather", "scatter"))

    parity("cross_entropy_parity", r'''
@ public
kernel loss(tf32[2, 3] logits, tensor<i32, [2]> ids) → f32 {
    return logits.cross_entropy(ids)
}
main {
    let tf32[2, 3] logits ← [[1000.0, 1000.0, -1000.0], [1000.0, -1000.0, 1000.0]] ↦ tensor<f32, [2, 3]>
    let tensor<i32, [2]> ids ← [0, 1] ↦ tensor<i32, [2]>
    if (loss(logits, ids) - 1000.693147).abs() ≺ 0.0002 then console.out ⇇ "ok\n"
}
''', b"ok\n", ("cross_entropy",))

    assert execute("decimal_sqrt", r'''
main {
    let d64 two ← 2
    let d64 tiny ← 0.00000003
    let bool sixth_matches ← (tiny * tiny * tiny * tiny * tiny * tiny).sqrt() ≡ tiny * tiny * tiny
    let d64 two_e8 ← 0.00000002
    let d64 stored ← (two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8).sqrt()
    console.out ⇇ "§\n"(two.sqrt())
    console.out ⇇ "§\n"(sixth_matches)
    console.out ⇇ "§\n"(√ (two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8 * two_e8))
    console.out ⇇ "§\n"(stored)
}
''') == (b"1.41421356\ntrue\n"
        b"0.0000000000000000000000000000000000000000004525483399593904156165403917471033851422950001\n0\n", b"")

    assert execute("branches", r'''
fn label(signed n) → string {
    if n ≺ 0 { return "low" }
    elif n ≡ 0 { return "middle" }
    else { return "high" }
}
main {
    if true { console.out ⇇ label(0) }
    console.err ⇇ label(2)
    let string text ← "αβ😀"
    console.out ⇇ "§\n"(text[2])
}
''') == ("middle😀\n".encode(), b"high")

    assert execute("bool_comparisons", r'''
main {
    let signed n ← 2
    let bool at_most ← n ≼ 2
    let bool at_least ← n ≽ 2
    let bool below ← n ≼ 1
    let bool above ← n ≽ 3
    let bool either ← below or at_least
    let bool neither ← below or above
    console.out ⇇ "§ § § § § §\n"(at_most, at_least, below, above, either, neither)
}
''') == (b"true true false false true false\n", b"")

    assert execute("stream", r'''
main {
    mut signed total ← 0
    for ∞ {
        let string ∪ none line ← console.read_line()
        if line ≡ null { break }
        total ← total + 1
    }
    console.out ⇇ "read § lines\n"(total)
}
''', b"one\n\nlast") == (b"read 3 lines\n", b"")

    assert execute("store", r'''
main {
    let signed large ← 9223372036854775807
    console.out ⇇ "§\n"(large + 1 - 1)
    let signed limit ← large + 1
    console.out ⇇ "§"(limit)
}
''', status=70) == (
        b"9223372036854775807\n",
        b"error: 9223372036854775808 does not fit in `i64` (declaration of `limit`) (integer overflow)\n",
    )

    # Exercise _Shifted directly against the emitted runtime (large runtime
    # shift counts infer `inf`, which the compiler gates out of --target python).
    shift_check = r'''
import io, operator, runpy, sys
from contextlib import redirect_stderr
m = runpy.run_path(sys.argv[1])
_shift, _store, _divide = m["_shift"], m["_store"], m["_divide"]
assert _shift(_shift(1, 1025, True), 1025, False) == 1
assert _shift(_shift(-3, 1025, True), 1025, False) == -3
huge = 1_000_000_000
assert _shift(_shift(1, huge, True), huge, False) == 1
assert _shift(_shift(1, huge, True), huge + 1, False) == 0
assert _shift(_shift(-1, huge, True), huge + 5, False) == -1
assert _shift(_shift(1, 1025, True), 1, False) == (1 << 1024)
assert _store(_shift(1, huge, True), "u64", "modular-word", "") == 0
assert _store(_shift(-3, huge, True), "i64", "modular-word", "") == 0
assert _store(_shift(1, huge, True), "i64", "saturating-word", "") == (1 << 63) - 1
assert _store(_shift(-1, huge, True), "i64", "saturating-word", "") == -(1 << 63)
assert _store(_shift(-1, huge, True), "u64", "saturating-word", "") == 0
assert _store(_shift(-1, 63, True), "i64", "checked", " (declaration of `min`)") == -(1 << 63)
assert _shift(_shift(1, 1025, True) * 3, 1025, False) == 3
assert _shift(_shift(1, 1025, True) * _shift(2, 1000, True), 2025, False) == 2
assert _shift(1, 1025, True) * 0 == 0
assert _shift(1, 1025, True) == (1 << 1025)
assert _shift(1, 1025, True) != (1 << 1025) + 1
assert _shift(1, 1025, True) < (1 << 1025) + 1
assert not (_shift(1, 1025, True) < (1 << 1025))
assert _shift(-1, 1025, True) == -(1 << 1025)
assert _shift(-1, 1025, True) < -(1 << 1025) + 1
assert not (_shift(-1, 1025, True) < -(1 << 1025) - 1)
assert _shift(1, 1025, True) == _shift(2, 1024, True)
assert _shift(1, 1025, True) < _shift(3, 1024, True)
assert _shift(-1, 1026, True) < _shift(-2, 1024, True)
assert _shift(1, 65537, True) - _shift(1, 65537, True) == 0
assert _shift(1, huge, True) - _shift(1, huge, True) == 0
assert _shift(1, 65537, True) + _shift(-1, 65537, True) == 0
assert _shift(2, 100000, True) - _shift(1, 100001, True) == 0
assert _shift(_shift(3, 100000, True) - _shift(1, 100000, True), 100000, False) == 2
assert _shift(1, 65537, True) + 0 == _shift(1, 65537, True)
assert 0 + _shift(1, 65537, True) == _shift(1, 65537, True)
assert _shift(1, 65537, True) - 0 == _shift(1, 65537, True)
assert 0 - _shift(1, 65537, True) == _shift(-1, 65537, True)
assert _shift(_shift(1, 65537, True) + 1, 65537, False) == 1
assert _shift(_shift(1, 65537, True) - 1, 65537, False) == 0
assert _shift(_shift(-1, 65537, True) - 1, 65537, False) == -2
assert _shift(_shift(-1, 65537, True) + 1, 65537, False) == -1
assert _shift(_shift(3, 65536, True) - 1, 65537, False) == 1
assert _shift(_shift(2, 65536, True) - 1, 65537, False) == 0
assert (_shift(1, 65537, True) + 1) - _shift(1, 65537, True) == 1
assert _store(_shift(1, huge, True) + 7, "u64", "modular-word", "") == 7
assert _store(_shift(1, huge, True) - 1, "u64", "modular-word", "") == (1 << 64) - 1
assert _store(_shift(1, huge, True) - 1, "i64", "modular-word", "") == -1
assert _divide(_shift(1, huge, True) + 7, 16, operator.mod) == 7
assert _divide(_shift(1, huge, True) - 1, 16, operator.mod) == 15
assert _shift(_divide(_shift(1, 1025, True), 2, operator.floordiv), 1024, False) == 1
assert _divide(_shift(1, 1025, True), 1 << 1025, operator.floordiv) == 1
assert _divide(_shift(1, 1025, True), 2, operator.mod) == 0
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store(_shift(1, huge, True), "i64", "checked", " (declaration of `overflowed`)")
    raise AssertionError("expected checked overflow trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert "does not fit in `i64` (declaration of `overflowed`)" in buf.getvalue(), buf.getvalue()
assert "OverflowError" not in buf.getvalue()
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store(_shift(-1, huge, True), "u64", "checked", " (declaration of `neg`)")
    raise AssertionError("expected negative unsigned trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert "negative value cannot be stored in an unsigned slot" in buf.getvalue(), buf.getvalue()
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _divide(_shift(1, huge, True), 0, operator.floordiv)
    raise AssertionError("expected divide-by-zero trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert "ERR032" in buf.getvalue(), buf.getvalue()
'''
    run("python3", "-c", shift_check, scalar_script)

    runtime_check = r'''
import copy, math, runpy, sys
from decimal import Decimal
m = runpy.run_path(sys.argv[1])
_Object, _CLASS_DEFAULTS = m["_Object"], m["_CLASS_DEFAULTS"]
_METHODS = m["_METHODS"]
_Failure, _recover, _tensor = m["_Failure"], m["_recover"], m["_tensor"]
_lockstep, _range_len = m["_lockstep"], m["_range_len"]
_order, _show, _equal = m["_order"], m["_show"], m["_equal"]
_cell, _expand, _Byte, _Bits = m["_cell"], m["_expand"], m["_Byte"], m["_Bits"]
_f32, _get, _filled = m["_f32"], m["_get"], m["_filled"]

calls = 0
def _foo_defaults():
    global calls
    calls += 1
    return {"x": [1, 2], "y": 9}

_CLASS_DEFAULTS["k"] = _foo_defaults
obj = _Object("k", {"x": [3, 4]}, "Foo", False)
assert calls == 1
assert obj["x"] == [3, 4] and obj["y"] == 9
assert obj.kind == "k" and obj.name == "Foo" and obj.variant is False
obj_copy = copy.deepcopy(obj)
assert calls == 1
assert obj_copy.kind == "k" and obj_copy.name == "Foo" and obj_copy.variant is False
obj_copy["x"].append(5)
assert obj["x"] == [3, 4] and obj_copy["x"] == [3, 4, 5]

var = _Object("k", {"v": 3}, "Bar", True)
assert calls == 1
var_copy = copy.deepcopy(var)
assert var_copy.kind == "k" and var_copy.name == "Bar" and var_copy.variant is True
assert dict(var_copy) == {"v": 3} and _equal(var, var_copy)
assert "x" not in var_copy

assert _range_len(range(-(1 << 63), 1 << 63, 2)) == (1 << 63)
assert _range_len(range(0, 1 << 63, 1)) == (1 << 63)
assert _range_len(range((1 << 63) - 1, -(1 << 63) - 1, -2)) == (1 << 63)
assert _range_len(range(0, 0, 1)) == 0
pair = next(_lockstep(range(-(1 << 63), 1 << 63, 2), range(0, 1 << 63, 1)))
assert pair == (-(1 << 63), 0)

vals = [1.0, math.nan, math.inf, -math.inf, 0.0, -0.0, -math.nan]
ordered = sorted(vals, key=_order)
assert math.isnan(ordered[0]) and math.copysign(1.0, ordered[0]) < 0
assert ordered[1] == -math.inf
assert ordered[2] == 0.0 and math.copysign(1.0, ordered[2]) < 0
assert ordered[3] == 0.0 and math.copysign(1.0, ordered[3]) > 0
assert ordered[4] == 1.0
assert ordered[5] == math.inf
assert math.isnan(ordered[6]) and math.copysign(1.0, ordered[6]) > 0

words = ("true", "false", "none", "tuple")
assert _show({}, words) == "{}"
assert _show({"a": Decimal("0.25"), "b": Decimal("2.0")}, words) == '{"a": 0.25, "b": 2}'
assert _show({Decimal("1.5")}, words) == "[1.5]"
assert _show(set(), words) == "[]"
assert _equal({1, 2}, {2, 1})
assert not _equal({1, 2}, {1, 3})
assert _equal({"a": [1, 2]}, {"a": [1, 2]})

assert _cell(200, "u8") == 200
assert _cell(260, "modular-word:u8") == 4
assert _cell(-5, "saturating-word:u8") == 0
assert isinstance(_cell(7, "b8"), _Byte)
assert _expand({}, [2], "d64") == [Decimal(0), Decimal(0)]
assert _expand({}, [2], "string") == ["", ""]
vector = "vector:4:f32"
matrix = "matrix:2:3:f32"
assert _get(_expand({}, [2], vector), [2], [1]) == [_f32(0)] * 4
assert _expand({}, [1], matrix) == [[[_f32(0)] * 3 for _ in range(2)]]
for kind, value in [(vector, [1.1] * 4), (matrix, [[1.1] * 3 for _ in range(2)])]:
    cell = _cell(value, kind)
    lane = cell[0] if kind == vector else cell[0][0]
    assert lane == _f32(1.1) and lane != 1.1
    filled = _filled(value, [2], [2], kind)
    value[0] = None
    if kind == vector:
        filled[0][0] = 7
    else:
        filled[0][0][0] = 7
    assert filled[1] == cell
zeros = _expand({}, [2], matrix)
zeros[0][0][0] = 7
assert zeros[1][0][0] == _f32(0)

assert isinstance(_METHODS, dict)
assert _tensor([1, 2, 3, 4], [2, 2]) == [1, 2, 3, 4]
try:
    _tensor([1, 2, 3], [4])
    raise AssertionError("expected _Failure on tensor count mismatch")
except _Failure as exc:
    assert str(exc) == "tensor conversion expected 4 elements, got 3"
    assert exc.exit_code == 65
    assert exc.error_code is None
assert _recover(lambda: _tensor([1, 2, 3], [4]), lambda: [0, 0, 0, 0]) == [0, 0, 0, 0]

assert _Object("f", {"from": "textus", "to": "numerus"}, "ConversioFault.Failed", True)["nuntius"] == "text to integer conversion failed"
assert _Object("f", {}, "IndexFault.NegativeIndex", True)["nuntius"] == "expected non-negative integer index"
assert _Object("f", {}, "IndexFault.ListWindowOutOfBounds", True)["nuntius"] == "list window out of bounds"
assert _Object("f", {}, "IndexFault.TextWindowOutOfBounds", True)["nuntius"] == "text window out of bounds"
assert _Object("f", {"nuntius": "custom"}, "IndexFault.NegativeIndex", True)["nuntius"] == "custom"

assert str(_Bits(0xff, 8)) == "0xff"
assert str(_Bits(0x201, 16)) == "0x0201"
assert str(_Bits(0xdeadbeef, 32)) == "0xdeadbeef"
assert str(_Bits(1, 64)) == "0x0000000000000001"
assert _Bits(0x1ff, 8) == 0xff
assert isinstance(_cell(0x201, "b16"), _Bits)
assert str(_cell(0x201, "b16")) == "0x0201"
assert _expand({}, [2], "b16") == [_Bits(0, 16), _Bits(0, 16)]
assert str(_expand({}, [1], "b64")[0]) == "0x0000000000000000"
assert _show(_Bits(0x201, 16), words) == "0x0201"
assert _show(_Bits(1, 64), words) == "0x0000000000000001"
assert copy.deepcopy(_Bits(0x201, 16)) == _Bits(0x201, 16)
assert str(copy.deepcopy(_Bits(0x201, 16))) == "0x0201"
assert {_Bits(0x1ff, 8): "ok"}[_Bits(0xff, 8)] == "ok"
assert _Bits(0x1ff, 8) in {_Bits(0xff, 8)}

creo_calls = 0
def _creo_hook(self):
    global creo_calls
    creo_calls += 1
    self["diameter"] = self["radius"] * 2

_CLASS_DEFAULTS["circ"] = lambda: {"radius": 1, "diameter": 0}
_METHODS[("circ", "creo")] = _creo_hook
circ = _Object("circ", {"radius": 5}, "Circulus", False)
assert creo_calls == 1 and circ["radius"] == 5 and circ["diameter"] == 10
circ_copy = copy.deepcopy(circ)
assert creo_calls == 1 and circ_copy["radius"] == 5 and circ_copy["diameter"] == 10
circ_var = _Object("circ", {"radius": 5}, "Circulus.Variant", True)
assert creo_calls == 1 and circ_var["radius"] == 5 and "diameter" not in circ_var

k1 = _Object("key", {"name": "a", "tags": ["x", "y"]}, "Key", False)
k2 = _Object("key", {"tags": ["x", "y"], "name": "a"}, "Key", False)
k3 = _Object("key", {"name": "b", "tags": ["x", "y"]}, "Key", False)
assert k1 == k2 and hash(k1) == hash(k2)
assert {k1: 42}[k2] == 42
assert k2 in {k1} and k3 not in {k1}
b_true = _Object("flag", {"v": True}, "Flag", False)
b_one = _Object("flag", {"v": 1}, "Flag", False)
assert b_true != b_one
assert len({b_true: "bool", b_one: "int"}) == 2
nested = _Object("nest", {"m": {"a": {1, 2}}, "o": k1}, "Nest", False)
nested2 = _Object("nest", {"o": k2, "m": {"a": {2, 1}}}, "Nest", False)
assert nested == nested2 and hash(nested) == hash(nested2)
'''
    run("python3", "-c", runtime_check, scalar_script)

    wave7_check = r'''
import io, math, runpy, struct, sys
from contextlib import redirect_stderr
m = runpy.run_path(sys.argv[1])
_store_ranged = m["_store_ranged"]
_shift, _recover, _Failure = m["_shift"], m["_recover"], m["_Failure"]
_cell, _expand = m["_cell"], m["_expand"]
_f16, _f16_to_bits, _bits_to_f16 = m["_f16"], m["_f16_to_bits"], m["_bits_to_f16"]
_bf16, _bf16_to_bits, _bits_to_bf16 = m["_bf16"], m["_bf16_to_bits"], m["_bits_to_bf16"]

# _store_ranged: trapping, saturating, wrapping, u64 endpoints, and _Shifted
assert _store_ranged(2, "i32", "trapping", -2, 2, " (declaration of `a`)") == 2
assert _store_ranged(-2, "i32", "trapping", -2, 2, " (declaration of `a`)") == -2
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store_ranged(3, "i32", "trapping", -2, 2, " (declaration of `boom`)")
    raise AssertionError("expected trapping ranged-int trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: 3 does not fit in `trapping<i32, -2‥3>` (declaration of `boom`) (integer overflow)\n", buf.getvalue()

# The same formatting applies to ordinary, shifted, witness and collection stores.
def trapped(fn):
    buf = io.StringIO()
    try:
        with redirect_stderr(buf):
            fn()
        raise AssertionError("expected trap")
    except SystemExit as exc:
        assert exc.code == 70, exc.code
    return buf.getvalue()

note = " (a negative value cannot be stored in an unsigned slot)"
for context in (" (declaration of `x`)", " (assignment to `x`)", " (collection element)"):
    suffix = note + " (integer overflow)" if context.startswith(" (declaration of ") else " (integer overflow)" + note
    expected = "error: -1 does not fit in `trapping<u8, 0‥11>`" + context + suffix + "\n"
    assert trapped(lambda: _store_ranged(-1, "u8", "trapping", 0, 10, context)) == expected
    assert trapped(lambda: _store_ranged(_shift(-1, 1025, True), "u8", "trapping", 0, 10, context)).endswith(context + suffix + "\n")
assert trapped(lambda: _cell(-1, "ranged:trapping:u8:0:10")) == (
    "error: -1 does not fit in `trapping<u8, 0‥11>` (collection element) (integer overflow)" + note + "\n")
_store_witness_ranged = m["_store_witness_ranged"]
assert trapped(lambda: _store_witness_ranged(-1, "u8", "trapping", 300, 400, " (declaration of `x`)")) == (
    "error: -1 does not fit in `trapping<u8, witness range>` (declaration of `x`)" + note + " (integer overflow)\n")

u64_max = (1 << 64) - 1
u64_hi = 1 << 63
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store_ranged(u64_hi - 1, "u64", "trapping", u64_hi, u64_max, " (declaration of `value`)")
    raise AssertionError("expected u64 ranged-int trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert "does not fit in `trapping<u64, 9223372036854775808‥18446744073709551616>`" in buf.getvalue(), buf.getvalue()
assert _recover(lambda: _store_ranged(5, "u8", "trapping", 1, 4, ""), lambda: 42) == 42

assert _store_ranged(-5, "i16", "saturating", -2, 2, "") == -2
assert _store_ranged(99, "i16", "saturating", -2, 2, "") == 2
assert _store_ranged(0, "i16", "saturating", -2, 2, "") == 0
assert _store_ranged(_shift(1, 2000, True), "u64", "saturating", 10, u64_max, "") == u64_max
assert _store_ranged(_shift(-1, 2000, True), "i64", "saturating", -10, 10, "") == -10

assert _store_ranged(6, "i32", "wrapping", -2, 2, "") == 1
assert _store_ranged(-1, "u64", "wrapping", 0, u64_max, "") == u64_max
assert _store_ranged(0, "u64", "wrapping", u64_max, u64_max, "") == u64_max
assert _store_ranged(-1, "u64", "wrapping", 1, u64_max, "") == u64_max - 1
assert _store_ranged(_shift(1, 2000, True), "u64", "wrapping", 0, u64_max, "") == 0
assert _store_ranged(_shift(1, 2000, True) + 3, "u8", "wrapping", 0, 15, "") == 3
assert _store_ranged(_shift(1, 1025, True), "u8", "wrapping", 1, 3, "") == 1 + (((1 << 1025) - 1) % 3)

# _cell and _expand for non-native ints, ranged-int, narrow floats, and option
assert _cell(20, "i12") == 20
assert _cell(63, "u6") == 63
assert _cell(70, "modular-word:u6") == 6
assert _cell(-100, "saturating-word:i4") == -8
assert _cell(3, "ranged:trapping:u8:1:5") == 3
assert _cell(9, "ranged:saturating:i8:-2:2") == 2
assert _cell(0, "ranged:wrapping:u64:18446744073709551615:18446744073709551615") == u64_max
assert _expand({}, [2], "ranged:trapping:u8:3:5") == [3, 3]
assert _expand({}, [2], "ranged:trapping:i8:-5:-1") == [-1, -1]
assert _expand({}, [2], "ranged:trapping:i8:-2:2") == [0, 0]
assert _expand({}, [2], "option") == [None, None]
assert _expand({}, [2], "f16") == [_f16(0.0), _f16(0.0)]
assert _expand({}, [2], "bf16") == [_bf16(0.0), _bf16(0.0)]

# _f16 IEEE 754 binary16 round-to-nearest-even and bitcasts
assert _f16_to_bits(0.0) == 0x0000
assert _f16_to_bits(-0.0) == 0x8000
assert _f16_to_bits(1.0) == 0x3c00
assert _f16_to_bits(1.5) == 0x3e00
assert _f16_to_bits(65504.0) == 0x7bff
assert _f16_to_bits(65520.0) == 0x7c00
assert _f16_to_bits(-65520.0) == 0xfc00
assert math.isnan(_bits_to_f16(0x7e00))
assert math.isinf(_bits_to_f16(0x7c00)) and _bits_to_f16(0x7c00) > 0
assert math.isinf(_bits_to_f16(0xfc00)) and _bits_to_f16(0xfc00) < 0
assert _f16_to_bits(2.0 ** -24) == 0x0001
assert _f16_to_bits(2049.0) == _f16_to_bits(2048.0)
assert _f16_to_bits(2051.0) == _f16_to_bits(2052.0)
assert _f16(1.0) == 1.0 and -_f16(1.5) == -1.5

# _bf16 IEEE 754 bfloat16 round-to-nearest-even and bitcasts (no f32 double rounding)
assert _bf16_to_bits(0.0) == 0x0000
assert _bf16_to_bits(-0.0) == 0x8000
assert _bf16_to_bits(1.0) == 0x3f80
assert _bf16_to_bits(1.5) == 0x3fc0
assert _bf16_to_bits(math.inf) == 0x7f80
assert _bf16_to_bits(-math.inf) == 0xff80
assert math.isnan(_bits_to_bf16(_bf16_to_bits(math.nan)))
assert _bf16_to_bits(1.0 + 2.0 ** -8) == 0x3f80
assert _bf16_to_bits(1.0 + 2.0 ** -8 + 2.0 ** -30) == 0x3f81
assert _bf16_to_bits(1.0 + 2.0 ** -7 + 2.0 ** -8) == 0x3f82
assert _bf16_to_bits(2.0 ** -133) == 0x0001
assert _bf16_to_bits(1e39) == 0x7f80
assert _bf16_to_bits(-1e39) == 0xff80
assert _bits_to_bf16(0x3f80) == 1.0 and -_bf16(1.5) == -1.5

# Wave 8: rank-0 _expand, _F16/_BF16 _show formatting, and _store_ranged parity
_show, _f32 = m["_show"], m["_f32"]
words = ("true", "false", "none", "tuple")
assert _expand({}, [], "f32") == [_f32(0.0)]
assert _show(_f16(0.1), words) == "0.099975586"
assert _show(_f16(1.5), words) == "1.5"
assert _show(_f16(0.0), words) == "0.0"
assert _show(_f16(65504.0), words) == "65504.0"
assert _show(_f16(1.0 / 3.0), words) == "0.33325195"
assert _show(_f16(-0.0), words) == "-0.0"
assert _show(_bf16(0.1), words) == "0.100097656"
assert _show(_bf16(1.5), words) == "1.5"
assert _show(_bf16(1.0 / 3.0), words) == "0.33398438"

buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store_ranged(3, "i32", "trapping", -2, 2, " (declaration of `boom`) was inferred from `int`")
    raise AssertionError("expected inferred trapping ranged-int trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: 3 does not fit in `trapping<i32, -2‥3>` (declaration of `boom`) was inferred as `trapping<i32, -2‥3>` from `int` (integer overflow)\n", buf.getvalue()
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store_ranged(_shift(1, 2000, True), "u64", "trapping", 0, u64_max, " (declaration of `w`) was inferred from `inf`")
    raise AssertionError("expected inferred shifted trapping ranged-int trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert "does not fit in `trapping<u64, 0‥18446744073709551616>` (declaration of `w`) was inferred as `trapping<u64, 0‥18446744073709551616>` from `inf` (integer overflow)" in buf.getvalue(), buf.getvalue()
'''
    run("python3", "-c", wave7_check, scalar_script)

    wave9_check = r'''
import io, runpy, sys
from contextlib import redirect_stderr, redirect_stdout
m = runpy.run_path(sys.argv[1])
_store, _show, _Byte, _expand, _cli_ext = m["_store"], m["_show"], m["_Byte"], m["_expand"], m["_cli_ext"]
words = ("true", "false", "none", "tuple")

# _store coerces _Byte to plain int so integer slots format in decimal.
stored = _store(_Byte(65), "u8", "checked", "")
assert type(stored) is int and stored == 65
assert _show(stored, words) == "65"
assert _show(_Byte(65), words) == "0x41"
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store(_Byte(200), "i8", "checked", " (declaration of `x`)")
    raise AssertionError("expected _Byte overflow trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: 200 does not fit in `i8` (declaration of `x`) (integer overflow)\n", buf.getvalue()

# _expand default for generic float tensor elements.
assert _expand({}, [2], "float") == [0.0, 0.0]

# _show formatting for Python complex numbers.
assert _show(complex(0.0, 2.0), words) == "0.0 + 2.0i"
assert _show(complex(1.5, -2.5), words) == "1.5 - 2.5i"
assert _show(complex(-2.0, 1.0), words) == "-2.0 + 1.0i"
assert _show(complex(0.0, 0.0), words) == "0.0 + 0.0i"
assert _show(complex(0.0, -0.0), words) == "0.0 - 0.0i"

# _cli_ext text-list rest operand parsing and help output.
orig_argv = sys.argv
try:
    sys.argv = ["tool", "--payload", "hé", "raw", "x", "y"]
    parsed = _cli_ext(
        "tool", None, None, [],
        [("payload", None, "payload", None, "bytes", False, None)],
        [("data", None, "bytes", False, False, None),
         ("names", "Who to greet", "text-list", True, False, None)],
        [],
    )
    assert [int(b) for b in parsed["payload"]] == list("hé".encode("utf-8"))
    assert [int(b) for b in parsed["data"]] == list(b"raw")
    assert parsed["names"] == ["x", "y"]

    sys.argv = ["tool", "-h"]
    out = io.StringIO()
    try:
        with redirect_stdout(out):
            _cli_ext(
                "tool", None, "Demo", [], [],
                [("names", "Who to greet", "text-list", True, False, None)],
                [],
            )
        raise AssertionError("expected help SystemExit(0)")
    except SystemExit as exc:
        assert exc.code == 0, exc.code
    assert "Usage: tool [names...]\n" in out.getvalue(), out.getvalue()
    assert "  names...                Who to greet\n" in out.getvalue(), out.getvalue()
finally:
    sys.argv = orig_argv
'''
    run("python3", "-c", wave9_check, scalar_script)

    wave10_check = r'''
import copy, io, runpy, sys
from contextlib import redirect_stderr
m = runpy.run_path(sys.argv[1])
_store, _store_inf, _store_ranged = m["_store"], m["_store_inf"], m["_store_ranged"]
_Byte, _shift, _put, _filled = m["_Byte"], m["_shift"], m["_put"], m["_filled"]

# _store_inf keeps arbitrary-precision integers and coerces _Byte/_Shifted.
assert _store_inf(1 << 200) == (1 << 200)
assert type(_store_inf(_Byte(65))) is int and _store_inf(_Byte(65)) == 65
assert _store_inf(_shift(1, 1025, True)) == (1 << 1025)

# _store_ranged coerces _Byte before checking bounds.
stored_r = _store_ranged(_Byte(5), "u8", "trapping", 1, 10, "")
assert type(stored_r) is int and stored_r == 5
assert _store_ranged(_Byte(20), "u8", "saturating", 1, 10, "") == 10

# _store places negative-unsigned detail before (integer overflow) on declarations
# and after (integer overflow) on assignments/non-declarations.
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store(-1, "u64", "checked", " (declaration of `result`)")
    raise AssertionError("expected negative unsigned declaration trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: -1 does not fit in `u64` (declaration of `result`) (a negative value cannot be stored in an unsigned slot) (integer overflow)\n", buf.getvalue()

buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store(-1, "u8", "checked", " (assignment to `x`)")
    raise AssertionError("expected negative unsigned assignment trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: -1 does not fit in `u8` (assignment to `x`) (integer overflow) (a negative value cannot be stored in an unsigned slot)\n", buf.getvalue()

buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store(_shift(-1, 100000, True), "u64", "checked", " (declaration of `result`)")
    raise AssertionError("expected shifted negative unsigned declaration trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue().endswith(" (declaration of `result`) (a negative value cannot be stored in an unsigned slot) (integer overflow)\n"), buf.getvalue()

buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store(_shift(-1, 100000, True), "u64", "checked", " (assignment to `x`)")
    raise AssertionError("expected shifted negative unsigned assignment trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue().endswith(" (assignment to `x`) (integer overflow) (a negative value cannot be stored in an unsigned slot)\n"), buf.getvalue()

# _put and _filled deepcopy list elements so tensor rows do not alias.
row = [1.0, 2.0]
t = _filled(row, [2], [2], "vector")
row[0] = 99.0
assert t[0] == [1.0, 2.0] and t[1] == [1.0, 2.0]
t[0][1] = 88.0
assert t[1] == [1.0, 2.0]
_put(t, [2], [1], row, "vector")
row[1] = 77.0
assert t[1] == [99.0, 2.0]
'''
    run("python3", "-c", wave10_check, scalar_script)

    wave11_check = r'''
import io, runpy, sys
from contextlib import redirect_stderr
m = runpy.run_path(sys.argv[1])
_store, _store_inf, _store_ranged = m["_store"], m["_store_inf"], m["_store_ranged"]
_shift, _show, _cell, _expand = m["_shift"], m["_show"], m["_cell"], m["_expand"]
_Byte = m["_Byte"]
words = ("true", "false", "none", "tuple")

# Ranged integer slots display bytes and overflow values in decimal.
assert _show(_store_ranged(_Byte(65), "u8", "trapping", 0, 255, ""), words) == "65"
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store_ranged(_Byte(200), "i8", "trapping", -128, 127, " (declaration of `x`)")
    raise AssertionError("expected ranged byte overflow trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: 200 does not fit in `trapping<i8, -128‥128>` (declaration of `x`) (integer overflow)\n", buf.getvalue()

# _show formatting for range values.
assert _show(range(2, 5), words) == "2‥5"
assert _show(range(0, 10, 3), words) == "0‥10 per 3"

# _store_inf and _show trap runaway _Shifted values with exit 70.
for label, call in [
    ("_store_inf", lambda: _store_inf(_shift(1, 2_000_000, True))),
    ("_show", lambda: _show(_shift(1, 2_000_000, True), words)),
]:
    buf = io.StringIO()
    try:
        with redirect_stderr(buf):
            call()
        raise AssertionError(f"expected runaway shift trap in {label}")
    except SystemExit as exc:
        assert exc.code == 70, (label, exc.code)
    assert buf.getvalue() == "error: inf size exhausted in shift\n", (label, buf.getvalue())

# _store_inf / _show materialize non-runaway _Shifted values cleanly.
assert _show(_shift(1, 1025, True), words) == str(1 << 1025)

# Non-native integer width labels in _store and _store_ranged diagnostics.
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store(70, "u6", "checked", " (assignment to `hour`)")
    raise AssertionError("expected u6 overflow trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: 70 does not fit in `unsigned[6]` (assignment to `hour`) (integer overflow)\n", buf.getvalue()

buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store_ranged(11, "u6", "trapping", 0, 10, " (declaration of `bad`)")
    raise AssertionError("expected ranged u6 overflow trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: 11 does not fit in `trapping<unsigned[6], 0‥11>` (declaration of `bad`) (integer overflow)\n", buf.getvalue()

buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store(-2049, "i12", "checked", " (declaration of `x`)")
    raise AssertionError("expected i12 overflow trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: -2049 does not fit in `signed[12]` (declaration of `x`) (integer overflow)\n", buf.getvalue()

# _cell and _expand support complex tensor elements.
assert _expand({}, [2], "complex") == [0j, 0j]
assert _cell(complex(1.5, -2.5), "complex") == complex(1.5, -2.5)
'''
    run("python3", "-c", wave11_check, scalar_script)

    wave12_check = r'''
import io, runpy, sys
from contextlib import redirect_stderr
m = runpy.run_path(sys.argv[1])
_store_inf, _store_ranged = m["_store_inf"], m["_store_ranged"]
_store_witness_ranged = m["_store_witness_ranged"]
_shift, _show, _index, _Byte, _recover = m["_shift"], m["_show"], m["_index"], m["_Byte"], m["_recover"]
words = ("true", "false", "none", "tuple")

# _Shifted._materialize aligns with _store_inf and _show at 1_048_576 bits.
assert _store_inf(_shift(1, 100_000, True)).bit_length() == 100_001
for label, call in [
    ("_materialize", lambda: _shift(1, 1_048_577, True)._materialize()),
    ("_store_inf", lambda: _store_inf(_shift(1, 1_048_577, True))),
    ("_show", lambda: _show(_shift(1, 1_048_577, True), words)),
]:
    buf = io.StringIO()
    try:
        with redirect_stderr(buf):
            call()
        raise AssertionError(f"expected runaway shift trap in {label}")
    except SystemExit as exc:
        assert exc.code == 70, (label, exc.code)
    assert buf.getvalue() == "error: inf size exhausted in shift\n", (label, buf.getvalue())

# _index reports integer index out of range outside signed i64.
for bad in (1 << 64, -(1 << 63) - 1, _shift(1, 64, True)):
    buf = io.StringIO()
    try:
        with redirect_stderr(buf):
            _index([41, 42], bad)
        raise AssertionError(f"expected wide index trap for {bad}")
    except SystemExit as exc:
        assert exc.code == 70, exc.code
    assert buf.getvalue() == "error: integer index out of range\n", buf.getvalue()
for oob in (-1, 2):
    buf = io.StringIO()
    try:
        with redirect_stderr(buf):
            _index([41, 42], oob)
        raise AssertionError(f"expected bounds trap for {oob}")
    except SystemExit as exc:
        assert exc.code == 70, exc.code
    assert buf.getvalue() == "error: array index out of bounds\n", buf.getvalue()

# _store_witness_ranged: clipping to width, policies, empty intersections, _Byte/_Shifted.
assert _store_witness_ranged(3, "i32", "trapping", 0, 5, " (declaration of `ok`)") == 3
assert _store_witness_ranged(_Byte(4), "u8", "trapping", 0, 5, "") == 4
assert _store_witness_ranged(260, "u8", "saturating", 0, 299, "") == 255
assert _store_witness_ranged(260, "u8", "wrapping", 0, 299, "") == 4
assert _store_witness_ranged(8, "u32", "wrapping", 0, 5, "") == 2
assert _store_witness_ranged(_shift(1, 2000, True), "u8", "saturating", 0, 300, "") == 255
assert _store_witness_ranged(_shift(1, 2000, True) + 5, "u8", "wrapping", 0, 299, "") == 5
assert _recover(lambda: _store_witness_ranged(0, "i32", "trapping", 1, 0, ""), lambda: 99) == 99

for args, expected in [
    ((260, "u8", "trapping", 0, 299, " (declaration of `cell`)"),
     "error: 260 does not fit in `trapping<u8, witness range>` (declaration of `cell`) (integer overflow)\n"),
    ((0, "i32", "trapping", 1, 0, " (declaration of `boom`)"),
     "error: 0 does not fit in `trapping<i32, witness range>` (declaration of `boom`) (integer overflow)\n"),
    ((0, "u32", "saturating", 1, 0, " (declaration of `cap`)"),
     "error: 0 does not fit in `saturating<u32, witness range>` (declaration of `cap`)\n"),
    ((0, "u32", "wrapping", 1, 0, " (declaration of `ring`)"),
     "error: 0 does not fit in `wrapping<u32, witness range>` (declaration of `ring`)\n"),
]:
    buf = io.StringIO()
    try:
        with redirect_stderr(buf):
            _store_witness_ranged(*args)
        raise AssertionError(f"expected trap for {args}")
    except SystemExit as exc:
        assert exc.code == 70, exc.code
    assert buf.getvalue() == expected, (args, buf.getvalue(), expected)

# In-bounds witness-ranged-int check preserves inferred-slot message format.
buf = io.StringIO()
try:
    with redirect_stderr(buf):
        _store_witness_ranged(9, "i32", "trapping", 0, 5, " (declaration of `x`) was inferred from `int`")
    raise AssertionError("expected inferred witness trap")
except SystemExit as exc:
    assert exc.code == 70, exc.code
assert buf.getvalue() == "error: 9 does not fit in `trapping<i32, witness range>` (declaration of `x`) was inferred as `trapping<i32, witness range>` from `int` (integer overflow)\n", buf.getvalue()
'''
    run("python3", "-c", wave12_check, scalar_script)

    wave13_check = r'''
import math, runpy, sys
m = runpy.run_path(sys.argv[1])
_float_text, _f32, _shift, _show = m["_float_text"], m["_f32"], m["_shift"], m["_show"]
words = ("true", "false", "none", "tuple")

# Narrow float formatting matches Rust shortest-decimal ROUND_HALF_UP tie-breaking.
assert _float_text(_f32(25.0 / 1024.0), True) == "0.024414063"
assert _float_text(_f32(-25.0 / 1024.0), True) == "-0.024414063"
assert _float_text(_f32(27.0 / 1024.0), True) == "0.026367188"
assert _float_text(_f32(29.0 / 1024.0), True) == "0.028320313"
assert _float_text(_f32(23.0 / 1024.0), True) == "0.022460938"
assert _float_text(_f32(0.0), True) == "0.0"
assert _float_text(_f32(-0.0), True) == "-0.0"
assert _float_text(_f32(1.0 / 3.0), True) == "0.33333334"
assert _float_text(_f32(0.1), True) == "0.1"
assert _float_text(_f32(65504.0), True) == "65504.0"
assert _float_text(math.inf, True) == "inf"
assert _float_text(-math.inf, True) == "-inf"
assert _float_text(math.nan, True) == "NaN"
assert _show(_f32(25.0 / 1024.0), words) == "0.024414063"

# _Shifted supports abs() for wide integer to float conversions.
assert _shift(_shift(abs(_shift(1, 1025, True)), 1025, False), 0, False) == 1
assert _shift(abs(_shift(-3, 1025, True)), 1025, False) == 3
assert abs(_shift(1, 1025, True)) > ((1 << 1024) - (1 << 970))
assert abs(_shift(-1, 1025, True)) > ((1 << 1024) - (1 << 970))
'''
    run("python3", "-c", wave13_check, scalar_script)

    wave14_check = r'''
import copy, io, math, runpy, struct, sys
from contextlib import redirect_stderr
m = runpy.run_path(sys.argv[1])
_Range = m["_Range"]
_range_len, _source_len, _lockstep = m["_range_len"], m["_source_len"], m["_lockstep"]
_show, _cell, _expand = m["_show"], m["_cell"], m["_expand"]
_store_policy_float = m["_store_policy_float"]
_store_ranged_float = m["_store_ranged_float"]
_f16, _bf16, _f32 = m["_f16"], m["_bf16"], m["_f32"]
_recover, _Failure = m["_recover"], m["_Failure"]
words = ("true", "false", "none", "tuple")

# _Range preserves bounds, glyph, and step while matching Python range protocols.
r_ex = _Range(2, 5, 1, False)
r_in = _Range(2, 5, 1, True)
r_em = _Range(3, 3, 1, False)
r_st = _Range(0, 9, 3, True)
assert _show(r_ex, words) == "2‥5"
assert _show(r_in, words) == "2…5"
assert _show(r_em, words) == "3‥3"
assert _show(r_st, words) == "0…9 per 3"
assert (r_ex.start, r_ex.stop, r_ex.step) == (2, 5, 1)
assert (r_in.start, r_in.stop, r_in.step) == (2, 6, 1)
assert (r_em.start, r_em.stop, r_em.step) == (0, 0, 1)
assert (r_st.start, r_st.stop, r_st.step) == (0, 10, 3)
assert list(r_ex) == [2, 3, 4] and list(reversed(r_ex)) == [4, 3, 2]
assert list(r_in) == [2, 3, 4, 5] and list(r_st) == [0, 3, 6, 9]
assert len(r_ex) == 3 and _range_len(r_ex) == 3 and _source_len(r_ex) == 3
assert len(r_em) == 0 and not r_em and bool(r_in)
assert 3 in r_ex and 5 not in r_ex and 5 in r_in and 6 in r_st and 5 not in r_st
assert r_ex[0] == 2 and r_ex[-1] == 4 and r_in[-1] == 5
assert r_ex == range(2, 5) and r_ex == _Range(2, 5, 1, False)
assert hash(r_ex) == hash(range(2, 5))
assert copy.deepcopy(r_st) is r_st
assert list(_lockstep(r_ex, _Range(10, 12, 1, True))) == [(2, 10), (3, 11), (4, 12)]

# _store_policy_float: trapping and saturating across narrow and wide widths.
assert _store_policy_float(65504.0 + 15.0, "f16", "trapping", " (declaration of `a`)") == _f16(65504.0)
assert _store_policy_float(3.4028235e38, "f32", "trapping", "") == _f32(3.4028234663852886e+38)
assert _store_policy_float(1.5, "f64", "trapping", "") == 1.5
assert _store_policy_float(65520.0, "f16", "saturating", "") == _f16(65504.0)
assert _store_policy_float(-65520.0, "f16", "saturating", "") == _f16(-65504.0)
assert _store_policy_float(1e39, "bf16", "saturating", "") == _bf16(3.3895313892515355e+38)
assert _store_policy_float(3.4028235e38 * 2.0, "f32", "saturating", "") == _f32(3.4028234663852886e+38)
assert _store_policy_float(-math.inf, "f64", "saturating", "") == -1.7976931348623157e+308
assert _recover(lambda: _store_policy_float(math.nan, "f64", "trapping", ""), lambda: 7.0) == 7.0

for args, expected in [
    ((65520.0, "f16", "trapping", " (declaration of `b`)"),
     "inf does not fit in `f16` (declaration of `b`)"),
    ((-1e39, "bf16", "trapping", " (declaration of `b`)"),
     "-inf does not fit in `bf16` (declaration of `b`)"),
    ((math.nan, "f64", "trapping", " (declaration of `u`)"),
     "NaN does not fit in `f64` (declaration of `u`)"),
    ((math.nan, "f32", "saturating", " (declaration of `y`)"),
     "NaN does not fit in `saturating<f32>` (declaration of `y`)"),
]:
    try:
        _store_policy_float(*args)
        raise AssertionError(f"expected _Failure for {args}")
    except _Failure as exc:
        assert exc.exit_code == 70, (args, exc.exit_code)
        assert str(exc) == expected, (args, str(exc), expected)

# _store_ranged_float: inclusive, half-open, infinity bounds, -0.0 sign, NaN traps.
assert _store_ranged_float(0.5, "f32", "trapping", 0.0, 1.0, "") == _f32(0.5)
nz = _store_ranged_float(-0.0, "f64", "trapping", 0.0, 1.0, "")
assert nz == 0.0 and math.copysign(1.0, nz) < 0
nz_sat = _store_ranged_float(-0.0, "f64", "saturating", 0.0, 1.0, "")
assert nz_sat == 0.0 and math.copysign(1.0, nz_sat) < 0
assert _store_ranged_float(2.0, "f64", "saturating", 0.0, 1.0, "", False) == 0.9999999999999999
assert _show(_store_ranged_float(2.0, "f32", "saturating", 0.0, 1.0, "", False), words) == "0.99999994"
assert _store_ranged_float(math.inf, "f64", "saturating", 0.0, math.inf, "", True) == math.inf
assert _store_ranged_float(math.inf, "f64", "saturating", 0.0, math.inf, "", False) == 1.7976931348623157e+308
assert _store_ranged_float(-5.0, "f32", "saturating", 0.0, 1.0, "") == _f32(0.0)

for args, expected in [
    ((1.5, "f32", "trapping", 0.0, 1.0, " (declaration of `boom`)"),
     "1.5 does not fit in `trapping<f32, 0.0 … 1.0>` (declaration of `boom`)"),
    ((1.0, "f64", "trapping", 0.0, 1.0, "", False),
     "1.0 does not fit in `trapping<f64, 0.0 ‥ 1.0>`"),
    ((math.inf, "f64", "trapping", 0.0, math.inf, " (declaration of `boom`)", False),
     "inf does not fit in `trapping<f64, 0.0 ‥ ∞>` (declaration of `boom`)"),
    ((math.nan, "f64", "saturating", 0.0, 1.0, " (declaration of `boom`)"),
     "NaN does not fit in `saturating<f64, 0.0 … 1.0>` (declaration of `boom`)"),
]:
    try:
        _store_ranged_float(*args)
        raise AssertionError(f"expected _Failure for {args}")
    except _Failure as exc:
        assert exc.exit_code == 70, (args, exc.exit_code)
        assert str(exc) == expected, (args, str(exc), expected)

# _cell and _expand for policy-float and ranged-float tensor elements.
one_bits = struct.unpack("<Q", struct.pack("<d", 1.0))[0]
two_bits = struct.unpack("<Q", struct.pack("<d", 2.0))[0]
assert _cell(1.5, "policy-float:trapping:f32") == _f32(1.5)
assert _cell(65520.0, "policy-float:saturating:f16") == _f16(65504.0)
assert _cell(0.5, f"ranged-float:trapping:f32:0:{one_bits}:1") == _f32(0.5)
assert _cell(2.0, f"ranged-float:saturating:f64:0:{one_bits}:0") == 0.9999999999999999
assert _expand({}, [2], "policy-float:trapping:f16") == [_f16(0.0), _f16(0.0)]
assert _expand({}, [2], f"ranged-float:saturating:f64:{one_bits}:{two_bits}:0") == [1.0, 1.0]
'''
    run("python3", "-c", wave14_check, scalar_script)

    # PR #1288 review-suggested end-to-end checks: single-hit _sz_* size param,
    # tensor axis dims, negative sleep duration refusal, and void local.
    assert execute("single_hit_sz_param", r'''
fn check_idx<size N>(tensor<i32, [N]> xs, signed v) → signed {
    let trapping<i32, 0 ‥ N> idx ← v ↦ trapping<i32, 0 ‥ N>
    return idx ↦ signed
}
main {
    let tensor<i32, [2]> a ← [1, 2] ↦ tensor<i32, [2]>
    let tensor<i32, [4]> b ← [1, 2, 3, 4] ↦ tensor<i32, [4]>
    console.out ⇇ "§\n"(check_idx(b, 3))
    console.out ⇇ "§\n"(check_idx(a, 3))
}
''', status=65) == (b"3\n", b"error[ERR017]: integer conversion out of range\n")

    assert execute("tensor_axis_dims", r'''
fn get_shape<size M>(tensor<i32, [M, 3]> m) → signed {
    return m.shape()[0] * 10 + m.shape()[1]
}
main {
    let tensor<i32, [2, 3]> a ← [[1, 2, 3], [4, 5, 6]] ↦ tensor<i32, [2, 3]>
    let tensor<i32, [1, 3]> b ← [[1, 2, 3]] ↦ tensor<i32, [1, 3]>
    console.out ⇇ "§,§\n"(get_shape(a), get_shape(b))
}
''') == (b"23,13\n", b"")

    assert execute("tensor_axis_dim_witness", r'''
fn axis_of<size M>(tensor<i32, [M, 3]> m) → signed {
    let trapping<i32, 0 ‥ M> r ← 1
    return r ↦ signed
}
main {
    let tensor<i32, [2, 3]> a ← [[1, 2, 3], [4, 5, 6]] ↦ tensor<i32, [2, 3]>
    let tensor<i32, [1, 3]> b ← [[1, 2, 3]] ↦ tensor<i32, [1, 3]>
    console.out ⇇ "§\n"(axis_of(a))
    console.out ⇇ "§\n"(axis_of(b))
}
''', status=70) == (
        b"1\n",
        b"error: 1 does not fit in `trapping<i32, witness range>` (declaration of `r`) (integer overflow)\n",
    )

    assert execute("sleep_negative_ms", r'''
import from "norma:time"
main {
    time.sleep(-5)
}
''', status=65) == (b"", b"error: sleep duration must be non-negative\n")

    assert execute("void_local", r'''
fn noop() → void {}
main {
    let void v ← noop()
    console.out ⇇ "ok\n"
}
''') == (b"ok\n", b"")

    assert execute("for_fields_break", r'''
class Pair {
    let signed a
    let signed b
    let signed c
}
main {
    let Pair p ← Pair { a ← 10, b ← 20, c ← 30 }
    for from p at [name] let val {
        console.out ⇇ "§=§\n"(name, val)
        if name ≡ "a" { break }
    }
    console.out ⇇ "after\n"
}
''') == (b"a=10\nafter\n", b"")

    assert execute("witness_ranged_local", r'''
fn ext(signed v) → signed { return v }
main {
    let size N ← ext(6)
    mut trapping<i32, 0 ‥ N> ok ← 3
    let signed marker ← 1
    console.out ⇇ "§\n"(marker)
    let trapping<i32, 0 ‥ N> bad ← 6
}
''', status=70) == (
        b"1\n",
        b"error: 6 does not fit in `trapping<i32, witness range>` (declaration of `bad`) (integer overflow)\n",
    )

    assert execute("witness_ranged_mut_param", r'''
fn bump<size A>(mut trapping<i32, 0 ‥ A> row, tensor<f32, [A]> table) → i32 {
    let i32 before ← row
    row ← 0
    return before
}
fn use_ok<size N>(tensor<f32, [N]> table) → i32 {
    mut trapping<i32, 0 ‥ N> ok ← 3
    let i32 r ← bump(mut ok, table)
    ok ← 1
    return r
}
fn use_bad<size N>(tensor<f32, [N]> table) → i32 {
    mut i32 bad ← 6
    let i32 r ← bump(mut bad, table)
    bad ← 1
    return r
}
main {
    let tensor<f32, [4]> table ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    console.out ⇇ "§\n"(use_ok(table))
    console.out ⇇ "§\n"(use_bad(table))
}
''', status=70) == (
        b"3\n",
        b"error: 6 does not fit in `trapping<i32, witness range>` (argument `row`) (integer overflow)\n",
    )

    assert execute("witness_ranged_mut_saturating", r'''
fn clamp_arg<size A>(mut saturating<i32, 0 ‥ A> row, tensor<f32, [A]> table) → i32 {
    let i32 before ← row
    row ← 2
    return before
}
main {
    let tensor<f32, [4]> table ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut i32 x ← 6
    let i32 r ← clamp_arg(mut x, table)
    console.out ⇇ "r=§ x=§\n"(r, x)
}
''') == (b"r=3 x=6\n", b"")

    assert execute("cli_exit_fixed", r'''
@ cli { name = "tool" }
main args args exit 7 {
    console.out ⇇ "§\n"("done")
}
''', status=7) == (b"done\n", b"")

    assert execute("cli_exit_dynamic", r'''
fn code() → signed {
    return 5
}
@ cli { name = "x" }
main args args exit code() + 1 {
    console.out ⇇ "§\n"("cli")
}
''', status=6) == (b"cli\n", b"")

    json_src = root / "json_shim.fab"
    json_src.write_text('''import from "norma:console"
import from "norma:json"
@ json
class FloatBox {
    let float val
}
fn rejects(string wire) → bool {
    do {
        let json ? ← json.parse(wire)
        return false
    }
    catch err {
        return true
    }
}
fn rejects_stringify(json doc) → bool {
    do {
        let string s ← json.stringify(doc)
        return s.length() ≺ 0
    }
    catch err {
        return true
    }
}
main {
    let json parsed ← json.parse("{\\"k\\":1}") ⊥ {}
    console.out ⇇ "§\\n"(json.stringify(parsed))
    let json ∪ none maybe ← json.try_parse("{bad")
    console.out ⇇ "§\\n"(maybe ≡ null)
    let json ∪ none ok ← json.try_parse("[1,2]")
    console.out ⇇ "§\\n"(ok ≢ null)
    for from ["1e9999", "-1e9999", "{\\"number\\":1e9999}", "[NaN]", "{\\"a\\":Infinity}", "-Infinity"] let bad {
        console.out ⇇ "§\\n"(rejects(bad))
        let json ∪ none res ← json.try_parse(bad)
        console.out ⇇ "§\\n"(res ≡ null)
    }
    let json finite ← json.parse("[0.0,-0.0,1e308,1e-308,{\\"n\\":-1.5e2}]") ⊥ {}
    console.out ⇇ "§\\n"(json.try_parse("1e308") ≢ null and json.stringify(finite).starts_with("[0.0,"))
    let FloatBox nan_box ← FloatBox { val ← 0.0 / 0.0 }
    let FloatBox inf_box ← FloatBox { val ← 1.0 / 0.0 }
    let FloatBox neg_inf_box ← FloatBox { val ← -1.0 / 0.0 }
    console.out ⇇ "§\\n"(rejects_stringify(nan_box ↦ json))
    console.out ⇇ "§\\n"(rejects_stringify(inf_box ↦ json))
    console.out ⇇ "§\\n"(rejects_stringify(neg_inf_box ↦ json))
}
''')
    json_hir = run(FABER, "emit", "--target", "hir", json_src).stdout
    json_py = root / "json_shim.py"
    json_py.write_text(run(PLUGIN, "emit", data=json_hir).stdout)
    assert run("python3", json_py).stdout == '{"k":1}\n' + ('true\n' * 18)

    # Declared JSON defaults through the preview emitter: absent keys fill
    # non-const field defaults (including under a renamed `@ json` wire key
    # and on a `signed ∪ none` field) instead of raising ERR016, present
    # wire keys win, a field-name key does not satisfy a renamed wire key,
    # and a bare `optional` field fills none when its key is absent.
    json_defaults_src = root / "json_defaults.fab"
    json_defaults_src.write_text('''import from "norma:console"
import from "norma:json"
@ json
class Defaults {
    mut signed count = 7
    @ json { name = "wire_label" }
    mut string label = "fallback"
    mut signed ∪ none bonus = 9
    mut signed note optional
}
fn show(string tag, Defaults d) → void {
    console.out ⇇ "§ count=§\\n"(tag, d.count)
    console.out ⇇ "§ label=§\\n"(tag, d.label)
    if d.bonus ⊨ none {
        console.out ⇇ "§ bonus=none\\n"(tag)
    }
    else {
        console.out ⇇ "§ bonus=§\\n"(tag, d.bonus)
    }
    if d.note ⊨ none {
        console.out ⇇ "§ note=none\\n"(tag)
    }
    else {
        console.out ⇇ "§ note=§\\n"(tag, d.note)
    }
}
fn decode(string tag, string wire) → void {
    do {
        let json doc ← json.parse(wire) ⊥ {}
        let Defaults d ← doc ↦ Defaults
        show(tag, d)
    }
    catch err {
        console.out ⇇ "§ failed\\n"(tag)
    }
}
main {
    decode("absent", "{}")
    decode("present", «{"count":42,"wire_label":"provided","bonus":11,"note":5}»)
    decode("field_name", «{"label":"field-name-value"}»)
}
''')
    json_defaults_hir = run(FABER, "emit", "--target", "hir", json_defaults_src).stdout
    json_defaults_py = root / "json_defaults.py"
    json_defaults_py.write_text(run(PLUGIN, "emit", data=json_defaults_hir).stdout)
    assert run("python3", json_defaults_py).stdout == (
        "absent count=7\n"
        "absent label=fallback\n"
        "absent bonus=9\n"
        "absent note=none\n"
        "present count=42\n"
        "present label=provided\n"
        "present bonus=11\n"
        "present note=5\n"
        "field_name count=7\n"
        "field_name label=fallback\n"
        "field_name bonus=9\n"
        "field_name note=none\n"
    )

    fs_target = root / "sample.txt"
    fs_missing = root / "missing.txt"
    fs_src = root / "fs_shim.fab"
    fs_src.write_text(f'''import from "norma:console"
import from "norma:fs"
main {{
    let string target ← "{fs_target}"
    let string missing ← "{fs_missing}"
    console.out ⇇ "§\\n"(fs.exists(target))
    do {{
        fs.write_file(target, "hi")
    }}
    catch err {{
        console.out ⇇ "write_err\\n"
    }}
    console.out ⇇ "§\\n"(fs.exists(target))
    console.out ⇇ "§\\n"(fs.read_file(target) ⊥ "")
    do {{
        let string ? ← fs.read_file(missing)
    }}
    catch err {{
        console.out ⇇ "caught\\n"
    }}
}}
''')
    fs_hir = run(FABER, "emit", "--target", "hir", fs_src).stdout
    fs_py = root / "fs_shim.py"
    fs_py.write_text(run(PLUGIN, "emit", data=fs_hir).stdout)
    assert run("python3", fs_py).stdout == "false\ntrue\nhi\ncaught\n"

    fs_miss_src = root / "fs_miss.fab"
    fs_miss_src.write_text(f'''import from "norma:console"
import from "norma:fs"
main {{
    let string missing ← "{fs_missing}"
    let string text ← fs.read_file(missing)
    console.out ⇇ "§\\n"(text)
}}
''')
    fs_miss_hir = run(FABER, "emit", "--target", "hir", fs_miss_src).stdout
    fs_miss_py = root / "fs_miss.py"
    fs_miss_py.write_text(run(PLUGIN, "emit", data=fs_miss_hir).stdout)
    miss_res = run("python3", fs_miss_py, status=66)
    assert "ERR001" in miss_res.stderr, miss_res.stderr

    assert execute("inf_values", r'''
fn identity(inf x) → inf { return x }
main {
    let inf big ← 9223372036854775807
    console.out ⇇ "§\n"(identity(big) + 1)
}
''') == (b"9223372036854775808\n", b"")

    assert execute("size_generic", r'''
fn take<size M, size N>(tensor<f32, [M, N]> value) → tensor<f32, [M, N]> {
    return value
}
main {
    let tensor<f32, [2, 2]> grid ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 2]> same ← take<size 2, size 2>(grid)
    console.out ⇇ "§x§\n"(same.shape()[0], same.shape()[1])
}
''') == (b"2x2\n", b"")

    assert execute("escapes", r'''
main {
    let ascii a ← 'a\n\'\\'
    let ascii b ← 'tab\there'
    let ascii c ← '\u{1B}'
    let ascii d ← '\u{0}\u{7f}'
    console.out ⇇ "§\n"(a)
    console.out ⇇ "§\n"(b)
    console.out ⇇ "§\n"(c)
    console.out ⇇ "§\n"(d.length())
    console.out ⇇ "§\n"("100%s %d %n")
    console.out ⇇ "§\n"("what??!")
    console.out ⇇ "§\n"("??/ ??( ??)")
    console.out ⇇ "§\n"("héab")
    console.out ⇇ "§\n"("ça\u{41}")
    console.out ⇇ "§\n"("\u{e9}\u{1f600}")
    console.out ⇇ "§\n"("\\u{41")
    console.out ⇇ "§\n"("\\q")
    let map<string, string> m ← { "a↵b": "x↵y" }
    console.out ⇇ "§\n"(m["a↵b"])
}
''') == (
        "a\n'\\\ntab\there\n\x1b\n2\n100%s %d %n\nwhat??!\n??/ ??( ??)\nhéab\nçaA\né😀\n\\u{41\n\\q\nx\ny\n".encode(),
        b"",
    )

    # Probe dispatch without assuming the compiler has released this target.
    caps["target"] = "pyprobe"
    caps.pop("package_files_v1")  # Exercise the original single-artifact negotiation.
    probe = root / "faber-emit-pyprobe"
    probe.write_text('''#!/bin/sh
set -eu
if [ "$1" = capabilities ]; then
  printf '%s\\n' "$CAPS"
elif [ "$#" = 2 ]; then
  cp -R "$2" "$CAPTURE"
  exec "$PLUGIN" "$1" "$2"
else
  exec "$PLUGIN" "$1"
fi
''')
    probe.chmod(0o755)
    env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
               CAPS=json.dumps(caps), PLUGIN=str(PLUGIN), CAPTURE=str(root / "bundle"))
    package = root / "package"
    (package / "src").mkdir(parents=True)
    (package / "faber.toml").write_text('[package]\nname = "sample"\n[paths]\nsource = "src"\nentry = "main.fab"\n')
    (package / "src/main.fab").write_text(source.read_text())
    emitted = run(FABER, "emit", "--package", "--target", "pyprobe", package, env=env)
    assert emitted.stdout == code
    assert run(PLUGIN, "emit", root / "bundle").stdout == code
    assert run(PLUGIN, "build", root / "bundle").stdout == code
    metadata = root / "bundle/package.json"
    package_data = json.loads(metadata.read_text())
    package_data["modules"].append(package_data["modules"][0])
    metadata.write_text(json.dumps(package_data))
    refused = run(PLUGIN, "emit", root / "bundle", status=2)
    assert not refused.stdout and json.loads(refused.stderr)["issue"] == "python_unsupported"
    # Capture only once; the build probe does not need to preserve a second bundle.
    env["CAPTURE"] = str(root / "build-bundle")
    result = run(FABER, "build", "--target", "pyprobe", "--out-dir", root, package, env=env)
    artifact = root / "package.py"
    assert artifact.read_text() == code
    assert os.access(artifact, os.X_OK)
    assert run(artifact).stdout == "hello\n"
    # Both libraries export the same spelling and use module-local DefIds.
    for module, delta in [("first", 1), ("second", 2)]:
        (package / f"src/{module}.fab").write_text(
            f"module {module}\n@ public\nfn shift(signed x) → signed {{ return x + {delta} }}\n@ public\nfn default_shift(signed x coalesce 10) → signed {{ return x + {delta} }}\n")
    (package / "src/main.fab").write_text(r'''import from "norma:console"
import from "./first"
import from "./second"
main {
    console.out ⇇ "§/§\n"(first.default_shift(), second.shift(10))
}
''')
    bundle = root / "linked"
    env["CAPTURE"] = str(bundle)
    linked = run(FABER, "emit", "--package", "--target", "pyprobe", package, env=env)
    assert linked.stdout == run(PLUGIN, "build", bundle).stdout
    assert linked.stdout.count("_UNSET = object()") == 1
    assert linked.stdout.index("_UNSET = object()") < linked.stdout.index("=_UNSET")
    script.write_text(linked.stdout)
    assert run("python3", script).stdout == "11/12\n"
    assert run(FABER, "run", package).stdout == "11/12\n"
    metadata = bundle / "package.json"
    manifest = json.loads(metadata.read_text())
    assert len(manifest["modules"]) == 3
    def package_files(directory, expected, stdout, status=0, stderr=""):
        result = json.loads(run(PLUGIN, "build-files", directory).stdout)
        assert result["entry"] == "main.py"
        texts = {item["path"]: item["text"] for item in result["files"]}
        assert sum(text.count("_UNSET = object()") for text in texts.values()) == 1
        assert "_UNSET = object()" in texts["_faber_error.py"]
        if directory == bundle:
            assert any("=_UNSET" in text for path, text in texts.items() if path != "main.py")
        assert sorted(f["path"] for f in result["files"]) == sorted(expected)
        with tempfile.TemporaryDirectory() as temp:
            for item in result["files"]:
                file = Path(temp) / item["path"]
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_text(item["text"])
            actual = run("python3", Path(temp) / "main.py", status=status)
            assert (actual.stdout, actual.stderr) == (stdout, stderr)

    package_files(bundle, ["main.py", "_faber_error.py", "first.py", "second.py"], "11/12\n")
    siblings = [row for row in manifest["modules"] if row["source"] != manifest["entry"]]
    original = [row["segments"] for row in siblings]
    for a, b in [(["my-mod"], ["my_mod"]), (["main"], ["other"]),
                 (["same"], ["Same"]), (["unit"], ["unit", "sub"]), ([".."], ["other"]), (["x/y"], ["other"])]:
        siblings[0]["segments"], siblings[1]["segments"] = a, b
        metadata.write_text(json.dumps(manifest))
        result = run(PLUGIN, "build-files", bundle, status=2)
        assert not result.stdout and json.loads(result.stderr)["issue"] == "python_unsupported"
    siblings[0]["segments"], siblings[1]["segments"] = ["io"], ["sub", "class"]
    metadata.write_text(json.dumps(manifest))
    package_files(bundle, ["main.py", "_faber_error.py", "_faber_io.py", "sub/class_.py"], "11/12\n")
    siblings[0]["segments"], siblings[1]["segments"] = original
    manifest["modules"].reverse()
    metadata.write_text(json.dumps(manifest))
    script.write_text(run(PLUGIN, "emit", bundle).stdout)
    assert run("python3", script).stdout == "11/12\n"
    entry = next(row for row in manifest["modules"] if row["source"] == manifest["entry"])
    entry["imports"][0]["source"] = "missing.fab"
    metadata.write_text(json.dumps(manifest))
    result = run(PLUGIN, "build", bundle, status=2)
    assert not result.stdout and json.loads(result.stderr)["issue"] == "python_unsupported"

    # A selective import and a namespace import can refer to one function.
    (package / "src/main.fab").write_text(r'''import from "norma:console"
import from "./first" let { shift }
import from "./first"
fn apply((signed) → signed callback) → signed { return callback(6) }
main { console.out ⇇ "§ §\n"(apply(shift), apply(first.shift)) }
''')
    env["CAPTURE"] = str(root / "selective")
    linked = run(FABER, "emit", "--package", "--target", "pyprobe", package, env=env)
    script.write_text(linked.stdout)
    assert run("python3", script).stdout == "7 7\n"
    assert run(FABER, "run", package).stdout == "7 7\n"

    # Exercise a transitive import, then make the same metadata cyclic.
    (package / "src/second.fab").write_text('''module second
import from "./first"
@ public
fn nested(signed n) → signed { return first.shift(n) }
''')
    (package / "src/main.fab").write_text(r'''import from "norma:console"
import from "./second"
main { console.out ⇇ "§\n"(second.nested(10)) }
''')
    chain = root / "chain"
    env["CAPTURE"] = str(chain)
    linked = run(FABER, "emit", "--package", "--target", "pyprobe", package, env=env)
    script.write_text(linked.stdout)
    assert run("python3", script).stdout == "11\n"
    assert run(FABER, "run", package).stdout == "11\n"
    package_files(chain, ["main.py", "_faber_error.py", "first.py", "second.py"], "11\n")
    metadata = chain / "package.json"
    graph = json.loads(metadata.read_text())
    first = next(m for m in graph["modules"] if m["source"].endswith("first.fab"))
    second = next(m for m in graph["modules"] if m["source"].endswith("second.fab"))
    first["imports"].append({"binding": "second", "source": second["source"]})
    metadata.write_text(json.dumps(graph))
    result = run(PLUGIN, "build", chain, status=2)
    assert not result.stdout and json.loads(result.stderr)["issue"] == "python_unsupported"

    assert json.loads(run(PLUGIN, "build-files", chain, status=2).stderr)["kind"] == "refusal"

    # A failure thrown from a sibling must share the handler's class.
    (package / "src/first.fab").write_text("""module first
@ public
fn accept(signed code) → signed ⇥ string {
    if code ≺ 1 { throw «size "small"» }
    return code
}
""")
    (package / "src/main.fab").write_text(r"""import from "norma:console"
import from "./first"
main {
    do { console.out ⇇ "§\n"(first.accept(0)) }
    catch reason { console.out ⇇ reason }
}
""")
    cross = root / "cross"
    env["CAPTURE"] = str(cross)
    run(FABER, "emit", "--package", "--target", "pyprobe", package, env=env)
    package_files(cross, ["main.py", "_faber_error.py", "first.py"], 'size "small"')
    # Check the decoded source, including quotes and backslash escapes.
    decoded = json.loads(run(PLUGIN, "build-files", cross).stdout)
    files = {item["path"]: item["text"] for item in decoded["files"]}
    assert r'"size \"small\""' in files["first.py"]
    assert r'"\n"' in files["main.py"]

    # The exported class ID in the interface differs from the import binding.
    (package / "src/first.fab").write_text("""module first
@ public
class Ticket { let signed number }
@ public
const signed OFFSET = 8
@ public
fn adjust(signed amount) → signed { return amount + OFFSET }
""")
    (package / "src/main.fab").write_text(r"""import from "norma:console"
import from "./first" first as source
import from "./first" const Ticket as Pass, adjust as apply
main {
    let Pass issued ← _ { number ← 6 }
    console.out ⇇ "§ §\n"(source.OFFSET, apply(issued.number))
}
""")
    aliases = root / "aliases"
    env["CAPTURE"] = str(aliases)
    linked = run(FABER, "emit", "--package", "--target", "pyprobe", package, env=env)
    script.write_text(linked.stdout)
    assert run("python3", script).stdout == "8 14\n"
    package_files(aliases, ["main.py", "_faber_error.py", "first.py"], "8 14\n")

    # A panic must escape even when the caller handles ordinary failures.
    (package / "src/first.fab").write_text("""module first
@ public
fn halt() { panic "stop here" }
""")
    (package / "src/main.fab").write_text("""import from "norma:console"
import from "./first"
main {
    do { first.halt() }
    catch reason { console.out ⇇ "unexpected" }
}
""")
    panic = root / "panic"
    env["CAPTURE"] = str(panic)
    run(FABER, "emit", "--package", "--target", "pyprobe", package, env=env)
    package_files(panic, ["main.py", "_faber_error.py", "first.py"], "",
                  status=70, stderr="abort: stop here\n")

    corpus = os.environ.get("FABER_CORPUS")
    if corpus:
        for name in ["reference/case/sections/toml-faber-stdout.fab",
                     "behavior/textus/carriage-return-escape-prints-the-carriage-return/main.fab"]:
            case = Path(corpus) / name
            doc = run(FABER, "emit", "--target", "hir", case).stdout
            program = root / "corpus.py"
            program.write_text(run(PLUGIN, "emit", data=doc).stdout)
            reference = run(FABER, "run", case)
            generated = run("python3", program)
            assert generated.stdout == reference.stdout and not generated.stderr, (name, generated, reference)
        print("Two corpus cases matched the host output")
    print(f"HIR {hir_ver} single-file and package emit/build execution and refusals passed")
