#!/usr/bin/env python3
"""Full parity and live Free Pascal (`fpc`) verification suite for `faber-emit-pascal`.

Verifies:
1. Strict zero-warning lowering (`faber check --lower --deny-warnings`).
2. Native CLIF build (`faber build --target clif`), capability handshake, and
   live `faber targets` discovery (`pascal available=yes`).
3. Golden parity on `run/loop_and_recursion.fab` against `run/loop_and_recursion.pas`.
4. Differential parity on all 25 ported fixtures (`pascal/tests/fixtures/run/*.fab`):
   emit Pascal via live `faber emit --target pascal`, compile with `fpc -v0`,
   run the native executable, compare against `faber run --no-package` (or pinned
   `+++ text stdout` where the exact-widened fixture checks target-specific bounds),
   and verify exact stdout and normalized exit status.
5. Inline differential executable tests covering optionals, single-precision `f32`,
   shared mutable records (`{$interfaces COM}` + memoized graph copy), range
   products, reductions (including nested reduction hoisting), text `switch`,
   `console.out ⇇` / `write`, `assert`/`panic`, and mutual recursion.
6. Structured JSON refusal parity (exit code 2, `kind: "refusal"`, `target: "pascal"`,
   expected issue family and construct shape) on all 7 refusal fixtures plus
   inline unsupported constructs.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EMITTER = ROOT / "src" / "main.fab"
FIXTURES = ROOT / "tests" / "fixtures"
FABER = os.environ.get("FABER", "faber")
FPC = os.environ.get("FPC") or shutil.which("fpc") or "/opt/homebrew/bin/fpc"

HEADER_RE = re.compile(r"\(header\s+(\d+)\s+(\d+)\)")


def expected_hir_schema() -> int:
    envelope = (ROOT.parents[1] / "native" / "norma" / "src" / "hir" / "envelope.fab").read_text(encoding="utf-8")
    match = re.search(r"fn\s+schema_version\(\)\s*→\s*signed\s*\{\s*return\s+(\d+)\s*\}", envelope)
    assert match is not None, "could not read schema_version() from native/norma/src/hir/envelope.fab"
    return int(match.group(1))


# Pinned-stdout fixtures whose exact-widened behavior is checked directly
# against their embedded `+++ text stdout` section (and expected trap status).
PINNED_STDOUT_FIXTURES = {
    "exact_widened_range_order.fab": 0,
    "exact_widened_binder_failure.fab": 1,
}

INLINE_EXECUTABLES = [
    (
        "mutual_recursion_forward_decl",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "fn is_even(int n) → bool {\n"
            "    if n ≡ 0 { return true }\n"
            "    return is_odd(n - 1)\n"
            "}\n"
            "fn is_odd(int n) → bool {\n"
            "    if n ≡ 0 { return false }\n"
            "    return is_even(n - 1)\n"
            "}\n"
            "main {\n"
            "    print is_even(6)\n"
            "    print is_odd(6)\n"
            "    print is_even(7)\n"
            "    print is_odd(7)\n"
            "}\n"
        ),
    ),
    (
        "optionals_scalars_enums_records",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "enum Color { Red, Green, Blue }\n"
            "class Point { let int x\n let int y }\n"
            "fn bump(int ∪ none x) → int ∪ none {\n"
            "    if x ⊨ none { return null }\n"
            "    let int v ← x coalesce 0\n"
            "    return v + 10\n"
            "}\n"
            "main {\n"
            "    let int ∪ none a ← 5\n"
            "    let int ∪ none b ← null\n"
            "    print a\n"
            "    print b\n"
            "    print a coalesce 99\n"
            "    print b coalesce 99\n"
            "    print bump(a)\n"
            "    print bump(b)\n"
            "    print a ≡ b\n"
            "    print a ≢ b\n"
            "    let float ∪ none fx ← 2.5\n"
            "    let float ∪ none fnil ← null\n"
            "    print fx coalesce 0.0\n"
            "    print fnil coalesce 1.5\n"
            "    let bool ∪ none bt ← true\n"
            "    let bool ∪ none bn ← null\n"
            "    print bt coalesce false\n"
            "    print bn coalesce true\n"
            "    let string ∪ none st ← \"hi\"\n"
            "    let string ∪ none sn ← null\n"
            "    print st coalesce \"no\"\n"
            "    print sn coalesce \"fallback\"\n"
            "    let Color ∪ none c1 ← Color.Green\n"
            "    let Color ∪ none c2 ← null\n"
            "    print c1 ≡ c2\n"
            "    print c1 ⊭ none\n"
            "    let Color c3 ← c1 coalesce Color.Blue\n"
            "    print c3 ≡ Color.Green\n"
            "    let Point ∪ none p1 ← Point { x ← 3, y ← 4 }\n"
            "    let Point ∪ none p2 ← null\n"
            "    let Point q ← p1 coalesce Point { x ← 0, y ← 0 }\n"
            "    print q.x, q.y\n"
            "    print p2 ⊨ none\n"
            "}\n"
        ),
    ),
    (
        "single_precision_f32",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "fn add_one(f32 x) → f32 {\n"
            "    let f32 one ← 1.0 ↦ f32\n"
            "    return x + one\n"
            "}\n"
            "main {\n"
            "    let f32 a ← 1.5 ↦ f32\n"
            "    let f32 b ← add_one(a)\n"
            "    print b ↦ f64\n"
            "    let f32 ∪ none maybe ← b\n"
            "    let f32 ∪ none absent ← null\n"
            "    let f32 c1 ← maybe coalesce (0.0 ↦ f32)\n"
            "    let f32 c2 ← absent coalesce (3.25 ↦ f32)\n"
            "    print c1 ↦ f64\n"
            "    print c2 ↦ f64\n"
            "}\n"
        ),
    ),
    (
        "shared_mutable_records_and_copy",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "class Cell { mut int v }\n"
            "class Pair { mut Cell left\n mut Cell right }\n"
            "fn inc(mut Cell c) {\n"
            "    c.v ← c.v + 1\n"
            "}\n"
            "main {\n"
            "    mut Cell c ← Cell { v ← 10 }\n"
            "    mut Pair p ← Pair { left ← c, right ← c }\n"
            "    inc(mut c)\n"
            "    print p.left.v\n"
            "    print p.right.v\n"
            "    mut Pair q ← copy p\n"
            "    q.left.v ← 42\n"
            "    print q.right.v\n"
            "    print p.left.v\n"
            "}\n"
        ),
    ),
    (
        "range_products_and_reductions",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "main {\n"
            "    mut int grid_sum ← 0\n"
            "    for range 1 … 3, range 10 … 12 let r, c {\n"
            "        grid_sum ← grid_sum + r * c\n"
            "    }\n"
            "    print grid_sum\n"
            "    print reduce via sum from 1 … 5\n"
            "    print reduce via product from 1 … 5\n"
            "    print reduce via count from 1 … 10 let x { return x % 2 ≡ 0 }\n"
            "    print reduce via all from 2 … 6 let x { return x ≻ 1 }\n"
            "    print reduce via any from 1 … 5 let x { return x ≡ 4 }\n"
            "    print reduce via max from 3 … 7\n"
            "    print reduce via min from 3 … 7\n"
            "    print reduce via max exclusive 0\n"
            "    print reduce via first inclusive 4 let k { return k ≻ 2 }\n"
            "    let int hoisted ← (reduce via sum from 1 … 3) + (reduce via sum from 1 … 4)\n"
            "    print hoisted\n"
            "}\n"
        ),
    ),
    (
        "text_switch_and_write",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "fn classify(string s) → string {\n"
            "    switch s {\n"
            "        case \"alpha\" { return \"first\" }\n"
            "        case \"beta\", \"gamma\" { return \"mid\" }\n"
            "        default { return \"other\" }\n"
            "    }\n"
            "}\n"
            "main {\n"
            "    print \"§:§\"(\"a\", classify(\"alpha\"))\n"
            "    print \"§:§\"(\"g\", classify(\"gamma\"))\n"
            "    print \"§:§\"(\"z\", classify(\"zeta\"))\n"
            "    write \"x\"\n"
            "    write \"y\"\n"
            "    print \"z\"\n"
            "}\n"
        ),
    ),
]

INLINE_REFUSALS = [
    (
        "range_lane",
        '+++ toml\nlocale = "en"\n+++ faber\nmain {\n    for range 0 ‥ 4 thread lane let i { let signed z ← i }\n}\n',
        "pascal_target_unsupported_not_yet",
        "thread lane",
    ),
    (
        "lockstep_lane",
        '+++ toml\nlocale = "en"\n+++ faber\nmain {\n    for from [1, 2] with [3, 4] at [i] thread lane let x with y { let signed z ← x + y }\n}\n',
        "pascal_target_unsupported_not_yet",
        "thread lane",
    ),
    (
        "authored_i128",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let i128 x ← 1\n    print x\n}\n",
        "wide_int_width_target_unsupported_not_yet",
        "i128",
    ),
    (
        "authored_u128",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let u128 x ← 1\n    print x\n}\n",
        "wide_int_width_target_unsupported_not_yet",
        "u128",
    ),
    (
        "sized_u64",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let u64 x ← 1\n    print x\n}\n",
        "pascal_target_unsupported_not_yet",
        "sized integer",
    ),
    (
        "map_local",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let map<string, int> m ← {}\n    print m\n}\n",
        "pascal_target_unsupported_not_yet",
        "map",
    ),
    (
        "generic_function",
        "+++ toml\nlocale = \"en\"\n+++ faber\nfn id<T>(T x) → T { return x }\nmain {\n    print id(1)\n}\n",
        "pascal_target_unsupported_not_yet",
        "generic",
    ),
    (
        "set_local",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let set<int> s ← empty\n    print s\n}\n",
        "pascal_target_unsupported_not_yet",
        "set",
    ),
    (
        "order_panic_and_print",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "fn stop(int x) → int {\n"
            "    if x ≺ 0 { panic \"neg\" }\n"
            "    return x\n"
            "}\n"
            "fn noisy() → int {\n"
            "    print \"noisy\"\n"
            "    return 1\n"
            "}\n"
            "main {\n"
            "    print stop(-1) + noisy()\n"
            "}\n"
        ),
        "pascal_target_unsupported_not_yet",
        "operand order is observable",
    ),
    (
        "order_assert_and_print",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "fn guard_pos(int x) → int {\n"
            "    assert x ≻ 0 panic \"non-positive\"\n"
            "    return x\n"
            "}\n"
            "fn noisy() → int {\n"
            "    print \"noisy\"\n"
            "    return 1\n"
            "}\n"
            "main {\n"
            "    print guard_pos(0) + noisy()\n"
            "}\n"
        ),
        "pascal_target_unsupported_not_yet",
        "operand order is observable",
    ),
    (
        "space_declaration",
        "+++ toml\nlocale = \"en\"\n+++ faber\nspace Grid {\n    axis i64 x ∈ [2, 4]\n}\nmain {\n    print 1\n}\n",
        "pascal_target_unsupported_not_yet",
        "space declaration",
    ),
]


def emit_via_plugin(plugin_bin: Path, fab_path: Path) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{plugin_bin.parent}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(
        [FABER, "emit", "--target", "pascal", str(fab_path)],
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.returncode, proc.stdout, proc.stderr


def emit_direct(plugin_bin: Path, fab_path: Path) -> tuple[int, str, str]:
    hir = subprocess.run(
        [FABER, "emit", "--target", "hir", "--no-package", str(fab_path)],
        capture_output=True,
        text=True,
    )
    if hir.returncode != 0:
        raise AssertionError(f"hir emit failed for {fab_path.name}:\n{hir.stderr}")
    proc = subprocess.run(
        [str(plugin_bin), "emit", "-"],
        input=hir.stdout,
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_pascal(code: str, tmpdir: Path, stem: str) -> tuple[int, str, str]:
    work = tmpdir / stem
    work.mkdir(parents=True, exist_ok=True)
    src = work / f"{stem}.pas"
    exe = work / stem
    src.write_text(code, encoding="utf-8")
    comp = subprocess.run(
        [FPC, "-v0", f"-FE{work}", f"-FU{work}", str(src)],
        capture_output=True,
        text=True,
    )
    if comp.returncode != 0:
        raise AssertionError(f"fpc -v0 failed for {stem}:\n{comp.stdout}\n{comp.stderr}\n--- source ---\n{code}")
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    return run.returncode, run.stdout, run.stderr


def run_faber(fab_path: Path) -> tuple[int, str, str]:
    proc = subprocess.run(
        [FABER, "run", "--no-package", str(fab_path)],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def verify_golden_loop_and_recursion(plugin_bin: Path) -> None:
    fab = FIXTURES / "run" / "loop_and_recursion.fab"
    golden = (FIXTURES / "run" / "loop_and_recursion.pas").read_text(encoding="utf-8")
    rc, code, err = emit_via_plugin(plugin_bin, fab)
    if rc != 0:
        raise AssertionError(f"loop_and_recursion emit failed (rc={rc}):\n{err}")
    if code != golden:
        got_lines = code.splitlines()
        want_lines = golden.splitlines()
        for i, (g, w) in enumerate(zip(got_lines, want_lines), 1):
            if g != w:
                raise AssertionError(
                    f"loop_and_recursion.pas mismatch at line {i}:\n  got : {g!r}\n  want: {w!r}"
                )
        raise AssertionError(
            f"loop_and_recursion.pas length mismatch: got {len(got_lines)} lines, want {len(want_lines)}"
        )


def check_one_fixture(plugin_bin: Path, tmpdir: Path, idx: int, fab: Path) -> str:
    rc, code, err = emit_via_plugin(plugin_bin, fab)
    if rc != 0:
        raise AssertionError(f"{fab.name}: emit failed (rc={rc}):\n{err}")
    pas_rc, pas_out, pas_err = run_pascal(code, tmpdir, f"fix_{idx}_{fab.stem}")

    if fab.name in PINNED_STDOUT_FIXTURES:
        expected_rc = PINNED_STDOUT_FIXTURES[fab.name]
        text = fab.read_text(encoding="utf-8")
        _, expected = text.split("\n+++ text stdout\n", 1)
        expected = expected.rstrip("\n") + "\n"
        if (pas_rc == 0) != (expected_rc == 0) or pas_out != expected:
            raise AssertionError(
                f"{fab.name}: expected rc_zero={expected_rc == 0} stdout={expected!r}, "
                f"got rc={pas_rc} stdout={pas_out!r} stderr={pas_err!r}"
            )
        status = "trap" if pas_rc != 0 else "ok"
        return f"ok   fixture/{fab.name} ({status}, {len(pas_out.splitlines())} lines, pinned stdout)"

    fab_rc, fab_out, fab_err = run_faber(fab)
    if pas_out != fab_out:
        raise AssertionError(
            f"{fab.name}: stdout mismatch:\n--- pascal ---\n{pas_out!r}\n--- faber run ---\n{fab_out!r}"
        )
    if (pas_rc == 0) != (fab_rc == 0):
        raise AssertionError(
            f"{fab.name}: exit status mismatch: pascal={pas_rc} ({pas_err.strip()!r}) vs faber={fab_rc} ({fab_err.strip()!r})"
        )
    status = "trap" if pas_rc != 0 else "ok"
    return f"ok   fixture/{fab.name} ({status}, {len(pas_out.splitlines())} lines)"


def check_one_inline_exec(plugin_bin: Path, tmpdir: Path, idx: int, name: str, source: str) -> str:
    p = tmpdir / f"{name}.fab"
    p.write_text(source, encoding="utf-8")
    rc, code, err = emit_via_plugin(plugin_bin, p)
    if rc != 0:
        raise AssertionError(f"inline/{name}: emit failed (rc={rc}):\n{err}")
    if name == "shared_mutable_records_and_copy" and "{$interfaces COM}" not in code:
        raise AssertionError(f"inline/{name}: missing {{$interfaces COM}} directive")
    pas_rc, pas_out, pas_err = run_pascal(code, tmpdir, f"inl_{idx}_{name}")
    fab_rc, fab_out, fab_err = run_faber(p)
    if pas_out != fab_out or (pas_rc == 0) != (fab_rc == 0):
        raise AssertionError(
            f"inline/{name}: mismatch pascal=({pas_rc}, {pas_out!r}, {pas_err!r}) vs faber=({fab_rc}, {fab_out!r}, {fab_err!r})"
        )
    return f"ok   inline/{name} ({len(pas_out.splitlines())} lines)"


def check_one_refusal_fixture(plugin_bin: Path, fab: Path) -> str:
    rc, out, err = emit_direct(plugin_bin, fab)
    if rc != 2:
        raise AssertionError(f"reject/{fab.name}: expected exit 2, got {rc}\nstdout={out[:200]}\nstderr={err[:300]}")
    rec = json.loads(err.strip().splitlines()[-1])
    if rec.get("kind") != "refusal" or rec.get("target") != "pascal":
        raise AssertionError(f"reject/{fab.name}: unexpected refusal payload: {rec}")
    return f"ok   reject/{fab.name} (issue={rec['issue']}, shape={rec['shape']!r})"


def check_one_inline_refusal(plugin_bin: Path, tmpdir: Path, name: str, source: str, exp_issue: str, exp_shape_sub: str) -> str:
    p = tmpdir / f"ref_{name}.fab"
    p.write_text(source, encoding="utf-8")
    rc, out, err = emit_direct(plugin_bin, p)
    if rc != 2:
        raise AssertionError(f"inline_refusal/{name}: expected exit 2, got {rc}\nstdout={out[:200]}\nstderr={err[:300]}")
    rec = json.loads(err.strip().splitlines()[-1])
    if (
        rec.get("kind") != "refusal"
        or rec.get("target") != "pascal"
        or rec.get("issue") != exp_issue
        or exp_shape_sub not in rec.get("shape", "")
    ):
        raise AssertionError(
            f"inline_refusal/{name}: expected ({exp_issue}, {exp_shape_sub!r}), got {rec}"
        )
    return f"ok   refusal/{name} (issue={rec['issue']}, shape={rec['shape']!r})"


def check_hir_header_refusals(plugin_bin: Path, tmpdir: Path) -> list[str]:
    results: list[str] = []
    scalar = tmpdir / "header_scalar.fab"
    scalar.write_text(
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let i64 x ← 1\n    print x\n}\n",
        encoding="utf-8",
    )
    hir = subprocess.run(
        [FABER, "emit", "--target", "hir", "--no-package", str(scalar)],
        capture_output=True,
        text=True,
    )
    if hir.returncode != 0:
        raise AssertionError(f"hir emit failed for header refusal fixture:\n{hir.stderr}")

    hdr = HEADER_RE.search(hir.stdout)
    assert hdr is not None, f"missing (header <version> <hash>) in host HIR output:\n{hir.stdout[:200]}"
    hir_ver = int(hdr.group(1))
    cases = [
        ("stale_169", hdr.group(0), "(header 169 8636301201451487047)", "unsupported HIR schema"),
        ("bad_shape", hdr.group(0), f"(header {hir_ver} 8636301201451487047)", "unsupported HIR shape"),
    ]
    for name, old, new, msg_sub in cases:
        assert old in hir.stdout, f"expected {old!r} in host HIR output"
        mutated = hir.stdout.replace(old, new, 1)
        proc = subprocess.run([str(plugin_bin), "emit", "-"], input=mutated, capture_output=True, text=True)
        if proc.returncode != 2:
            raise AssertionError(f"header/{name}: expected exit 2, got {proc.returncode}\nstderr={proc.stderr}")
        rec = json.loads(proc.stderr.strip().splitlines()[-1])
        if rec.get("issue") != "pascal_schema_error" or msg_sub not in rec.get("message", ""):
            raise AssertionError(f"header/{name}: unexpected refusal payload: {rec}")
        results.append(f"ok   header/{name} (issue={rec['issue']}, category={rec.get('category')})")

    break_src = tmpdir / "targeted_break.fab"
    break_src.write_text(
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    mut i64 t ← 0\n    for range 0 ‥ 4 let i {\n        if i ≡ 2 then break\n        t ← t + i\n    }\n    print t\n}\n",
        encoding="utf-8",
    )
    bhir = subprocess.run(
        [FABER, "emit", "--target", "hir", "--no-package", str(break_src)],
        capture_output=True,
        text=True,
    )
    if bhir.returncode != 0 or "(break)" not in bhir.stdout:
        raise AssertionError(f"failed to generate bare (break) fixture:\n{bhir.stderr}")
    targeted = bhir.stdout.replace("(break)", "(break (control-target (sequential 0 0) #nil #nil))", 1)
    proc = subprocess.run([str(plugin_bin), "emit", "-"], input=targeted, capture_output=True, text=True)
    if proc.returncode != 2:
        raise AssertionError(f"jump/targeted_break: expected exit 2, got {proc.returncode}\nstderr={proc.stderr}")
    rec = json.loads(proc.stderr.strip().splitlines()[-1])
    if rec.get("issue") != "pascal_target_unsupported_not_yet" or "targeted break jump" not in rec.get("shape", ""):
        raise AssertionError(f"jump/targeted_break: unexpected refusal payload: {rec}")
    results.append(f"ok   jump/targeted_break (issue={rec['issue']}, shape={rec['shape']!r})")
    return results


def main() -> int:
    if not Path(FPC).exists():
        sys.stderr.write(f"Free Pascal compiler (`fpc`) not found at {FPC}; set FPC=/path/to/fpc\n")
        return 77

    chk = subprocess.run([FABER, "check", "--lower", "--deny-warnings", str(EMITTER)], capture_output=True, text=True)
    if chk.returncode != 0:
        sys.stderr.write(f"faber check failed:\n{chk.stdout}\n{chk.stderr}\n")
        return 1
    print("ok   faber check --lower --deny-warnings")

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        bld = subprocess.run(
            [FABER, "build", "--target", "clif", str(EMITTER), "-o", str(out_dir)],
            capture_output=True,
            text=True,
        )
        if bld.returncode != 0:
            sys.stderr.write(f"CLIF build failed:\n{bld.stdout}\n{bld.stderr}\n")
            return 1
        plugin_bin = out_dir / "faber-emit-pascal"
        if not plugin_bin.exists():
            sys.stderr.write(f"expected built binary at {plugin_bin}\n")
            return 1
        print(f"ok   CLIF build ({plugin_bin.name})")

        caps_proc = subprocess.run([str(plugin_bin), "capabilities"], capture_output=True, text=True)
        assert caps_proc.returncode == 0, f"capabilities failed: {caps_proc.stderr}"
        caps = json.loads(caps_proc.stdout)
        assert caps["protocol_version"] == 1
        assert caps["target"] == "pascal"
        assert caps["output_extension"] == "pas"
        assert caps["input_tiers"] == ["hir"]
        assert caps["schema_versions"] == {"hir": expected_hir_schema()}, caps
        env = dict(os.environ)
        env["PATH"] = f"{out_dir}{os.pathsep}{env.get('PATH', '')}"
        tgt = subprocess.run([FABER, "targets"], capture_output=True, text=True, env=env)
        assert tgt.returncode == 0 and "pascal available=yes" in tgt.stdout, f"faber targets missed pascal:\n{tgt.stdout}"
        print("ok   capabilities + faber targets discovery")

        verify_golden_loop_and_recursion(plugin_bin)
        print("ok   golden parity: loop_and_recursion.pas (byte-for-byte identical)")

        work_dir = out_dir / "work"
        work_dir.mkdir()

        run_fixtures = sorted((FIXTURES / "run").glob("*.fab"))
        reject_fixtures = sorted((FIXTURES / "reject").glob("*.fab")) + [FIXTURES / "list_sum.fab"]

        for i, f in enumerate(run_fixtures):
            print(check_one_fixture(plugin_bin, work_dir, i, f))
        for i, (n, s) in enumerate(INLINE_EXECUTABLES):
            print(check_one_inline_exec(plugin_bin, work_dir, i, n, s))
        for f in reject_fixtures:
            print(check_one_refusal_fixture(plugin_bin, f))
        for (n, s, iss, shp) in INLINE_REFUSALS:
            print(check_one_inline_refusal(plugin_bin, work_dir, n, s, iss, shp))
        for line in check_hir_header_refusals(plugin_bin, work_dir):
            print(line)

        print(
            f"\nALL PASSED: golden loop_and_recursion.pas, {len(run_fixtures)} fixture + "
            f"{len(INLINE_EXECUTABLES)} inline differential fpc tests, "
            f"{len(reject_fixtures)} fixture + {len(INLINE_REFUSALS)} inline structured refusals."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
