#!/usr/bin/env python3
"""Full parity and live GnuCOBOL (`cobc`) verification suite for `faber-emit-cobol`.

Verifies:
1. Strict zero-warning lowering (`faber check --lower --deny-warnings`).
2. Native CLIF build (`faber build --target clif`), capability handshake, and
   live `faber targets` discovery (`cobol available=yes`).
3. Golden parity on `sum_and_floor.fab` against the checked-in `sum_and_floor.cob`.
4. Differential parity on all 27 ported fixtures (`cobol/tests/fixtures/*.fab`):
   emit COBOL via live `faber emit --target cobol`, compile with
   `cobc -x -free -Wall`, run the native executable, run `faber run --no-package`,
   and verify exact stdout and normalized exit status (including trapping cases
   and `callable_exit` nonzero exit codes).
5. Structured JSON refusal parity (exit code 2, `kind: "refusal"`, expected
   issue family and construct shape) on unsupported constructs.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EMITTER = ROOT / "src" / "main.fab"
FIXTURES = ROOT / "tests" / "fixtures"
FABER = os.environ.get("FABER", "faber")
COBC = os.environ.get("COBC", "cobc")
HEADER_RE = re.compile(r"\(header\s+(\d+)\s+\d+\)")
STALE_HIR_HEADER = "(header 169 8636301201451487047)"

# Inline source refusal checks mirroring the COBOL target's refusal contract.
INLINE_REFUSALS = [
    (
        "range_lane",
        '+++ toml\nlocale = "en"\n+++ faber\nmain {\n    for range 0 ‥ 4 thread lane let i { let signed z ← i }\n}\n',
        "cobol_target_unsupported_not_yet",
        "thread lane",
    ),
    (
        "lockstep_lane",
        '+++ toml\nlocale = "en"\n+++ faber\nmain {\n    for from [1, 2] with [3, 4] at [i] thread lane let x with y { let signed z ← x + y }\n}\n',
        "cobol_target_unsupported",
        "thread lane",
    ),
    (
        "space_decl",
        '+++ toml\nlocale = "en"\n+++ faber\nspace Grid {\n    axis size x ∈ [1, 2]\n}\nmain {\n    print 0\n}\n',
        "cobol_target_unsupported_not_yet",
        "space",
    ),
    (
        "targeted_break",
        '+++ toml\nlocale = "en"\n+++ faber\nmain {\n    for exclusive 3 at [i] {\n        for exclusive 3 at [j] {\n            if j ≡ 1 then break at [i]\n        }\n    }\n}\n',
        "cobol_target_unsupported_not_yet",
        "targeted break",
    ),
    (
        "targeted_continue",
        '+++ toml\nlocale = "en"\n+++ faber\nmain {\n    for exclusive 3 at [i] {\n        for exclusive 3 at [j] {\n            if j ≡ 1 then continue at [i]\n        }\n    }\n}\n',
        "cobol_target_unsupported_not_yet",
        "targeted continue",
    ),
    (
        "float_local",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let f64 x ← 1.5\n    print x\n}\n",
        "cobol_target_unsupported_not_yet",
        "float",
    ),
    (
        "list_local",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let list<int> xs ← [1, 2, 3]\n    print xs\n}\n",
        "cobol_target_unsupported_not_yet",
        "list",
    ),
    (
        "map_local",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let map<string, int> m ← {}\n    print m\n}\n",
        "cobol_target_unsupported_not_yet",
        "map",
    ),
    (
        "wrapping_64",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    mut wrapping<u64> x ← 1\n    x ← x + 1\n    print x\n}\n",
        "cobol_target_unsupported_not_yet",
        "64-bit wrapping integer",
    ),
    (
        "shared_record_binding",
        "+++ toml\nlocale = \"en\"\n+++ faber\nclass Pair { mut int a\n mut int b }\nmain {\n    mut Pair p ← Pair { a ← 1, b ← 2 }\n    mut Pair q ← p\n    print q.a\n}\n",
        "cobol_target_unsupported_not_yet",
        "struct shared by assignment",
    ),
    (
        "shared_record_arg",
        "+++ toml\nlocale = \"en\"\n+++ faber\nclass Pair { mut int a }\nfn read_a(Pair p) → int { return p.a }\nmain {\n    mut Pair p ← Pair { a ← 1 }\n    print read_a(p)\n}\n",
        "cobol_target_unsupported_not_yet",
        "struct shared by argument",
    ),
    (
        "decimal_division",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    mut d64 x ← 10.0\n    x ← x / 2.0\n    print x\n}\n",
        "cobol_target_unsupported_not_yet",
        "decimal division",
    ),
    (
        "generic_type_alias",
        "+++ toml\nlocale = \"en\"\n+++ faber\ntype Box<T> = T\nmain {\n    let Box<int> x ← 1\n    print x\n}\n",
        "cobol_target_unsupported_not_yet",
        "generic type alias",
    ),
    (
        "authored_wide_int",
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let i128 x ← 1\n    print x\n}\n",
        "wide_int_width_target_unsupported_not_yet",
        "i128",
    ),
    (
        "no_entry",
        "+++ toml\nlocale = \"en\"\n+++ faber\nfn f(int x) → int { return x + 1 }\n",
        "cobol_target_unsupported_not_yet",
        "module without an entry block",
    ),
]


def emit_via_plugin(plugin_bin: Path, fab_path: Path) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{plugin_bin.parent}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(
        [FABER, "emit", "--target", "cobol", str(fab_path)],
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


def run_cobol(code: str, tmpdir: Path, serial: int) -> tuple[int, str, str]:
    stem = f"fcob-{os.getpid()}-{serial}"
    src = tmpdir / f"{stem}.cob"
    exe = tmpdir / stem
    src.write_text(code, encoding="utf-8")
    comp = subprocess.run(
        [COBC, "-x", "-free", "-Wall", "-o", str(exe), str(src)],
        capture_output=True,
        text=True,
    )
    if comp.returncode != 0:
        raise AssertionError(f"cobc -x -free -Wall failed:\n{comp.stderr}\n--- source ---\n{code}")
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
    return run.returncode, run.stdout, run.stderr


def run_faber(fab_path: Path) -> tuple[int, str, str]:
    proc = subprocess.run(
        [FABER, "run", "--no-package", str(fab_path)],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def verify_golden_sum_and_floor(plugin_bin: Path) -> None:
    fab = FIXTURES / "sum_and_floor.fab"
    golden = (FIXTURES / "sum_and_floor.cob").read_text(encoding="utf-8")
    rc, code, err = emit_via_plugin(plugin_bin, fab)
    if rc != 0:
        raise AssertionError(f"sum_and_floor emit failed (rc={rc}):\n{err}")
    if code != golden:
        # Show first differing line for quick diagnosis.
        got_lines = code.splitlines()
        want_lines = golden.splitlines()
        for i, (g, w) in enumerate(zip(got_lines, want_lines), 1):
            if g != w:
                raise AssertionError(
                    f"sum_and_floor.cob mismatch at line {i}:\n  got : {g!r}\n  want: {w!r}"
                )
        raise AssertionError(
            f"sum_and_floor.cob length mismatch: got {len(got_lines)} lines, want {len(want_lines)}"
        )


def verify_fixtures(plugin_bin: Path, tmpdir: Path) -> int:
    ran = 0
    for idx, fab in enumerate(sorted(FIXTURES.glob("*.fab"))):
        rc, code, err = emit_via_plugin(plugin_bin, fab)
        if rc != 0:
            raise AssertionError(f"{fab.name}: emit failed (rc={rc}):\n{err}")
        cob_rc, cob_out, cob_err = run_cobol(code, tmpdir, idx)

        if fab.name == "exact_widened_range_order.fab":
            # Compare against the fixture's pinned expected stdout: its step
            # advances one past i128::MAX before exiting, which FABER-WIDE handles
            # in 45-digit exact decimal arithmetic.
            text = fab.read_text(encoding="utf-8")
            _, expected = text.split("\n+++ text stdout\n", 1)
            expected = expected.rstrip("\n") + "\n"
            if cob_rc != 0 or cob_out != expected:
                raise AssertionError(
                    f"{fab.name}: expected rc=0 stdout={expected!r}, got rc={cob_rc} stdout={cob_out!r} stderr={cob_err!r}"
                )
            print(f"ok   fixture/{fab.name} (ok, {len(cob_out.splitlines())} lines, pinned stdout)")
            ran += 1
            continue

        fab_rc, fab_out, fab_err = run_faber(fab)

        if cob_out != fab_out:
            raise AssertionError(
                f"{fab.name}: stdout mismatch:\n--- cobol ---\n{cob_out!r}\n--- faber run ---\n{fab_out!r}"
            )
        # Exact exit code check for callable_exit; normalized zero/nonzero check for traps.
        if fab.name == "callable_exit.fab":
            if cob_rc != fab_rc:
                raise AssertionError(f"{fab.name}: exit code {cob_rc} != faber run {fab_rc}")
        else:
            if (cob_rc == 0) != (fab_rc == 0):
                raise AssertionError(
                    f"{fab.name}: exit status mismatch: cobol={cob_rc} ({cob_err.strip()!r}) vs faber={fab_rc} ({fab_err.strip()!r})"
                )
        status = "trap" if cob_rc != 0 else "ok"
        print(f"ok   fixture/{fab.name} ({status}, {len(cob_out.splitlines())} lines)")
        ran += 1
    return ran


def emit_schema_probe() -> tuple[str, int]:
    hir = subprocess.run(
        [FABER, "emit", "--target", "hir", "--no-package", "-"],
        input="main {}\n",
        capture_output=True,
        text=True,
    )
    if hir.returncode != 0:
        raise AssertionError(f"hir emit failed for schema probe:\n{hir.stderr}")
    match = HEADER_RE.search(hir.stdout)
    if match is None:
        raise AssertionError(f"missing (header <version> <hash>) in HIR probe:\n{hir.stdout[:200]}")
    return hir.stdout, int(match.group(1))


def verify_stale_schema_refusal(plugin_bin: Path, probe_hir: str) -> None:
    stale_hir, count = HEADER_RE.subn(STALE_HIR_HEADER, probe_hir, count=1)
    assert count == 1 and stale_hir != probe_hir, "failed to substitute HIR header for stale-schema probe"
    proc = subprocess.run(
        [str(plugin_bin), "emit", "-"],
        input=stale_hir,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 2 or proc.stdout != "":
        raise AssertionError(
            f"stale_schema: expected exit 2 with empty stdout, got rc={proc.returncode}\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    rec = json.loads(proc.stderr.strip().splitlines()[-1])
    if (
        rec.get("kind") != "refusal"
        or rec.get("issue") != "cobol_schema_error"
        or rec.get("category") != "schema"
        or rec.get("shape") != "hir-schema"
    ):
        raise AssertionError(f"stale_schema: unexpected refusal payload: {rec}")
    print("ok   refusal/stale_schema_169 (issue=cobol_schema_error, category=schema, shape='hir-schema')")


def verify_inline_refusals(plugin_bin: Path, tmpdir: Path) -> int:
    count = 0
    for name, source, exp_issue, exp_shape_sub in INLINE_REFUSALS:
        if source is None:
            continue
        p = tmpdir / f"{name}.fab"
        p.write_text(source, encoding="utf-8")
        rc, out, err = emit_direct(plugin_bin, p)
        if rc != 2:
            raise AssertionError(f"inline/{name}: expected exit 2, got {rc}\nstdout={out}\nstderr={err}")
        rec = json.loads(err.strip().splitlines()[-1])
        if rec.get("kind") != "refusal" or rec.get("issue") != exp_issue or exp_shape_sub not in rec.get("shape", ""):
            raise AssertionError(f"inline/{name}: expected ({exp_issue}, {exp_shape_sub!r}), got {rec}")
        print(f"ok   refusal/{name} (issue={rec['issue']}, shape={rec['shape']!r})")
        count += 1
    return count


INLINE_EXECUTABLES = [
    (
        "recursion_and_repository",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "fn fact(int n) → int {\n"
            "    if n ≼ 1 { return 1 }\n"
            "    return n * fact(n - 1)\n"
            "}\n"
            "main {\n"
            "    print fact(5)\n"
            "}\n"
        ),
    ),
    (
        "optional_integers_and_extrema",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "fn bump(int ∪ none x) → int ∪ none {\n"
            "    if x ⊨ none { return null }\n"
            "    return (x coalesce 0) + 10\n"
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
            "    print a ⊭ none\n"
            "    print b ⊨ none\n"
            "    let int ∪ none hi ← reduce via max from 3 … 7\n"
            "    let int ∪ none lo ← reduce via min from 3 … 7\n"
            "    let int ∪ none empty_hi ← reduce via max exclusive 0\n"
            "    let int ∪ none fst ← reduce via first inclusive 3 let k { return k ≻ 1 }\n"
            "    print hi\n"
            "    print lo\n"
            "    print empty_hi\n"
            "    print fst\n"
            "}\n"
        ),
    ),
    (
        "lockstep_and_for_guards",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "main {\n"
            "    mut int acc ← 0\n"
            "    for range 1 … 5 with 10 … 14 let a with b {\n"
            "        acc ← acc + a * b\n"
            "    }\n"
            "    print acc\n"
            "    print reduce via sum from 1 … 5 with 10 … 14 let a with b { return a * b }\n"
            "    mut int filtered ← 0\n"
            "    for range 1 … 10 let x while x ≼ 6 if x % 2 ≡ 0 {\n"
            "        filtered ← filtered + x\n"
            "    }\n"
            "    print filtered\n"
            "}\n"
        ),
    ),
    (
        "write_and_print_lines",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "main {\n"
            "    write \"a\"\n"
            "    write \"b\"\n"
            "    print \"c\"\n"
            "}\n"
        ),
    ),
    (
        "reduction_first_full_eval",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "main {\n"
            "    print reduce via first from -1 … 1 let k { return k ≡ -1 or (1 / k) ≻ 0 }\n"
            "}\n"
        ),
    ),
    (
        "reduction_any_full_eval",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "main {\n"
            "    print reduce via any from -1 … 1 let k { return k ≡ -1 or (1 / k) ≻ 0 }\n"
            "}\n"
        ),
    ),
    (
        "reduction_all_full_eval",
        (
            "+++ toml\nlocale = \"en\"\n+++ faber\n"
            "main {\n"
            "    print reduce via all from -1 … 1 let k { return k ≢ -1 and (1 / k) ≻ 0 }\n"
            "}\n"
        ),
    ),
]


def verify_direct_decimal_store_bounds(plugin_bin: Path, tmpdir: Path) -> None:
    """Verify direct d64 literal stores are rounded and range-checked at runtime."""
    base_src = (
        "+++ toml\nlocale = \"en\"\n+++ faber\n"
        "main {\n    let d64 x ← 1.0\n    print x\n}\n"
    )
    p = tmpdir / "dec_direct_base.fab"
    p.write_text(base_src, encoding="utf-8")
    hir = subprocess.run([FABER, "emit", "--target", "hir", "--no-package", str(p)], capture_output=True, text=True)
    assert hir.returncode == 0, hir.stderr
    # Inject a direct out-of-range d64 literal (`99999999999.0`) into the HIR
    # and confirm the emitted COBOL traps instead of silently truncating.
    oob_hir = hir.stdout.replace('(float-text 1 "1.0")', '(float-text 99999999999.0 "99999999999.0")')
    if oob_hir == hir.stdout:
        oob_hir = hir.stdout.replace('"1.0"', '"99999999999.0"')
    assert oob_hir != hir.stdout, "expected 1.0 literal in HIR"
    emit = subprocess.run([str(plugin_bin), "emit", "-"], input=oob_hir, capture_output=True, text=True)
    assert emit.returncode == 0, emit.stderr
    cob_rc, _, cob_err = run_cobol(emit.stdout, tmpdir, 9999)
    if cob_rc == 0:
        raise AssertionError(f"direct out-of-range d64 store failed to trap: stderr={cob_err!r}")


def verify_inline_executables(plugin_bin: Path, tmpdir: Path) -> int:
    count = 0
    for idx, (name, source) in enumerate(INLINE_EXECUTABLES, 1000):
        p = tmpdir / f"{name}.fab"
        p.write_text(source, encoding="utf-8")
        rc, code, err = emit_via_plugin(plugin_bin, p)
        if rc != 0:
            raise AssertionError(f"inline_exec/{name}: emit failed (rc={rc}):\n{err}")
        if name == "recursion_and_repository":
            own = code.split("FUNCTION-ID. F-FACT.", 1)[1].split("END FUNCTION F-FACT.", 1)[0]
            if "REPOSITORY" in own:
                raise AssertionError(f"recursion_and_repository: F-FACT must not list itself in REPOSITORY:\n{own}")
        cob_rc, cob_out, cob_err = run_cobol(code, tmpdir, idx)
        fab_rc, fab_out, fab_err = run_faber(p)
        if cob_out != fab_out or (cob_rc == 0) != (fab_rc == 0):
            raise AssertionError(
                f"inline_exec/{name}: mismatch cobol=({cob_rc}, {cob_out!r}, {cob_err!r}) vs faber=({fab_rc}, {fab_out!r}, {fab_err!r})"
            )
        print(f"ok   inline/{name} ({len(cob_out.splitlines())} lines)")
        count += 1
    return count


def main() -> int:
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
        plugin_bin = out_dir / "faber-emit-cobol"
        if not plugin_bin.exists():
            sys.stderr.write(f"expected built binary at {plugin_bin}\n")
            return 1
        print(f"ok   CLIF build ({plugin_bin.name})")

        caps_proc = subprocess.run([str(plugin_bin), "capabilities"], capture_output=True, text=True)
        assert caps_proc.returncode == 0, f"capabilities failed: {caps_proc.stderr}"
        caps = json.loads(caps_proc.stdout)
        assert caps["protocol_version"] == 1
        assert caps["target"] == "cobol"
        assert caps["output_extension"] == "cob"
        assert caps["input_tiers"] == ["hir"]
        probe_hir, expected_hir_schema = emit_schema_probe()
        assert caps["schema_versions"] == {"hir": expected_hir_schema}, (
            f"capability schema {caps['schema_versions']} != host HIR {expected_hir_schema}"
        )
        env = dict(os.environ)
        env["PATH"] = f"{out_dir}{os.pathsep}{env.get('PATH', '')}"
        tgt = subprocess.run([FABER, "targets"], capture_output=True, text=True, env=env)
        assert tgt.returncode == 0 and "cobol available=yes" in tgt.stdout, f"faber targets missed cobol:\n{tgt.stdout}"
        print("ok   capabilities + faber targets discovery")

        verify_golden_sum_and_floor(plugin_bin)
        print("ok   golden parity: sum_and_floor.cob (byte-for-byte identical)")

        work_dir = out_dir / "work"
        work_dir.mkdir()
        ran = verify_fixtures(plugin_bin, work_dir)
        ran_inline = verify_inline_executables(plugin_bin, work_dir)
        verify_direct_decimal_store_bounds(plugin_bin, work_dir)
        print("ok   direct d64 literal out-of-range store traps")
        ref_inline = verify_inline_refusals(plugin_bin, work_dir)
        verify_stale_schema_refusal(plugin_bin, probe_hir)

        print(
            f"\nALL PASSED: golden sum_and_floor.cob, {ran} fixture + {ran_inline} inline differential cobc tests, "
            f"{ref_inline} structured refusals + stale-schema refusal."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
