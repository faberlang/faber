#!/usr/bin/env python3
"""Parity and live `odin run` verification suite for `faber-emit-odin`."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parents[1]
LIBRARY_HOME = REPO_ROOT / "native"
EMITTER = ROOT / "src" / "main.fab"
FIXTURES = ROOT / "tests" / "fixtures"
FABER = os.environ.get("FABER", "faber")
HAS_ODIN = shutil.which("odin") is not None
HEADER_RE = re.compile(r"\(header\s+(\d+)\s+(\d+)\)")


def expected_hir_schema() -> int:
    envelope = (REPO_ROOT / "native" / "norma" / "src" / "hir" / "envelope.fab").read_text(encoding="utf-8")
    match = re.search(r"fn\s+schema_version\(\)\s*→\s*signed\s*\{\s*return\s+(\d+)\s*\}", envelope)
    assert match is not None, "could not read schema_version() from native/norma/src/hir/envelope.fab"
    return int(match.group(1))


def emit_hir(fab_path: Path) -> str:
    proc = subprocess.run(
        [FABER, "emit", "--target", "hir", str(fab_path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"faber emit --target hir failed for {fab_path}:\n{proc.stderr}")
    return proc.stdout


def run_emitter(args: list[str], stdin_text: str | None = None) -> tuple[int, str, str]:
    proc = subprocess.run(
        [FABER, "run", "--library-home", str(LIBRARY_HOME), str(EMITTER), "--", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_faber(fab_path: Path) -> str:
    proc = subprocess.run([FABER, "run", str(fab_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"faber run failed for {fab_path}:\n{proc.stderr}")
    return proc.stdout


def run_odin(odin_code: str, tmpdir: Path, name: str) -> str:
    out_file = tmpdir / f"{name}.odin"
    out_file.write_text(odin_code)
    proc = subprocess.run(["odin", "run", str(out_file), "-file"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"odin run failed for {name}:\n{proc.stderr}\n{odin_code}")
    return proc.stdout


def main() -> int:
    # 1. Capabilities handshake
    rc, cap_out, cap_err = run_emitter(["capabilities"])
    assert rc == 0, f"capabilities failed rc={rc}: {cap_err}"
    cap = json.loads(cap_out)
    assert cap["protocol_version"] == 1
    assert cap["target"] == "odin"
    assert cap["input_tiers"] == ["hir"]
    hir_schema = expected_hir_schema()
    assert cap["schema_versions"] == {"hir": hir_schema}, cap
    print("PASS capabilities handshake")

    with tempfile.TemporaryDirectory() as tmp_str:
        tmpdir = Path(tmp_str)

        # 2. Run fixtures
        for fab in sorted((FIXTURES / "run").glob("*.fab")):
            hir = emit_hir(fab)
            rc, odin_code, err = run_emitter(["emit"], hir)
            assert rc == 0, f"{fab.name} failed rc={rc}: {err}"
            golden = fab.with_suffix(".odin")
            if golden.exists():
                assert odin_code == golden.read_text(), f"golden mismatch for {fab.name}"
            if HAS_ODIN:
                assert run_odin(odin_code, tmpdir, fab.stem) == run_faber(fab)
            print(f"PASS run fixture: {fab.name}")

        # 3. Reject fixtures
        expected_rejects = {
            "bool_print.fab": "printing a boolean",
            "conditional.fab": "conditional",
            "float_print.fab": "float literal",
            "function.fab": "function declaration",
            "list_type.fab": "list type",
            "text_concat.fab": "arithmetic on a variable or text (exact model pending)",
        }
        for fab in sorted((FIXTURES / "reject").glob("*.fab")):
            hir = emit_hir(fab)
            rc, out, err = run_emitter(["emit"], hir)
            assert rc != 0 and out == "", f"{fab.name} unexpectedly succeeded"
            json_lines = [line for line in err.splitlines() if line.strip().startswith("{")]
            assert json_lines, f"missing JSON refusal for {fab.name}: {err!r}"
            rec = json.loads(json_lines[-1])
            assert rec["kind"] == "refusal", rec
            assert rec["shape"] == expected_rejects[fab.name], rec
            print(f"PASS reject fixture: {fab.name} -> {rec['shape']}")

        # 3b. Active-schema contract refusals (stale 169, bad shape, targeted jumps, space)
        range_hir = emit_hir(FIXTURES / "run" / "range_bindings.fab")
        range_hdr = HEADER_RE.search(range_hir)
        assert range_hdr is not None and int(range_hdr.group(1)) == hir_schema, (
            f"expected active schema {hir_schema} header in emitted HIR, got {range_hdr and range_hdr.group(0)}"
        )
        stale_hir = range_hir.replace(range_hdr.group(0), "(header 169 8636301201451487047)", 1)
        rc, out, err = run_emitter(["emit"], stale_hir)
        assert rc == 65 and out == "", f"stale 169 unexpectedly accepted: rc={rc} err={err}"
        rec = json.loads([line for line in err.splitlines() if line.strip().startswith("{")][-1])
        assert rec["category"] == "schema" and rec["shape"] == "hir", rec
        print("PASS reject stale schema 169 header")

        bad_shape_hir = range_hir.replace(
            range_hdr.group(0), f"(header {hir_schema} 9999999999999999999)", 1
        )
        rc, out, err = run_emitter(["emit"], bad_shape_hir)
        assert rc == 65 and out == "", f"bad shape unexpectedly accepted: rc={rc} err={err}"
        rec = json.loads([line for line in err.splitlines() if line.strip().startswith("{")][-1])
        assert rec["category"] == "schema" and rec["shape"] == "hir", rec
        print("PASS reject bad shape hash")

        contract_rejects = {
            "targeted_break": (
                "main {\n    for exclusive 3 at [i] {\n        for exclusive 2 at [j] {\n"
                "            break at [i]\n        }\n    }\n}\n",
                "targeted loop break",
            ),
            "targeted_continue": (
                "main {\n    for exclusive 3 at [i] {\n        for exclusive 2 at [j] {\n"
                "            continue at [i]\n        }\n    }\n}\n",
                "targeted loop continue",
            ),
            "space_decl": (
                "space Grid {\n    axis size x ∈ [1, 2]\n}\nmain {}\n",
                "space declaration",
            ),
        }
        for name, (src, expected_shape) in contract_rejects.items():
            fab = tmpdir / f"{name}.fab"
            fab.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n' + src)
            hir = emit_hir(fab)
            rc, out, err = run_emitter(["emit"], hir)
            assert rc == 2 and out == "", f"{name} unexpected rc={rc} err={err}"
            rec = json.loads([line for line in err.splitlines() if line.strip().startswith("{")][-1])
            assert rec["kind"] == "refusal" and rec["shape"] == expected_shape, rec
            print(f"PASS contract reject: {name} -> {rec['shape']}")

        # 4. Exact-int, reduction, and range-walk cases
        extra_runs = {
            "exact_i64_plus_1": "main {\n    print 9223372036854775807 + 1\n}\n",
            "reductions": (
                "main {\n"
                "    print reduce via sum exclusive -3\n"
                "    print reduce via product inclusive 0\n"
                "    print reduce via sum inclusive 0 let k { return 7 }\n"
                "    print reduce via product from 3 … 1 step 2 let k { return k * k }\n"
                "    print reduce via count exclusive 5\n"
                "    print 1 + (reduce via sum exclusive 3)\n"
                '    print "first", (reduce via sum exclusive 3)\n'
                "}\n"
            ),
            "range_walks": (
                "main {\n"
                "    let int n ← 4\n"
                "    for exclusive n let i { print i }\n"
                "    for inclusive 0 let j { print j }\n"
                "    for range 10 … 0 step 5 let k { print k }\n"
                "    for exclusive 2, inclusive 1 let a, b { print a, b }\n"
                "    for exclusive 3 with inclusive 2 at [idx] let x with y { print idx, x, y }\n"
                "}\n"
            ),
            "odin_words_and_prefixes": (
                "main {\n"
                "    let int proc ← 1\n"
                '    let string context ← "x"\n'
                "    let int l_n ← 2\n"
                "    let int n ← 3\n"
                "    print proc, context, l_n, n\n"
                "}\n"
            ),
            "reduction_scope_restore": (
                "main {\n"
                "    let int k ← 9\n"
                "    print reduce via sum inclusive 0 let k { return k }\n"
                "    print k\n"
                "}\n"
            ),
            "lockstep_explicit_descending": (
                "main {\n"
                "    for range 10 … 0 step 5 with 3 … 1 let i with j {\n"
                "        print i, j\n"
                "    }\n"
                "}\n"
            ),
        }
        for name, src in extra_runs.items():
            fab = tmpdir / f"{name}.fab"
            fab.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n' + src)
            hir = emit_hir(fab)
            rc, odin_code, err = run_emitter(["emit"], hir)
            assert rc == 0, f"{name} failed rc={rc}: {err}"
            if name == "lockstep_explicit_descending":
                assert "r0_magnitude: u64 = u64(r0_step)" in odin_code, odin_code
                assert "iteration sources must have equal length" in odin_code, odin_code
            if HAS_ODIN:
                assert run_odin(odin_code, tmpdir, name) == run_faber(fab)
            print(f"PASS extra run: {name}")

        # 5. Lockstep dynamic length mismatch traps before body
        mismatch_fab = tmpdir / "lockstep_mismatch.fab"
        mismatch_fab.write_text(
            '+++ toml\nlocale = "en"\n\n+++ faber\n'
            "main {\n"
            "    let int n ← 3\n"
            "    for exclusive n with inclusive n let i with j {\n"
            "        print i, j\n"
            "    }\n"
            "}\n"
        )
        hir = emit_hir(mismatch_fab)
        rc, mismatch_odin, err = run_emitter(["emit"], hir)
        assert rc == 0, f"lockstep_mismatch failed rc={rc}: {err}"
        assert "iteration sources must have equal length" in mismatch_odin, mismatch_odin
        if HAS_ODIN:
            out_file = tmpdir / "lockstep_mismatch.odin"
            out_file.write_text(mismatch_odin)
            proc = subprocess.run(
                ["odin", "run", str(out_file), "-file"], capture_output=True, text=True
            )
            assert proc.returncode != 0, "expected lockstep mismatch to trap"
            assert "iteration sources must have equal length" in proc.stderr, proc.stderr
        print("PASS lockstep mismatch trap")

        # 6. Native CLIF build verification
        build_dir = tmpdir / "clif-bin"
        build_proc = subprocess.run(
            [
                FABER,
                "build",
                "--library-home",
                str(LIBRARY_HOME),
                "--target",
                "clif",
                str(EMITTER),
                "-o",
                str(build_dir),
            ],
            capture_output=True,
            text=True,
        )
        assert build_proc.returncode == 0, f"clif build failed:\n{build_proc.stderr}"
        native_bin = build_dir / "faber-emit-odin"
        assert native_bin.exists(), f"missing compiled binary at {native_bin}"
        cap_proc = subprocess.run(
            [str(native_bin), "capabilities"], capture_output=True, text=True
        )
        assert cap_proc.returncode == 0, f"native capabilities failed: {cap_proc.stderr}"
        assert json.loads(cap_proc.stdout)["target"] == "odin"
        scalars_hir = emit_hir(FIXTURES / "run" / "scalars.fab")
        emit_proc = subprocess.run(
            [str(native_bin), "emit"], input=scalars_hir, capture_output=True, text=True
        )
        assert emit_proc.returncode == 0, f"native emit failed: {emit_proc.stderr}"
        assert emit_proc.stdout == (FIXTURES / "run" / "scalars.odin").read_text()
        print("PASS native CLIF binary")

    print("ALL ODIN EMITTER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
