#!/usr/bin/env python3
"""Verification suite for `faber-emit-fortran` (capabilities, emission, gfortran parity, refusals)."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EMITTER = ROOT / "src" / "main.fab"
FIXTURES = ROOT / "tests" / "fixtures"
FABER = os.environ.get("FABER", "faber")
FABER_LIBRARY_HOME = os.environ.get("FABER_LIBRARY_HOME")
EMITTER_BIN = os.environ.get("FABER_EMIT_FORTRAN_BIN")
HAS_GFORTRAN = shutil.which("gfortran") is not None


def faber_cmd(subcmd: list[str]) -> list[str]:
    if FABER_LIBRARY_HOME:
        return [FABER, subcmd[0], "--library-home", FABER_LIBRARY_HOME, *subcmd[1:]]
    return [FABER, *subcmd]


def emit_hir(fab_path: Path) -> str:
    proc = subprocess.run([FABER, "emit", "--target", "hir", str(fab_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"faber emit --target hir failed for {fab_path}:\n{proc.stderr}")
    return proc.stdout


def run_emitter(args: list[str], stdin_text: str | None = None) -> tuple[int, str, str]:
    if EMITTER_BIN:
        cmd = [EMITTER_BIN, *args]
    else:
        cmd = faber_cmd(["run", str(EMITTER), "--", *args])
    proc = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def run_faber(fab_path: Path) -> str:
    proc = subprocess.run([FABER, "run", str(fab_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"faber run failed for {fab_path}:\n{proc.stderr}")
    return proc.stdout


def run_gfortran(f90_code: str, tmpdir: Path, name: str) -> str:
    src = tmpdir / f"{name}.f90"
    exe = tmpdir / name
    src.write_text(f90_code)
    comp = subprocess.run(["gfortran", "-std=f2008", str(src), "-o", str(exe)], capture_output=True, text=True)
    if comp.returncode != 0:
        raise AssertionError(f"gfortran compile failed for {name}:\n{comp.stderr}\n{f90_code}")
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    if run.returncode != 0:
        raise AssertionError(f"fortran binary failed for {name}:\n{run.stderr}")
    return run.stdout


def main() -> int:
    # 1. Capabilities handshake
    rc, cap_out, cap_err = run_emitter(["capabilities"])
    assert rc == 0, f"capabilities failed rc={rc}: {cap_err}"
    cap = json.loads(cap_out)
    assert cap["protocol_version"] == 1
    assert cap["target"] == "fortran"
    assert cap["output_extension"] == "f90"
    assert cap["input_tiers"] == ["hir"]
    assert isinstance(cap.get("schema_versions", {}).get("hir"), int)
    print("PASS capabilities handshake")

    with tempfile.TemporaryDirectory() as tmp_str:
        tmpdir = Path(tmp_str)

        # 2. Run fixtures
        for fab in sorted((FIXTURES / "run").glob("*.fab")):
            hir = emit_hir(fab)
            rc, f90_code, err = run_emitter(["emit"], hir)
            assert rc == 0, f"{fab.name} failed rc={rc}: {err}"
            assert "program main" in f90_code and "end program main" in f90_code, f90_code
            if HAS_GFORTRAN:
                got = run_gfortran(f90_code, tmpdir, fab.stem)
                want = run_faber(fab)
                assert got == want, f"parity mismatch for {fab.name}: got {got!r}, want {want!r}"
            print(f"PASS run fixture: {fab.name}")

        # 3. Reject fixtures
        for fab in sorted((FIXTURES / "reject").glob("*.fab")):
            hir = emit_hir(fab)
            rc, out, err = run_emitter(["emit"], hir)
            assert rc == 2 and out == "", f"{fab.name} expected rc=2, got rc={rc} out={out!r} err={err!r}"
            json_lines = [line for line in err.splitlines() if line.strip().startswith("{")]
            assert json_lines, f"missing JSON refusal for {fab.name}: {err!r}"
            rec = json.loads(json_lines[-1])
            assert rec["kind"] == "refusal" and rec["target"] == "fortran", rec
            print(f"PASS reject fixture: {fab.name} -> {rec['shape']}")

        # 4. Incompatible schema / shape refusals (stale 169 kept intentionally)
        sample_hir = emit_hir(FIXTURES / "run" / "arithmetic.fab")
        hir_schema = cap["schema_versions"]["hir"]
        import re
        hdr = re.search(r"\(header (\d+) (\d+)\)", sample_hir)
        assert hdr and int(hdr.group(1)) == hir_schema, f"capability schema {hir_schema} != host header {hdr and hdr.group(0)}"
        for label, bad_header in [
            ("stale_schema_169", "(header 169 8636301201451487047)"),
            ("bad_shape", f"(header {hir_schema} 999)"),
        ]:
            mutated = sample_hir.replace(hdr.group(0), bad_header, 1)
            rc, out, err = run_emitter(["emit"], mutated)
            assert rc == 2 and out == "", f"{label} expected rc=2, got rc={rc} out={out!r} err={err!r}"
            json_lines = [line for line in err.splitlines() if line.strip().startswith("{")]
            assert json_lines, f"missing JSON refusal for {label}: {err!r}"
            rec = json.loads(json_lines[-1])
            assert rec["kind"] == "refusal" and rec["issue"] == "fortran_schema_error" and rec["target"] == "fortran", rec
            print(f"PASS reject header: {label} -> {rec['message']}")

    print(f"ALL PASS (gfortran={'yes' if HAS_GFORTRAN else 'skipped - not installed'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
