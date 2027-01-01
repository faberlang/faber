#!/usr/bin/env python3
"""Parity and live `cbmbasic` verification suite for `faber-emit-basic`."""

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
_EMITTER_BIN = os.environ.get("EMITTER_BIN")
_CBM = os.environ.get("CBMBASIC") or shutil.which("cbmbasic")
CBM = Path(_CBM) if _CBM else None

MARK = re.compile(r"^#\s*diffcheck:\s*(run|trap)\s*$", re.M)
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
INTEGER = re.compile(r"^-?\d+$")

def expected_hir_schema() -> int:
    envelope = (ROOT.parents[1] / "native" / "norma" / "src" / "hir" / "envelope.fab").read_text(encoding="utf-8")
    match = re.search(r"fn\s+schema_version\(\)\s*→\s*signed\s*\{\s*return\s+(\d+)\s*\}", envelope)
    assert match is not None, "could not read schema_version() from native/norma/src/hir/envelope.fab"
    return int(match.group(1))


EXPECTED_REJECTS = {
    "authored_i64_reject.fab": ("unsupported", "integer width I64 exceeds the 32-bit BASIC float mantissa"),
    "float_to_int.fab": ("not_yet", "failable conversion of a float to int"),
    "kernel_out_buffer.fab": ("not_yet", "by-reference parameter"),
    "kernel_reduce.fab": ("not_yet", "collection operation Sum"),
    "narrowing_convert.fab": ("not_yet", "type conversion"),
    "recursive_cycle.fab": ("unsupported", "recursion (CYCLE -> CYCLE)"),
    "recursive_factorial.fab": ("unsupported", "recursion (FACTORIAL -> FACTORIAL)"),
    "sized_decrement.fab": ("not_yet", "store check of a sized integer"),
    "sized_increment.fab": ("not_yet", "store check of a sized integer"),
    "tensor_print.fab": ("not_yet", "type tensor value"),
    "tensor_rank3.fab": ("not_yet", "tensor of rank 3"),
    "tensor_reduce.fab": ("not_yet", "collection operation Sum"),
    "tensor_shared_param.fab": ("not_yet", "element write to a tensor that is shared"),
    "text_non_ascii.fab": ("unsupported", "text literal outside printable ASCII without quotes"),
}


def same(a: str, b: str) -> bool:
    a, b = a.strip(), b.strip()
    if INTEGER.match(a) and INTEGER.match(b):
        return int(a) == int(b)
    try:
        na, nb = float(a), float(b)
    except ValueError:
        return a == b
    return abs(na - nb) <= 1e-6 * max(1.0, abs(na), abs(nb))


def basic_lines(out: str) -> list[str]:
    lines = [ANSI.sub("", ln).replace("\r", "") for ln in out.split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def emit_bundle(fab_path: Path) -> str:
    hir = subprocess.run(
        [FABER, "emit", "--target", "hir", str(fab_path)],
        capture_output=True,
        text=True,
    )
    if hir.returncode != 0:
        raise AssertionError(f"faber emit --target hir failed for {fab_path}:\n{hir.stderr}")
    mir = subprocess.run(
        [FABER, "emit", "--target", "mir", str(fab_path)],
        capture_output=True,
        text=True,
    )
    if mir.returncode != 0:
        raise AssertionError(f"faber emit --target mir failed for {fab_path}:\n{mir.stderr}")
    return hir.stdout + "\n" + mir.stdout


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp_str:
        tmpdir = Path(tmp_str)

        # 1. Use a supplied native binary when the caller already performed the
        # package build.  Current package builds name the artifact after the
        # package (`faber-emit-basic`), while older compilers used `main`.
        if _EMITTER_BIN:
            native_bin = Path(_EMITTER_BIN)
        else:
            build_dir = tmpdir / "clif-bin"
            build_proc = subprocess.run(
                [FABER, "build", "--target", "clif", str(EMITTER), "-o", str(build_dir)],
                capture_output=True,
                text=True,
            )
            assert build_proc.returncode == 0, f"clif build failed:\n{build_proc.stderr}"
            native_bin = build_dir / "main"
            if not native_bin.exists() and build_dir.is_dir():
                candidates = [p for p in build_dir.iterdir() if p.is_file() and os.access(p, os.X_OK)]
                if len(candidates) == 1:
                    native_bin = candidates[0]
        assert native_bin.exists(), f"missing compiled binary at {native_bin}"

        for label, cmd in [
            ("native", [str(native_bin), "capabilities"]),
            ("jit", [FABER, "run", str(EMITTER), "--", "capabilities"]),
        ]:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            assert proc.returncode == 0, f"{label} capabilities failed: {proc.stderr}"
            cap = json.loads(proc.stdout)
            assert cap["protocol_version"] == 1
            assert cap["target"] == "basic"
            assert cap["output_extension"] == "bas"
            assert cap["input_tiers"] == ["hir", "mir"]
            assert cap.get("schema_versions", {}).get("hir") == expected_hir_schema(), cap
            assert cap.get("schema_versions", {}).get("mir") == 2
            assert "mir_options" not in cap
        print("PASS capabilities handshake (native + JIT)")

        # 2. Verify every fixture in tests/fixtures/.
        run_count = trap_count = reject_count = special_count = 0
        for fab in sorted(FIXTURES.glob("*.fab")):
            src = fab.read_text()
            marked = MARK.search(src)
            bundle = emit_bundle(fab)
            em = subprocess.run(
                [str(native_bin), "emit", "-"],
                input=bundle,
                capture_output=True,
                text=True,
            )

            if fab.name == "list_sum.fab":
                assert em.returncode == 0, f"list_sum.fab failed: {em.stderr}"
                assert "MID$(STR$(3)" in em.stdout, em.stdout
                assert "PRINT " in em.stdout, em.stdout
                assert "DIM" not in em.stdout, em.stdout
                special_count += 1
                print(f"PASS special fixture: {fab.name} (const length, no DIM)")
                continue

            if not marked:
                assert fab.name in EXPECTED_REJECTS, f"unexpected unmarked fixture: {fab.name}"
                exp_cat, exp_prefix = EXPECTED_REJECTS[fab.name]
                assert em.returncode == 2 and em.stdout == "", (
                    f"{fab.name} expected refusal rc=2, got rc={em.returncode} stdout={em.stdout!r} stderr={em.stderr!r}"
                )
                json_lines = [ln for ln in em.stderr.splitlines() if ln.strip().startswith("{")]
                assert json_lines, f"missing JSON refusal for {fab.name}: {em.stderr!r}"
                rec = json.loads(json_lines[-1])
                assert rec["kind"] == "refusal", rec
                assert rec["target"] == "basic", rec
                assert rec["category"] == exp_cat, (fab.name, rec)
                assert rec["shape"].startswith(exp_prefix), (fab.name, rec)
                reject_count += 1
                print(f"PASS reject fixture: {fab.name} -> [{rec['category']}] {rec['shape']}")
                continue

            mode = marked.group(1)
            assert em.returncode == 0, f"{fab.name} emit failed rc={em.returncode}: {em.stderr}"
            # Verify line length & numbering limits.
            for line in em.stdout.splitlines():
                assert len(line) <= 80, f"{fab.name}: BASIC line > 80 chars: {line!r}"

            if CBM is not None and CBM.exists():
                bas_path = tmpdir / f"{fab.stem}.bas"
                bas_path.write_text(em.stdout)
                oracle_path = tmpdir / fab.name
                oracle_path.write_text(
                    "\n".join(ln for ln in src.split("\n") if ln.strip() != "@ kernel")
                )
                got = subprocess.run([str(CBM), str(bas_path)], capture_output=True, text=True, timeout=30)
                want = subprocess.run([FABER, "run", str(oracle_path)], capture_output=True, text=True, timeout=30)
                assert got.returncode == 0, f"{fab.name}: cbmbasic exited {got.returncode}: {got.stderr}"
                basic = basic_lines(got.stdout)
                errored = any("ERROR" in ln for ln in basic)
                expected = want.stdout.split("\n")
                while expected and not expected[-1]:
                    expected.pop()
                if mode == "trap":
                    assert want.returncode != 0 and errored, (
                        f"{fab.name}: expected trap; faber={want.returncode}, basic_err={errored}, basic={basic}"
                    )
                    basic = [ln for ln in basic if "ERROR" not in ln]
                    while basic and not basic[-1].strip():
                        basic.pop()
                else:
                    assert want.returncode == 0 and not errored, (
                        f"{fab.name}: unexpected failure; faber={want.returncode}, basic_err={errored}, basic={basic[-3:]}"
                    )
                assert len(basic) == len(expected), (
                    f"{fab.name}: line count basic {len(basic)} vs faber {len(expected)}\n"
                    f"  basic={basic}\n  faber={expected}"
                )
                for idx, (a, b) in enumerate(zip(basic, expected), 1):
                    assert same(a, b), f"{fab.name}: line {idx} mismatch: basic {a!r} vs faber {b!r}"

            if mode == "trap":
                trap_count += 1
            else:
                run_count += 1
            print(f"PASS {mode} fixture: {fab.name}" + (" (cbmbasic verified)" if CBM and CBM.exists() else ""))

    print(
        f"ALL BASIC EMITTER CHECKS PASSED "
        f"({run_count} run, {trap_count} trap, {reject_count} reject, {special_count} special)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
