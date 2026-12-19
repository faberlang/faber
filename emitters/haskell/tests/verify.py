#!/usr/bin/env python3
"""Verification suite for faber-emit-haskell."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FABER = os.environ.get("FABER", "faber")
PLUGIN = os.environ.get("FABER_EMIT_HASKELL_BIN", "faber-emit-haskell")
GHC = shutil.which("ghc")


def run(cmd, stdin_text=None):
    return subprocess.run(cmd, input=stdin_text, text=True, capture_output=True)


def emit_hir(fab_path: Path) -> str:
    res = run([FABER, "emit", "--target", "hir", str(fab_path)])
    assert res.returncode == 0, f"faber emit hir failed for {fab_path}: {res.stderr}"
    return res.stdout


def emit_haskell(hir_text: str):
    res = run([PLUGIN, "emit"], stdin_text=hir_text)
    return res.returncode, res.stdout, res.stderr


def main() -> int:
    # 1. Capabilities handshake
    cap = run([PLUGIN, "capabilities"])
    assert cap.returncode == 0, f"capabilities failed: {cap.stderr}"
    meta = json.loads(cap.stdout)
    assert meta["protocol_version"] == 1
    assert meta["target"] == "haskell"
    assert meta["output_extension"] == "hs"
    assert meta["input_tiers"] == ["hir"]
    assert meta["schema_versions"]["hir"] == 168
    print("PASS capabilities handshake")

    # 2. Run fixtures
    for fab in sorted((ROOT / "tests" / "fixtures" / "run").glob("*.fab")):
        hir_text = emit_hir(fab)
        rc, hs_code, err = emit_haskell(hir_text)
        assert rc == 0, f"{fab.name} failed rc={rc}: {err}"
        assert "module Main (main) where" in hs_code
        assert "main :: IO ()" in hs_code
        if GHC:
            with tempfile.TemporaryDirectory() as td:
                hs_file = Path(td) / "Main.hs"
                exe_file = Path(td) / "prog"
                hs_file.write_text(hs_code)
                c = run([GHC, "-O0", "-no-keep-hi-files", "-no-keep-o-files", str(hs_file), "-o", str(exe_file)])
                assert c.returncode == 0, f"ghc failed on {fab.name}: {c.stderr}\n{hs_code}"
                out_hs = run([str(exe_file)])
                out_fab = run([FABER, "run", str(fab)])
                assert out_hs.stdout == out_fab.stdout, f"parity mismatch on {fab.name}: hs={out_hs.stdout!r} fab={out_fab.stdout!r}"
        print(f"PASS run fixture: {fab.name}")

    # 3. Reject fixtures
    for fab in sorted((ROOT / "tests" / "fixtures" / "reject").glob("*.fab")):
        hir_text = emit_hir(fab)
        rc, _, err = emit_haskell(hir_text)
        assert rc == 2, f"expected refusal rc=2 for {fab.name}, got {rc}"
        payload = json.loads(err.strip().splitlines()[-1])
        assert payload["kind"] == "refusal"
        assert payload["target"] == "haskell"
        print(f"PASS reject fixture: {fab.name} -> {payload['shape']}")

    print(f"ALL PASS (ghc={'verified' if GHC else 'skipped - not installed'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
