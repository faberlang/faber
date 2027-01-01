#!/usr/bin/env python3
"""Verification suite for faber-emit-haskell."""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FABER = os.environ.get("FABER", "faber")
PLUGIN = shlex.split(os.environ.get("FABER_EMIT_HASKELL_BIN", "faber-emit-haskell"))
GHC = shutil.which("ghc")
HEADER_RE = re.compile(r"\(header\s+(\d+)\s+\d+\)")


def expected_hir_schema() -> int:
    envelope = (ROOT.parents[1] / "native" / "norma" / "src" / "hir" / "envelope.fab").read_text(encoding="utf-8")
    match = re.search(r"fn\s+schema_version\(\)\s*→\s*signed\s*\{\s*return\s+(\d+)\s*\}", envelope)
    assert match is not None, "could not read schema_version() from native/norma/src/hir/envelope.fab"
    return int(match.group(1))


def run(cmd, stdin_text=None):
    return subprocess.run(cmd, input=stdin_text, text=True, capture_output=True)


def emit_hir(fab_path: Path) -> str:
    res = run([FABER, "emit", "--target", "hir", str(fab_path)])
    assert res.returncode == 0, f"faber emit hir failed for {fab_path}: {res.stderr}"
    return res.stdout


def emit_haskell(hir_text: str):
    res = run([*PLUGIN, "emit"], stdin_text=hir_text)
    return res.returncode, res.stdout, res.stderr


def assert_refusal(rc: int, err: str, expected_issue: str = None, expected_shape: str = None):
    assert rc == 2, f"expected refusal rc=2, got {rc}: {err}"
    payload = json.loads(err.strip().splitlines()[-1])
    assert payload["kind"] == "refusal", payload
    assert payload["target"] == "haskell", payload
    if expected_issue is not None:
        assert payload["issue"] == expected_issue, payload
    if expected_shape is not None:
        assert payload["shape"] == expected_shape, payload
    return payload


def main() -> int:
    # 1. Capabilities handshake
    cap = run([*PLUGIN, "capabilities"])
    assert cap.returncode == 0, f"capabilities failed: {cap.stderr}"
    meta = json.loads(cap.stdout)
    assert meta["protocol_version"] == 1
    assert meta["target"] == "haskell"
    assert meta["output_extension"] == "hs"
    assert meta["input_tiers"] == ["hir"]
    hir_schema = expected_hir_schema()
    assert meta["schema_versions"]["hir"] == hir_schema, meta
    print("PASS capabilities handshake")

    sample_hir = None

    # 2. Run fixtures
    for fab in sorted((ROOT / "tests" / "fixtures" / "run").glob("*.fab")):
        hir_text = emit_hir(fab)
        if fab.name == "arithmetic.fab":
            sample_hir = hir_text
        rc, hs_code, err = emit_haskell(hir_text)
        assert rc == 0, f"{fab.name} failed rc={rc}: {err}"
        assert "module Main (main) where" in hs_code
        assert "main :: IO ()" in hs_code
        if fab.name == "arithmetic.fab":
            assert "add :: Int64 -> Int64 -> Int64" in hs_code
            assert "add a b =" in hs_code
            assert "factorial n =" in hs_code
            assert "let s = ((add (20) (22)) :: Int64)" in hs_code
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
        payload = assert_refusal(rc, err)
        print(f"PASS reject fixture: {fab.name} -> {payload['shape']}")

    # 4. Incompatible schema/shape header rejection (keeps stale 169 pin)
    assert sample_hir is not None
    stale_169 = HEADER_RE.sub("(header 169 8636301201451487047)", sample_hir, count=1)
    assert stale_169 != sample_hir
    rc, _, err = emit_haskell(stale_169)
    assert_refusal(rc, err, expected_issue="haskell_schema_error", expected_shape="hir-header")
    print("PASS reject stale schema 169")

    sample_hdr = HEADER_RE.search(sample_hir)
    assert sample_hdr is not None and int(sample_hdr.group(1)) == hir_schema, (sample_hdr and sample_hdr.group(0), hir_schema)
    bad_shape = HEADER_RE.sub(f"(header {hir_schema} 999)", sample_hir, count=1)
    assert bad_shape != sample_hir
    rc, _, err = emit_haskell(bad_shape)
    assert_refusal(rc, err, expected_issue="haskell_schema_error", expected_shape="hir-header")
    print("PASS reject bad shape hash")

    print(f"ALL PASS (ghc={'verified' if GHC else 'skipped - not installed'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
