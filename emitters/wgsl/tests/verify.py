#!/usr/bin/env python3
"""Verification suite for faber-emit-wgsl."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FABER = os.environ.get("FABER", "faber")
PLUGIN = os.environ.get("FABER_EMIT_WGSL_BIN", "faber-emit-wgsl")
NAGA = shutil.which("naga")


def run(cmd, stdin_text=None):
    return subprocess.run(cmd, input=stdin_text, text=True, capture_output=True)


def emit_hir(fab_path: Path) -> str:
    res = run([FABER, "emit", "--target", "hir", str(fab_path)])
    assert res.returncode == 0, f"faber emit hir failed for {fab_path}: {res.stderr}"
    return res.stdout


def emit_wgsl(hir_text: str):
    res = run([PLUGIN, "emit"], stdin_text=hir_text)
    return res.returncode, res.stdout, res.stderr


def main() -> int:
    # 1. Capabilities handshake
    cap = run([PLUGIN, "capabilities"])
    assert cap.returncode == 0, f"capabilities failed: {cap.stderr}"
    meta = json.loads(cap.stdout)
    assert meta["protocol_version"] == 1
    assert meta["target"] == "wgsl"
    assert meta["output_extension"] == "wgsl"
    assert meta["input_tiers"] == ["hir"]
    assert meta["schema_versions"] == {"hir": 167}
    print("PASS capabilities handshake")

    # 1b. Host-to-plugin dispatch via `faber emit --target wgsl`
    sample = sorted((ROOT / "tests" / "fixtures" / "run").glob("*.fab"))[0]
    plugin_path = shutil.which(PLUGIN) if not os.path.isabs(PLUGIN) else PLUGIN
    if plugin_path:
        env = dict(os.environ)
        env["PATH"] = f"{Path(plugin_path).parent}:{env.get('PATH', '')}"
        host = subprocess.run([FABER, "emit", "--target", "wgsl", str(sample)], text=True, capture_output=True, env=env)
        assert host.returncode == 0, f"faber emit --target wgsl failed: {host.stderr}"
        assert "@compute @workgroup_size(1)" in host.stdout
        print(f"PASS host dispatch: faber emit --target wgsl {sample.name}")

    # 2. Valid WGSL shader fixtures
    for fab in sorted((ROOT / "tests" / "fixtures" / "run").glob("*.fab")):
        hir_text = emit_hir(fab)
        rc, wgsl_code, err = emit_wgsl(hir_text)
        assert rc == 0, f"{fab.name} failed rc={rc}: {err}"
        assert "@compute @workgroup_size(1)" in wgsl_code
        assert "fn main()" in wgsl_code
        if NAGA:
            with tempfile.TemporaryDirectory() as td:
                wg_file = Path(td) / "shader.wgsl"
                wg_file.write_text(wgsl_code)
                v = run([NAGA, str(wg_file)])
                assert v.returncode == 0, f"naga validation failed on {fab.name}: {v.stderr}\n{wgsl_code}"
        print(f"PASS run fixture: {fab.name}")

    # 3. Fail-closed refusal fixtures (including 64-bit int and 64-bit float)
    for fab in sorted((ROOT / "tests" / "fixtures" / "reject").glob("*.fab")):
        hir_text = emit_hir(fab)
        rc, _, err = emit_wgsl(hir_text)
        assert rc == 2, f"expected refusal rc=2 for {fab.name}, got {rc}"
        payload = json.loads(err.strip().splitlines()[-1])
        assert payload["kind"] == "refusal"
        assert payload["target"] == "wgsl"
        print(f"PASS reject fixture: {fab.name} -> {payload['shape']}")

    print(f"ALL PASS (naga={'verified' if NAGA else 'skipped - not installed'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
