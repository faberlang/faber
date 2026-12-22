#!/usr/bin/env python3
"""End-to-end verification for faber-emit-cuda over live `faber emit --target kir`."""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
FABER = os.environ.get("FABER", shutil.which("faber") or "faber")
PLUGIN = os.environ.get("PLUGIN", str(ROOT / "target" / "debug" / "faber-emit-cuda"))


def run(cmd, *, input_text=None):
    return subprocess.run(
        cmd,
        input=input_text,
        text=True,
        capture_output=True,
    )


def main():
    # 1. Capabilities handshake
    caps_res = run([PLUGIN, "capabilities"])
    if caps_res.returncode != 0:
        sys.exit(f"FAIL capabilities ({caps_res.returncode}): {caps_res.stderr}")
    caps = json.loads(caps_res.stdout)
    assert caps["protocol_version"] == 1
    assert caps["target"] == "cuda"
    assert caps["input_tiers"] == ["kir"]
    assert caps["schema_versions"]["kir"] == 1
    assert caps["kir_target"] == "nvptx-sm80"
    print("PASS capabilities handshake")

    # 2. Live `faber emit --target kir --kir-target nvptx-sm80` -> `faber-emit-cuda emit`
    ptxas = shutil.which("ptxas")
    for fixture in sorted(FIXTURES.glob("*.fab")):
        with tempfile.TemporaryDirectory() as tmp:
            staged = pathlib.Path(tmp) / fixture.name
            staged.write_text(fixture.read_text())
            kir_res = run([FABER, "emit", "--target", "kir", "--kir-target", "nvptx-sm80", str(staged)])
            if kir_res.returncode != 0:
                sys.exit(f"FAIL faber emit --target kir on {fixture.name}:\n{kir_res.stderr}")
            emit_res = run([PLUGIN, "emit"], input_text=kir_res.stdout)
            if emit_res.returncode != 0:
                sys.exit(f"FAIL faber-emit-cuda emit on {fixture.name}:\n{emit_res.stderr}")
            ptx = emit_res.stdout
            assert ".version 7.8" in ptx, f"missing .version 7.8 in {fixture.name}"
            assert ".target sm_80" in ptx, f"missing .target sm_80 in {fixture.name}"
            assert ".entry " in ptx, f"missing .entry in {fixture.name}"
            if ptxas:
                ptx_path = pathlib.Path(tmp) / f"{fixture.stem}.ptx"
                cubin_path = pathlib.Path(tmp) / f"{fixture.stem}.cubin"
                ptx_path.write_text(ptx)
                asm = run([ptxas, "-arch=sm_80", str(ptx_path), "-o", str(cubin_path)])
                if asm.returncode != 0:
                    sys.exit(f"FAIL ptxas -arch=sm_80 on {fixture.name}:\n{asm.stderr}")
                print(f"PASS live kir -> ptx + ptxas: {fixture.name}")
            else:
                print(f"PASS live kir -> ptx: {fixture.name}")

    print("ALL CUDA EMITTER CHECKS PASSED")


if __name__ == "__main__":
    main()
