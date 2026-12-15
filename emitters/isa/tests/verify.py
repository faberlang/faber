#!/usr/bin/env python3
"""Smoke-test real ISA object generation from a schema-1 LIR document."""

import json
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = Path(os.environ.get("ISA", ROOT / "target" / "faber-emit-isa"))
FIXTURE = ROOT / "tests" / "fixtures" / "add-checked.lir"


def run(*args, expected=0):
    result = subprocess.run(args, input=FIXTURE.read_bytes(), capture_output=True, timeout=30)
    assert result.returncode == expected, (
        args,
        result.returncode,
        result.stdout[:200],
        result.stderr.decode(errors="replace"),
    )
    return result


def main():
    assert PLUGIN.is_file(), f"missing plugin binary: {PLUGIN}"
    caps = subprocess.run([str(PLUGIN), "capabilities"], capture_output=True, timeout=30)
    assert caps.returncode == 0, caps.stderr.decode(errors="replace")
    descriptor = json.loads(caps.stdout)
    assert descriptor["target"] == "isa"
    assert descriptor["input_tiers"] == ["lir"]
    assert descriptor["schema_versions"] == {"lir": 1}

    stale = FIXTURE.read_bytes().replace(b"(schema 1)", b"(schema 2)")
    refused = subprocess.run(
        [str(PLUGIN), "emit", "--arch", "x86_64-unknown-linux-gnu"],
        input=stale,
        capture_output=True,
        timeout=30,
    )
    assert refused.returncode == 2 and not refused.stdout
    refusal = json.loads(refused.stderr)
    assert refusal["issue"] == "isa_unsupported_lir"
    assert "expected 1" in refusal["message"]

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        elf = run(str(PLUGIN), "emit", "--arch", "x86_64-unknown-linux-gnu")
        elf_path = tmpdir / "add-checked-x86_64.o"
        elf_path.write_bytes(elf.stdout)
        assert elf.stdout.startswith(b"\x7fELF"), elf.stdout[:16]
        assert b".text" in elf.stdout, "ELF object has no .text section"

        macho = run(str(PLUGIN), "emit", "--arch", "aarch64-apple-darwin")
        macho_path = tmpdir / "add-checked-aarch64.o"
        macho_path.write_bytes(macho.stdout)
        assert macho.stdout.startswith(b"\xcf\xfa\xed\xfe"), macho.stdout[:16]
        assert b"__text" in macho.stdout, "Mach-O object has no __text section"

    print("PASS ISA object generation (x86-64 ELF + AArch64 Mach-O)")


if __name__ == "__main__":
    main()
