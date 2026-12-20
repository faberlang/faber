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

    refusal_cases = [
        ("schema-2", FIXTURE.read_bytes().replace(b"(schema 1)", b"(schema 2)"), "expected 1"),
        ("legacy-target", b'(lir (schema 1) (name "n") (target "aarch64-apple-darwin"))', "legacy LIR"),
        ("validation-undef", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params) (rets i32)) (block bb0 (inst (res (v1 i32)) (bitnot v0)) (ret v1)))))', "undefined or non-dominating"),
        ("unsupported-op-float", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params f64 f64) (rets f64)) (block bb0 (params (v0 f64) (v1 f64)) (inst (res (v2 f64)) (float fadd v0 v1)) (ret v2)))))', "unsupported LIR op"),
        ("unsupported-const-f64", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params) (rets f64)) (block bb0 (inst (res (v0 f64)) (const (f64 1.0))) (ret v0)))))', "unsupported const type: f64"),
        ("unsupported-term-switch", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params i32) (rets i32)) (block bb0 (params (v0 i32)) (switch v0 (cases (1 (bb1))) (bb1))) (block bb1 (inst (res (v1 i32)) (const (i32 +0))) (ret v1)))))', "switch"),
        ("unsupported-data", b'(lir (schema 1) (name "n") (data (obj data0 "d" (align 1) (readonly #true) (bytes 0))) (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))', "data"),
        ("unsupported-data-section", b'(lir (schema 1) (name "n") (data (obj data0 "d" (align 1) (readonly #true) (section ".isr_vector") (bytes 0))) (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))', ".isr_vector"),
        ("unsupported-imports", b'(lir (schema 1) (name "n") (imports (import imp0 "ext" (sig (cc c) (params) (rets)))) (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))', "imports"),
        ("unsupported-cmp-float", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params f64 f64) (rets i8)) (block bb0 (params (v0 f64) (v1 f64)) (inst (res (v2 i8)) (cmp feq v0 v1)) (ret v2)))))', "float cmp"),
        ("unsupported-convert-sitofp", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params i32) (rets f64)) (block bb0 (params (v0 i32)) (inst (res (v1 f64)) (convert sitofp v0 f64)) (ret v1)))))', "sitofp"),
        ("invalid-fn-section", b'(lir (schema 1) (name "n") (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (section "bad section") (block bb0 (ret)))))', "invalid linker section name"),
    ]
    for case_name, payload, needle in refusal_cases:
        refused = subprocess.run(
            [str(PLUGIN), "emit", "--arch", "x86_64-unknown-linux-gnu"],
            input=payload,
            capture_output=True,
            timeout=30,
        )
        assert refused.returncode == 2 and not refused.stdout, (case_name, refused.returncode, refused.stderr.decode(errors="replace"))
        refusal = json.loads(refused.stderr)
        assert refusal["issue"] == "isa_unsupported_lir", (case_name, refusal)
        assert needle in refusal["message"], (case_name, needle, refusal["message"])

    # Authored (section ".ramfunc") on add-checked.lir must never silently drop placement
    # (docs/design/lir-wire-v1.md §6.1 / #816 / #902).
    baseline_bytes = FIXTURE.read_bytes()
    sig_marker = b"(sig (cc fast) (params ptr i64 i64) (rets i64 i32))"
    assert baseline_bytes.count(sig_marker) == 1, "fixture missing unique signature line"
    sectioned_bytes = baseline_bytes.replace(
        sig_marker,
        sig_marker + b'\n      (section ".ramfunc")',
        1,
    )
    data_section_payload = b'(lir (schema 1) (name "n") (data (obj data0 "d" (align 1) (readonly #true) (section ".isr_vector") (bytes 0))) (functions (fn fn0 "f" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))'
    for arch, magic, text_marker in [
        ("aarch64-apple-darwin", b"\xcf\xfa\xed\xfe", b"__text"),
        ("x86_64-unknown-linux-gnu", b"\x7fELF", b".text"),
    ]:
        for opt_mode in ["none", "basic"]:
            base_res = subprocess.run(
                [str(PLUGIN), "emit", "--arch", arch, "--opt", opt_mode],
                input=baseline_bytes,
                capture_output=True,
                timeout=30,
            )
            assert base_res.returncode == 0, (arch, opt_mode, base_res.stderr.decode(errors="replace"))
            assert base_res.stdout.startswith(magic), (arch, opt_mode, base_res.stdout[:16])
            assert text_marker in base_res.stdout, (arch, opt_mode, text_marker)

            sec_res = subprocess.run(
                [str(PLUGIN), "emit", "--arch", arch, "--opt", opt_mode],
                input=sectioned_bytes,
                capture_output=True,
                timeout=30,
            )
            assert sec_res.stdout != base_res.stdout, (arch, opt_mode, "authored section was silently dropped")
            assert sec_res.returncode == 2 and not sec_res.stdout, (
                arch,
                opt_mode,
                sec_res.returncode,
                len(sec_res.stdout),
                sec_res.stderr.decode(errors="replace"),
            )
            refusal = json.loads(sec_res.stderr)
            assert refusal["kind"] == "refusal", (arch, opt_mode, refusal)
            assert refusal["issue"] == "isa_unsupported_lir", (arch, opt_mode, refusal)
            assert "fn0" in refusal["message"] and ".ramfunc" in refusal["message"], (arch, opt_mode, refusal)

            dsec_res = subprocess.run(
                [str(PLUGIN), "emit", "--arch", arch, "--opt", opt_mode],
                input=data_section_payload,
                capture_output=True,
                timeout=30,
            )
            assert dsec_res.returncode == 2 and not dsec_res.stdout, (
                arch,
                opt_mode,
                dsec_res.returncode,
                len(dsec_res.stdout),
                dsec_res.stderr.decode(errors="replace"),
            )
            drefusal = json.loads(dsec_res.stderr)
            assert drefusal["kind"] == "refusal", (arch, opt_mode, drefusal)
            assert drefusal["issue"] == "isa_unsupported_lir", (arch, opt_mode, drefusal)
            assert "data0" in drefusal["message"] and ".isr_vector" in drefusal["message"], (arch, opt_mode, drefusal)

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
