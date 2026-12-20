#!/usr/bin/env python3
"""Verify protocol v1 CLI, capabilities, PTX 7.8 (sm_80) fixtures, and refusals for faber-emit-cuda."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
PLUGIN = Path(
    os.environ.get(
        "FABER_EMIT_CUDA_BIN",
        REPO_ROOT / "target" / "plugins" / "faber-emit-cuda",
    )
)
FIXTURES = ROOT / "tests" / "fixtures"
REFUSALS = FIXTURES / "refusals"
EDGE_PROBE = ROOT / "edge-probe.json"

EXPECTED_FEATURES = {
    "shared-memory",
    "workgroup-barrier",
    "subgroup-fold",
    "subgroup-broadcast",
    "subgroup-shuffle",
    "atomic-workgroup",
    "atomic-device",
    "tile-mma",
    "dot",
    "int-dot",
    "float-from-bits",
    "float-to-bits",
    "mul-hi",
    "decimal128",
    "packed",
    "float64",
    "int64",
    "scan",
}

POSITIVE_EXPECTATIONS = {
    "addita.kir": [".version 7.8", ".target sm_80", ".entry kir_k0(", "ld.global.v4.f32"],
    "control_flow.kir": [".entry kir_k_cf(", "mad.wide.u32", "bra $L__BB"],
    "decimal128.kir": [".entry kir_k_dec(", "kir_dec_pow10"],
    "folds_shuffles.kir": [".entry kir_k_fold(", "shfl.sync", "bar.sync"],
    "math_lib.kir": [".entry kir_k_math(", "kir_fmod_f64"],
    "packed_dot_bits.kir": [".entry kir_k_pack(", "dp4a.", "cvt.f32.f16"],
    "private_records.kir": [".entry kir_k_priv(", ".const .align 4 .f32 kir_k_priv_c_lut[4]", ".local .align 4 .b8 kir_k_priv_pr_tmp[8]"],
    "scalar_arith.kir": [".entry kir_k_arith(", "kir_k_arith_p8", "div.rn.f64"],
    "shared_atomic_barrier.kir": [".entry kir_k_sh(", ".shared .align 16 .b8 kir_k_sh_sh_sm[512]", "atom.relaxed.cta.shared.add.u32", "atom.relaxed.gpu.global.add.u32"],
    "tiles_mma.kir": [".entry kir_k_mma(", "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"],
    "trapping_fault.kir": [".entry kir_k_trap(", "st.relaxed.gpu.global.u64"],
}

REFUSAL_EXPECTATIONS = {
    "wrong_target_metal.kir": (2, "unsupported"),
    "unsupported_scan.kir": (2, "not_yet"),
    "unsupported_fence_relaxed.kir": (2, "unsupported"),
    "unsupported_decimal_private.kir": (2, "not_yet"),
    "unsupported_f64_tanh.kir": (2, "not_yet"),
    "missing_kir_section.kir": (65, "section"),
    "malformed_sexp.kir": (65, "kir_codec"),
}


def run_plugin(*args, stdin_bytes=b"", expected=0):
    result = subprocess.run(
        [str(PLUGIN), *args],
        input=stdin_bytes,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == expected, (
        f"args={args!r} expected={expected} got={result.returncode}\n"
        f"stdout={result.stdout.decode(errors='replace')[:400]}\n"
        f"stderr={result.stderr.decode(errors='replace')[:400]}"
    )
    return result


def verify_capabilities():
    c1 = run_plugin("capabilities")
    c2 = run_plugin("--capabilities")
    assert c1.stdout == c2.stdout, "capabilities and --capabilities must match"
    desc = json.loads(c1.stdout)
    assert desc["protocol_version"] == 1
    assert desc["target"] == "cuda"
    assert desc["output_extension"] == "ptx"
    assert desc["supports_package"] is False
    assert desc["supports_build"] is False
    assert desc["supports_run"] is False
    assert desc["input_tiers"] == ["kir"]
    assert desc["schema_versions"] == {"kir": 1}
    assert desc["kir_target"] == "nvptx-sm80"
    td = desc["kir_target_descriptor"]
    assert td["id"] == "nvptx-sm80"
    assert td["kind"] == "nvptx"
    assert td["subgroup_width"] == 32
    assert td["max_workgroup"] == 1024
    assert td["max_grid"] == [2147483647, 65535, 65535]
    assert td["shared_bytes"] == 49152
    assert td["shared_banks"] == {"count": 32, "width_bytes": 4}
    assert td["shared_pad"] == 1
    assert td["max_private_bytes"] == 524288
    assert td["math_library"] == "libdevice"
    assert td["fill"] == {"gemv_rows_per_workgroup": 8, "grid_partial_cap": 1024}
    assert set(td["features"]) == EXPECTED_FEATURES
    assert len(td["fragments"]) == 7


def verify_edge_probe():
    probe = json.loads(EDGE_PROBE.read_text())
    assert probe["tier"] == "stable"
    assert probe["source"].strip()
    assert probe["contains"] == ".entry "


def verify_positive_fixtures():
    for name, markers in sorted(POSITIVE_EXPECTATIONS.items()):
        path = FIXTURES / name
        assert path.is_file(), f"missing fixture {path}"
        out = run_plugin("emit", str(path)).stdout.decode("utf-8")
        for marker in markers:
            assert marker in out, f"{name}: missing marker {marker!r}"
        # Stdin parity
        stdin_out = run_plugin("emit", "-", stdin_bytes=path.read_bytes()).stdout.decode("utf-8")
        assert stdin_out == out, f"{name}: stdin emit mismatch"
    # --json, --kir, and -o output
    addita = FIXTURES / "addita.kir"
    js = json.loads(run_plugin("emit", str(addita), "--json").stdout.decode("utf-8"))
    assert isinstance(js, list) and len(js) == 1
    assert js[0]["name"] == "addita"
    assert js[0]["target_id"] == "nvptx-sm80"
    assert ".entry kir_k0(" in js[0]["ptx"]
    kir_out = run_plugin("emit", str(addita), "--kir").stdout.decode("utf-8")
    assert "// === KIR (" in kir_out and ".entry kir_k0(" in kir_out
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "out.ptx"
        run_plugin("emit", str(addita), "-o", str(out_path))
        assert ".entry kir_k0(" in out_path.read_text()


def verify_refusals():
    for name, (expected_rc, expected_cat) in sorted(REFUSAL_EXPECTATIONS.items()):
        path = REFUSALS / name
        assert path.is_file(), f"missing refusal fixture {path}"
        res = run_plugin("emit", str(path), expected=expected_rc)
        obj = json.loads(res.stderr.decode("utf-8"))
        for key in ("kind", "category", "issue", "target", "shape", "message"):
            assert key in obj, f"{name}: missing refusal field {key!r}"
        assert obj["target"] == "cuda", f"{name}: {obj!r}"
        assert obj["category"] == expected_cat, f"{name}: expected {expected_cat!r}, got {obj['category']!r}"


def main():
    if not PLUGIN.is_file():
        sys.exit(f"missing plugin binary: {PLUGIN} (set FABER_EMIT_CUDA_BIN)")
    verify_capabilities()
    verify_edge_probe()
    verify_positive_fixtures()
    verify_refusals()
    print(f"faber-emit-cuda verify.py: OK ({len(POSITIVE_EXPECTATIONS)} positive, {len(REFUSAL_EXPECTATIONS)} refusals)")


if __name__ == "__main__":
    main()
