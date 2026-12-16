#!/usr/bin/env python3
"""Verify protocol v1 CLI, capabilities, --module assembly, and MSL emission for faber-emit-metal."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
PLUGIN = Path(
    os.environ.get(
        "FABER_EMIT_METAL_BIN",
        REPO_ROOT / "target" / "plugins" / "faber-emit-metal",
    )
)
FIXTURE = ROOT / "tests" / "fixtures" / "addita.kir"
EDGE_PROBE = ROOT / "edge-probe.json"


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


def extract_single_kir_envelope(framed_doc: str) -> str:
    """Extract the inner `(kir ...)` form from a `(kir-programs (kir ...))` document."""
    start = framed_doc.index("(kir ")
    end = framed_doc.rindex(")")
    return framed_doc[start:end].strip()


def make_batch_doc(envelopes: list[str]) -> bytes:
    joined = "\n".join(envelopes)
    return f"+++ toml\n\n+++ sexp kir\n(kir-programs\n{joined}\n)\n".encode("utf-8")


def parse_refusal(stderr_bytes: bytes) -> dict:
    text = stderr_bytes.decode("utf-8").strip()
    assert text, "expected structured JSON refusal on stderr"
    obj = json.loads(text)
    for key in ("kind", "category", "issue", "target", "shape", "message"):
        assert key in obj, f"missing refusal field {key!r}: {obj!r}"
    assert obj["target"] == "metal", obj
    return obj


def verify_capabilities(single_envelope: str):
    caps1 = run_plugin("capabilities")
    caps2 = run_plugin("--capabilities")
    assert caps1.stdout == caps2.stdout, "capabilities and --capabilities must match"
    desc = json.loads(caps1.stdout)
    assert desc["protocol_version"] == 1
    assert desc["target"] == "metal"
    assert desc["output_extension"] == "metal"
    assert desc["supports_package"] is False
    assert desc["supports_build"] is False
    assert desc["supports_run"] is False
    assert desc["input_tiers"] == ["kir"]
    assert desc["schema_versions"] == {"kir": 1}
    assert desc["kir_target"] == "metal"

    # Extract embedded Target::metal() descriptor string from the compiler-emitted KIR fixture.
    marker = '("target" (string "'
    pos = single_envelope.rindex(marker) + len(marker)
    end = single_envelope.index('"))))', pos)
    fixture_target = json.loads(json.loads(f'"{single_envelope[pos:end]}"'))
    assert desc["kir_target_descriptor"] == fixture_target, (
        "capabilities kir_target_descriptor drifted from compiler Target::metal()"
    )


def verify_plain_and_flags(fixture_bytes: bytes, single_envelope: str):
    # Stdin (implicit), `-`, and file path all produce identical MSL.
    plain_stdin = run_plugin("emit", stdin_bytes=fixture_bytes)
    plain_dash = run_plugin("emit", "-", stdin_bytes=fixture_bytes)
    plain_file = run_plugin("emit", str(FIXTURE))
    assert plain_stdin.stdout == plain_dash.stdout == plain_file.stdout
    msl = plain_stdin.stdout.decode("utf-8")
    assert "#include <metal_stdlib>" in msl
    assert "using namespace metal;" in msl
    assert "kernel void kir_k0(" in msl
    assert "device const float* b_b0 [[buffer(0)]]," in msl
    assert "device const float* b_b1 [[buffer(1)]]," in msl
    assert "device float* b_b2 [[buffer(2)]]," in msl
    assert "(*(const device float4*)(b_b0 + (v1)))" in msl
    assert "§" not in msl, f"unexpanded template marker in MSL:\n{msl}"

    # Raw unframed `(kir ...)` input also works.
    raw_plain = run_plugin("emit", stdin_bytes=single_envelope.encode("utf-8"))
    assert raw_plain.stdout == plain_stdin.stdout

    # `--kir` prepends KIR program summary comments before MSL.
    with_kir = run_plugin("emit", "--kir", stdin_bytes=fixture_bytes).stdout.decode("utf-8")
    assert with_kir.startswith("// KIR program k0 (target=metal, entries=kir_k0)\n")
    assert with_kir.endswith(msl)

    # `-o` and `--output=` write to disk with empty stdout.
    with tempfile.TemporaryDirectory() as tmp:
        out1 = Path(tmp) / "out1.metal"
        out2 = Path(tmp) / "out2.metal"
        r1 = run_plugin("emit", "-o", str(out1), stdin_bytes=fixture_bytes)
        r2 = run_plugin("emit", f"--output={out2}", stdin_bytes=fixture_bytes)
        assert r1.stdout == b"" and r2.stdout == b""
        assert out1.read_text(encoding="utf-8") == msl
        assert out2.read_text(encoding="utf-8") == msl

    return msl


def verify_json_and_module(single_envelope: str, plain_msl: str):
    # Single-program `--json` -> EmittedProgram[]
    single_doc = make_batch_doc([single_envelope])
    res_json = run_plugin("emit", "--json", stdin_bytes=single_doc)
    progs = json.loads(res_json.stdout)
    assert isinstance(progs, list) and len(progs) == 1
    p0 = progs[0]
    assert p0["name"] == "k0"
    assert p0["target_id"] == "metal"
    assert p0["msl"] == plain_msl
    assert p0["entries"] == ["kir_k0"]
    dispatch = p0["dispatch"]
    assert dispatch["program"] == "k0"
    assert dispatch["target"] == "metal"
    assert dispatch["selection"] == "Always"
    assert len(dispatch["stages"]) == 1
    assert dispatch["stages"][0]["entry"] == "kir_k0"
    assert len(dispatch["stages"][0]["bindings"]) == 3
    assert dispatch["stages"][0]["wide_buffers"] == ["b0", "b1", "b2"]
    assert dispatch["stages"][0]["no_buffer_reads"] is False

    # Two-program batch with colliding stage names + `--taken kir_k0`
    batch_doc = make_batch_doc([single_envelope, single_envelope])

    # Without `--module`, `--json` keeps per-program isolated namespaces (still respecting `--taken`).
    iso_progs = json.loads(
        run_plugin("emit", "--json", "--taken", "kir_k0", stdin_bytes=batch_doc).stdout
    )
    assert [p["entries"] for p in iso_progs] == [["kir_k0_2"], ["kir_k0_2"]]

    # With `--json --module`, symbols are module-unique across programs and share one preamble.
    mod_plain = json.loads(
        run_plugin("emit", "--json", "--module", stdin_bytes=batch_doc).stdout
    )
    assert mod_plain["entries"] == ["kir_k0", "kir_k0_2"]

    mod = json.loads(
        run_plugin(
            "emit",
            "--json",
            "--module",
            "--taken",
            "kir_k0",
            "--taken=kir_k0_3",
            stdin_bytes=batch_doc,
        ).stdout
    )
    assert mod["entries"] == ["kir_k0_2", "kir_k0_4"]
    assert mod["msl"].count("#include <metal_stdlib>") == 1
    assert "kernel void kir_k0_2(" in mod["msl"]
    assert "kernel void kir_k0_4(" in mod["msl"]
    assert len(mod["programs"]) == 2
    assert mod["programs"][0]["entries"] == ["kir_k0_2"]
    assert mod["programs"][0]["dispatch"]["stages"][0]["entry"] == "kir_k0_2"
    assert mod["programs"][0]["kernel_start"] == 0
    assert mod["programs"][0]["kernel_end"] == 1
    assert "kernel void kir_k0_2(" in mod["programs"][0]["isolated_msl"]
    assert "kernel void kir_k0_4(" not in mod["programs"][0]["isolated_msl"]
    assert mod["programs"][1]["entries"] == ["kir_k0_4"]
    assert mod["programs"][1]["dispatch"]["stages"][0]["entry"] == "kir_k0_4"
    assert mod["programs"][1]["kernel_start"] == 1
    assert mod["programs"][1]["kernel_end"] == 2
    assert "kernel void kir_k0_4(" in mod["programs"][1]["isolated_msl"]
    assert "kernel void kir_k0_2(" not in mod["programs"][1]["isolated_msl"]


def verify_refusals_and_exit_codes(fixture_bytes: bytes, single_envelope: str):
    # Exit 64: CLI usage errors
    for bad_args in (
        (),
        ("bogus",),
        ("emit", "--unknown-flag"),
        ("emit", "-o"),
        ("emit", "--taken"),
        ("emit", "one.kir", "two.kir"),
    ):
        r = run_plugin(*bad_args, expected=64)
        assert r.stdout == b""
        refusal = parse_refusal(r.stderr)
        assert refusal["category"] == "usage"

    # Exit 65: KIR decode / schema / structural check errors
    missing_section = b"+++ toml\nlocale = \"en\"\n"
    r_missing = run_plugin("emit", stdin_bytes=missing_section, expected=65)
    assert r_missing.stdout == b""
    assert parse_refusal(r_missing.stderr)["category"] == "kir"

    stale_schema = fixture_bytes.replace(b'("schema" (number 1))', b'("schema" (number 2))')
    r_schema = run_plugin("emit", stdin_bytes=stale_schema, expected=65)
    assert r_schema.stdout == b""
    assert parse_refusal(r_schema.stderr)["category"] == "kir"

    malformed = b"+++ toml\n\n+++ sexp kir\n(kir (object\n"
    r_malformed = run_plugin("emit", stdin_bytes=malformed, expected=65)
    assert r_malformed.stdout == b""
    assert parse_refusal(r_malformed.stderr)["category"] == "kir"

    # Exit 66: I/O errors
    r_no_file = run_plugin("emit", "/nonexistent/faber-emit-metal-missing.kir", expected=66)
    assert r_no_file.stdout == b""
    assert parse_refusal(r_no_file.stderr)["category"] == "io"

    r_bad_out = run_plugin(
        "emit",
        "-o",
        "/nonexistent/faber-emit-metal-dir/out.metal",
        stdin_bytes=fixture_bytes,
        expected=66,
    )
    assert r_bad_out.stdout == b""
    assert parse_refusal(r_bad_out.stderr)["category"] == "io"

    # Exit 65: structural reference error (program target != envelope target descriptor)
    mismatched_target = single_envelope.replace(
        '("target" (string "metal"))', '("target" (string "nvptx-sm80"))'
    )
    r_mismatch = run_plugin("emit", stdin_bytes=make_batch_doc([mismatched_target]), expected=65)
    assert r_mismatch.stdout == b""
    assert parse_refusal(r_mismatch.stderr)["category"] == "kir"

    # Exit 2: target refusal — valid non-metal target
    cuda_env = mismatched_target.replace(
        '\\"id\\":\\"metal\\"', '\\"id\\":\\"nvptx-sm80\\"'
    ).replace('\\"kind\\":\\"metal\\"', '\\"kind\\":\\"nvptx\\"')
    r_target = run_plugin("emit", stdin_bytes=make_batch_doc([cuda_env]), expected=2)
    assert r_target.stdout == b""
    ref = parse_refusal(r_target.stderr)
    assert ref["kind"] == "target_refusal"
    assert ref["issue"] == "metal_unsupported_target"

    # Exit 2: target refusal — Routine stage (Gemm)
    routine_work = (
        '("Routine" (object '
        '("name" (string "gemm0")) '
        '("op" (object ("Gemm" (object '
        '("left" (string "b0")) ("right" (string "b1")) ("out" (string "b2")) '
        '("m" (object ("Literal" (number 16)))) '
        '("k" (object ("Literal" (number 16)))) '
        '("n" (object ("Literal" (number 16)))))))) '
        '("params" (array '
        '(object ("Buffer" (object ("name" (string "b0")) ("elem" (object ("Value" (object ("Scalar" (string "F32")))))) ("access" (string "Read")) ("align" (string "Element"))))) '
        '(object ("Buffer" (object ("name" (string "b1")) ("elem" (object ("Value" (object ("Scalar" (string "F32")))))) ("access" (string "Read")) ("align" (string "Element"))))) '
        '(object ("Buffer" (object ("name" (string "b2")) ("elem" (object ("Value" (object ("Scalar" (string "F32")))))) ("access" (string "Write")) ("align" (string "Element")))))))))'
    )
    work_marker = '("work" (object ('
    work_start = single_envelope.index(work_marker) + len('("work" (object ')
    work_end = single_envelope.index('))))) ("target" (string "metal"))')
    routine_env = (
        single_envelope[:work_start]
        + routine_work
        + single_envelope[work_end:]
    )
    r_routine = run_plugin("emit", stdin_bytes=make_batch_doc([routine_env]), expected=2)
    assert r_routine.stdout == b""
    ref = parse_refusal(r_routine.stderr)
    assert ref["kind"] == "target_refusal"
    assert ref["issue"] == "metal_unsupported_routine"

    # Exit 2: target refusal — F64 scalar type
    f64_env = single_envelope.replace('("Scalar" (string "F32"))', '("Scalar" (string "F64"))')
    r_f64 = run_plugin("emit", stdin_bytes=make_batch_doc([f64_env]), expected=2)
    assert r_f64.stdout == b""
    ref = parse_refusal(r_f64.stderr)
    assert ref["kind"] == "target_refusal"
    assert ref["issue"] == "metal_unsupported_f64"


def verify_edge_probe():
    probe = json.loads(EDGE_PROBE.read_text(encoding="utf-8"))
    assert probe["tier"] == "preview"
    assert isinstance(probe["source"], str) and probe["source"].strip()
    assert isinstance(probe["contains"], str) and probe["contains"]

    faber_bin = os.environ.get("FABER_BIN")
    if not faber_bin:
        candidate = REPO_ROOT / "target" / "debug" / "faber"
        if candidate.is_file():
            faber_bin = str(candidate)
        else:
            faber_bin = shutil.which("faber")
    if not faber_bin:
        print("NOTE: skipping live edge-probe faber KIR lowering (no faber binary found)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "edge_probe.fab"
        src.write_text(probe["source"], encoding="utf-8")
        kir = subprocess.run(
            [faber_bin, "emit", "--target", "kir", "--kir-target", "metal", str(src)],
            capture_output=True,
            timeout=30,
        )
        assert kir.returncode == 0, kir.stderr.decode(errors="replace")
        emitted = run_plugin("emit", stdin_bytes=kir.stdout).stdout.decode("utf-8")
        assert probe["contains"] in emitted, (
            f"edge-probe missing {probe['contains']!r}"
        )


def maybe_compile_msl(msl: str):
    if sys.platform != "darwin":
        print("NOTE: skipping xcrun metal compile check (non-macOS)")
        return
    probe = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "--version"],
        capture_output=True,
        timeout=15,
    )
    if probe.returncode != 0:
        print("NOTE: skipping xcrun metal compile check (Metal Toolchain unavailable)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "smoke.metal"
        air = Path(tmp) / "smoke.air"
        src.write_text(msl, encoding="utf-8")
        res = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-c", str(src), "-o", str(air)],
            capture_output=True,
            timeout=30,
        )
        assert res.returncode == 0, res.stderr.decode(errors="replace")
        print("PASS xcrun -sdk macosx metal -c smoke.metal")


def main():
    assert PLUGIN.is_file(), f"missing plugin binary: {PLUGIN}"
    assert FIXTURE.is_file(), f"missing fixture: {FIXTURE}"
    fixture_bytes = FIXTURE.read_bytes()
    single_envelope = extract_single_kir_envelope(fixture_bytes.decode("utf-8"))

    verify_capabilities(single_envelope)
    plain_msl = verify_plain_and_flags(fixture_bytes, single_envelope)
    verify_json_and_module(single_envelope, plain_msl)
    verify_refusals_and_exit_codes(fixture_bytes, single_envelope)
    verify_edge_probe()
    maybe_compile_msl(plain_msl)
    print("PASS faber-emit-metal protocol v1, --module assembly, refusals, and smoke MSL")


if __name__ == "__main__":
    main()
