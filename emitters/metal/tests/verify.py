#!/usr/bin/env python3
"""Verify protocol v1 CLI, capabilities, --module assembly, and core Lane MSL codegen for faber-emit-metal."""

import argparse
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

METAL_TARGET_JSON = (
    '{"schema":1,"id":"metal","kind":"metal","subgroup_width":32,'
    '"max_workgroup":1024,"max_grid":[4294967295,4294967295,4294967295],'
    '"shared_bytes":32768,"shared_banks":null,"shared_pad":0,'
    '"vector_width_bytes":16,"vector_align":"element",'
    '"uniform_control_required":false,"fragments":[],'
    '"routines":[],"math_library":"metal-precise-fast",'
    '"fill":{"grid_partial_cap":1024,"gemv_rows_per_workgroup":8},'
    '"max_private_bytes":null,"features":["shared-memory","workgroup-barrier",'
    '"subgroup-fold","subgroup-broadcast","subgroup-shuffle",'
    '"atomic-workgroup","atomic-device","tile-mma","dot","int-dot",'
    '"float-from-bits","float-to-bits","mul-hi","decimal128","packed",'
    '"int64","wide-unsigned-carrier","scan"]}'
)


def s_str(value: str) -> str:
    return f"(string {json.dumps(value)})"


def s_num(value: int) -> str:
    return f"(number {value})"


def s_bool(value: bool) -> str:
    return f"(bool {'true' if value else 'false'})"


def s_arr(*items: str) -> str:
    return "(array)" if not items else f"(array {' '.join(items)})"


def s_obj(*pairs: tuple[str, str]) -> str:
    body = " ".join(f"({json.dumps(k)} {v})" for k, v in pairs)
    return "(object)" if not pairs else f"(object {body})"


def s_var(tag: str, payload: str) -> str:
    return s_obj((tag, payload))


def ty_scalar(sc: str) -> str:
    return s_var("Scalar", s_str(sc))


def ty_vec(sc: str, width: str) -> str:
    return s_var("Vector", s_obj(("elem", s_str(sc)), ("width", s_str(width))))


def ty_decimal() -> str:
    return s_str("Decimal128")


def expr_dec(op_node: str, *args: str) -> str:
    return s_var("Decimal", s_obj(("op", op_node), ("args", s_arr(*args))))


def ty_record(name: str, size: int, align: int, fields: list[tuple[str, int, str]]) -> str:
    f_nodes = [
        s_obj(("name", s_str(fname)), ("offset", s_num(off)), ("ty", fty))
        for fname, off, fty in fields
    ]
    return s_var(
        "Record",
        s_obj(
            ("name", s_str(name)),
            ("size", s_num(size)),
            ("align", s_num(align)),
            ("fields", s_arr(*f_nodes)),
        ),
    )


def param_buf(name: str, val_ty: str, access: str = "Read", align: str | None = None) -> str:
    align_node = s_str("Element") if align is None else align
    return s_var(
        "Buffer",
        s_obj(
            ("name", s_str(name)),
            ("elem", s_var("Value", val_ty)),
            ("access", s_str(access)),
            ("align", align_node),
        ),
    )


def param_packed_buf(name: str, bits: int, block: int, access: str = "Read", align: str | None = None) -> str:
    align_node = s_str("Element") if align is None else align
    return s_var(
        "Buffer",
        s_obj(
            ("name", s_str(name)),
            ("elem", s_var("Packed", s_obj(("bits", s_num(bits)), ("block", s_num(block))))),
            ("access", s_str(access)),
            ("align", align_node),
        ),
    )


def expr_packed_load(place: str, width: str = "W1", align: str | None = None) -> str:
    align_node = s_str("Element") if align is None else align
    return s_var("PackedLoad", s_obj(("from", place), ("width", s_str(width)), ("align", align_node)))


def expr_math(func: str, *args: str) -> str:
    return s_var("Math", s_obj(("func", s_str(func)), ("args", s_arr(*args))))


def expr_int_dot(a: str, b: str, acc: str, a_signed: bool, b_signed: bool) -> str:
    return s_var(
        "IntDot",
        s_obj(
            ("a", a),
            ("b", b),
            ("acc", acc),
            ("a_signed", s_bool(a_signed)),
            ("b_signed", s_bool(b_signed)),
        ),
    )


def expr_float_from_bits(bits: str, fmt: str) -> str:
    return s_var("FloatFromBits", s_obj(("bits", bits), ("format", s_str(fmt))))


def expr_float_to_bits(val: str, fmt: str) -> str:
    return s_var("FloatToBits", s_obj(("value", val), ("format", s_str(fmt))))


def param_extent(buf: str, axis: int) -> str:
    return s_var("Extent", s_obj(("buffer", s_str(buf)), ("axis", s_num(axis))))


def param_scalar(name: str, ty: str) -> str:
    return s_var("Scalar", s_obj(("name", s_str(name)), ("ty", ty)))


def param_constants(name: str, slots: list[str]) -> str:
    return s_var("Constants", s_obj(("name", s_str(name)), ("slots", s_arr(*slots))))


def expr_const_int(ty: str, val: str) -> str:
    return s_var("Const", s_var("Int", s_obj(("ty", s_str(ty)), ("value", s_str(val)))))


def expr_const_f32_bits(f64_bits: int) -> str:
    return s_var("Const", s_var("Float", s_obj(("ty", s_str("F32")), ("value", s_num(f64_bits)))))


def expr_var(vid: int) -> str:
    return s_var("Var", s_num(vid))


def place_buf(name: str, idx: str) -> str:
    return s_var("Buffer", s_obj(("param", s_str(name)), ("index", idx)))


def place_priv(name: str, idx: str) -> str:
    return s_var("Private", s_obj(("array", s_str(name)), ("index", idx)))


def place_scratch(name: str, idx: str) -> str:
    return s_var("Scratch", s_obj(("name", s_str(name)), ("index", idx)))


def expr_load(place: str, width: str = "W1", align: str | None = None) -> str:
    align_node = s_str("Element") if align is None else align
    return s_var("Load", s_obj(("from", place), ("width", s_str(width)), ("align", align_node)))


def stmt_let(vid: int, val: str) -> str:
    return s_var("Let", s_obj(("var", s_num(vid)), ("value", val)))


def stmt_store(target: str, val: str, width: str = "W1", policy: str | None = None, align: str | None = None) -> str:
    pol = s_str("Plain") if policy is None else policy
    pairs = [
        ("target", target),
        ("value", val),
        ("width", s_str(width)),
        ("policy", pol),
    ]
    if align is not None:
        pairs.append(("align", align))
    return s_var("Store", s_obj(*pairs))


def build_kernel_envelope(
    *,
    prog_name: str,
    stage_name: str,
    params: list[str],
    body: list[str],
    target: str = "metal",
    domain: str = "Lane",
    determinism: str = "Bounded",
    tier: str = "Default",
    private_arrays: list[str] | None = None,
    shared_arrays: list[str] | None = None,
    scratch: list[str] | None = None,
    wide_buffers: list[str] | None = None,
    span: str | None = None,
    grid: tuple[int, int, int] = (1, 1, 1),
    workgroup: tuple[int, int, int] = (64, 1, 1),
) -> str:
    wg_arr = s_arr(*(s_var("Literal", s_num(x)) for x in workgroup))
    gr_arr = s_arr(*(s_var("Literal", s_num(x)) for x in grid))
    launch = s_obj(("grid", gr_arr), ("workgroup", wg_arr))
    kernel = s_var(
        "Kernel",
        s_obj(
            ("name", s_str(stage_name)),
            ("domain", s_str(domain)),
            ("params", s_arr(*params)),
            ("signature", s_arr(*params)),
            ("assumptions", s_arr()),
            ("private", s_arr(*(private_arrays or []))),
            ("shared", s_arr(*(shared_arrays or []))),
            ("body", s_arr(*body)),
        ),
    )
    stage_pairs = [
        ("launch", launch),
        ("span", s_str("Replicate") if span is None else span),
        ("work", kernel),
    ]
    if wide_buffers is not None:
        stage_pairs.append(("wide_buffers", s_arr(*(s_str(b) for b in wide_buffers))))
    target_json = METAL_TARGET_JSON if target == "metal" else METAL_TARGET_JSON.replace('"id":"metal"', f'"id":"{target}"')
    prog = s_obj(
        ("name", s_str(prog_name)),
        ("target", s_str(target)),
        ("tier", s_str(tier)),
        ("determinism", s_str(determinism)),
        ("extent_map", s_obj(("entries", s_arr()))),
        ("scratch", s_arr(*(scratch or []))),
        ("selection", "(null)"),
        ("stages", s_arr(s_obj(*stage_pairs))),
    )
    return (
        "(kir "
        + s_obj(
            ("schema", s_num(1)),
            ("target", s_str(target_json)),
            ("program", prog),
        )
        + ")"
    )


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

    marker = '("target" (string "'
    pos = single_envelope.rindex(marker) + len(marker)
    end = single_envelope.index('"))))', pos)
    fixture_target = json.loads(json.loads(f'"{single_envelope[pos:end]}"'))
    assert desc["kir_target_descriptor"] == fixture_target, (
        "capabilities kir_target_descriptor drifted from compiler Target::metal()"
    )


def verify_plain_and_flags(fixture_bytes: bytes, single_envelope: str, generated_units: list[tuple[str, str]]):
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
    assert "(*(device const float4*)(b_b0 + (static_cast<ulong>(v1))))" in msl
    assert "§" not in msl, f"unexpanded template marker in MSL:\n{msl}"
    generated_units.append(("addita", msl))

    raw_plain = run_plugin("emit", stdin_bytes=single_envelope.encode("utf-8"))
    assert raw_plain.stdout == plain_stdin.stdout

    with_kir = run_plugin("emit", "--kir", stdin_bytes=fixture_bytes).stdout.decode("utf-8")
    assert with_kir.startswith("// KIR program k0 (target=metal, entries=kir_k0)\n")
    assert with_kir.endswith(msl)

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

    batch_doc = make_batch_doc([single_envelope, single_envelope])
    iso_progs = json.loads(
        run_plugin("emit", "--json", "--taken", "kir_k0", stdin_bytes=batch_doc).stdout
    )
    assert [p["entries"] for p in iso_progs] == [["kir_k0_2"], ["kir_k0_2"]]

    mod_plain = json.loads(run_plugin("emit", "--json", "--module", stdin_bytes=batch_doc).stdout)
    assert mod_plain["entries"] == ["kir_k0", "kir_k0_2"]

    mod = json.loads(
        run_plugin(
            "emit", "--json", "--module", "--taken", "kir_k0", "--taken=kir_k0_3",
            stdin_bytes=batch_doc,
        ).stdout
    )
    assert mod["entries"] == ["kir_k0_2", "kir_k0_4"]
    assert mod["msl"].count("#include <metal_stdlib>") == 1
    assert "kernel void kir_k0_2(" in mod["msl"]
    assert "kernel void kir_k0_4(" in mod["msl"]
    assert len(mod["programs"]) == 2
    assert mod["programs"][0]["kernel_start"] == 0 and mod["programs"][0]["kernel_end"] == 1
    assert mod["programs"][1]["kernel_start"] == 1 and mod["programs"][1]["kernel_end"] == 2
    assert mod["programs"][0]["dispatch"]["stages"][0]["entry"] == "kir_k0_2"
    assert mod["programs"][1]["dispatch"]["stages"][0]["entry"] == "kir_k0_4"


def verify_bindings_records_scratch_private(generated_units: list[tuple[str, str]]):
    rec_ty = ty_record(
        "Params",
        16,
        8,
        [("scale", 0, ty_scalar("F32")), ("enabled", 4, ty_scalar("Bool")), ("tag", 8, ty_scalar("I64"))],
    )
    cell_rec = ty_record("Pair", 8, 4, [("a", 0, ty_scalar("I32")), ("b", 4, ty_scalar("F32"))])
    tid = s_var("ThreadId", s_str("X"))
    priv_uninit = s_obj(
        ("name", s_str("tmp")),
        ("elem", ty_scalar("F32")),
        ("len", s_var("Literal", s_num(4))),
        ("max_len", "(null)"),
        ("init", "(null)"),
    )
    priv_const = s_obj(
        ("name", s_str("lut")),
        ("elem", ty_scalar("F32")),
        ("len", s_var("Literal", s_num(2))),
        ("max_len", "(null)"),
        ("init", s_arr(s_var("Float", s_obj(("ty", s_str("F32")), ("value", s_num(4607182418800017408)))), s_var("Float", s_obj(("ty", s_str("F32")), ("value", s_num(4611686018427387904)))))),
    )
    sc_used = s_obj(
        ("name", s_str("work")),
        ("elem", ty_scalar("F32")),
        ("len", s_var("Literal", s_num(64))),
        ("init", s_str("Zero")),
    )
    sc_unused = s_obj(
        ("name", s_str("unused_buf")),
        ("elem", ty_scalar("U32")),
        ("len", s_var("Literal", s_num(8))),
        ("init", s_str("Undefined")),
    )
    env = build_kernel_envelope(
        prog_name="bindings_demo",
        stage_name="bind_stage",
        determinism="Deterministic",
        wide_buffers=["wide_in"],
        private_arrays=[priv_uninit, priv_const],
        scratch=[sc_used, sc_unused],
        params=[
            param_buf("wide_in", ty_scalar("F32"), "Read"),
            param_buf("narrow_out", ty_scalar("F32"), "Write"),
            param_buf("rec_buf", cell_rec, "ReadWrite"),
            param_constants(
                "lanes",
                [s_var("Window", s_str("lanes")), s_var("SlabOrigin", s_obj(("buffer", s_str("wide_in"))))],
            ),
            param_extent("wide_in", 0),
            param_scalar("bias", ty_scalar("F32")),
            param_scalar("flag", ty_scalar("Bool")),
            param_scalar("stride", ty_scalar("I64")),
            param_scalar("cfg", rec_ty),
        ],
        body=[
            stmt_let(0, s_var("Extract", s_obj(("vector", s_var("RangeOf", s_str("lanes"))), ("lane", s_num(0))))),
            stmt_let(1, s_var("Extract", s_obj(("vector", s_var("SlabOriginOf", s_str("wide_in"))), ("lane", s_num(0))))),
            stmt_let(2, s_var("ExtentOf", s_obj(("buffer", s_str("wide_in")), ("axis", s_num(0))))),
            stmt_let(3, s_var("ScalarOf", s_str("bias"))),
            stmt_let(4, s_var("ScalarOf", s_str("flag"))),
            stmt_let(5, s_var("ScalarOf", s_str("stride"))),
            stmt_let(6, s_var("FieldOf", s_obj(("param", s_str("cfg")), ("field", s_str("scale"))))),
            stmt_let(7, s_var("FieldOf", s_obj(("param", s_str("cfg")), ("field", s_str("enabled"))))),
            stmt_let(8, s_var("FieldOf", s_obj(("param", s_str("cfg")), ("field", s_str("tag"))))),
            stmt_let(9, expr_load(place_buf("wide_in", expr_var(1)))),
            stmt_let(10, expr_load(place_priv("lut", expr_const_int("U32", "0")))),
            stmt_let(11, s_var("Fma", s_arr(expr_var(9), expr_var(6), expr_var(3)))),
            stmt_store(place_priv("tmp", expr_const_int("U32", "0")), expr_var(11)),
            stmt_store(place_scratch("work", tid), expr_load(place_priv("tmp", expr_const_int("U32", "0")))),
            stmt_let(12, expr_load(place_buf("rec_buf", tid))),
            stmt_store(place_buf("rec_buf", tid), expr_var(12)),
            stmt_store(
                place_buf("narrow_out", tid),
                s_var(
                    "Select",
                    s_obj(("cond", expr_var(7)), ("then", expr_load(place_scratch("work", tid))), ("otherwise", expr_var(10))),
                ),
            ),
        ],
    )
    progs = json.loads(run_plugin("emit", "--json", stdin_bytes=make_batch_doc([env])).stdout)
    p = progs[0]
    msl = p["msl"]
    generated_units.append(("bindings_demo", msl))

    assert "#pragma clang fp contract(off)" in msl
    assert "struct alignas(4) kir_rec_Pair" in msl
    assert "float pr_tmp[4] = {};" in msl
    assert "constant float kir_bind_stage_c_lut[2] = { as_type<float>(0x3f800000u), as_type<float>(0x40000000u) };" in msl
    assert msl.index("constant float kir_bind_stage_c_lut[2]") < msl.index("kernel void kir_bind_stage(")
    assert "b_wide_in[static_cast<ulong>(v1)]" in msl
    assert "b_narrow_out[static_cast<uint>(kir_tid.x)]" in msl
    assert "x_work[kir_tid.x]" in msl
    assert "(*(constant float*)(r_cfg + 0))" in msl
    assert "((*(constant uchar*)(r_cfg + 4)) != 0u)" in msl
    assert "(*(constant long*)(r_cfg + 8))" in msl
    assert "metal::fma(v9, v6, v3)" in msl

    bindings = p["dispatch"]["stages"][0]["bindings"]
    # Slots: 0 wide_in, 1 narrow_out, 2 rec_buf, 3 Constants(lanes), 4 RecordScalar(cfg), 5 Scratch(work)
    assert len(bindings) == 6, bindings
    assert [b["slot"] for b in bindings] == [0, 1, 2, 3, 4, 5]
    cblock = bindings[3]["source"]["Constants"]
    assert cblock["name"] == "lanes"
    assert cblock["size"] == 48
    assert [(e["offset"], next(iter(e["value"].keys()))) for e in cblock["entries"]] == [
        (0, "Window"),
        (8, "SlabOrigin"),
        (24, "Extent"),
        (28, "Scalar"),
        (32, "Scalar"),
        (40, "Scalar"),
    ]
    assert bindings[4]["source"]["Param"]["Scalar"]["name"] == "cfg"
    assert bindings[5]["source"] == {"Scratch": "work"}


def verify_arith_control_flow_and_policies(generated_units: list[tuple[str, str]]):
    tid = s_var("ThreadId", s_str("X"))
    ranged_wrap = s_var(
        "Ranged",
        s_obj(("policy", s_str("Wrapping")), ("lo", s_str("-10")), ("hi", s_str("10"))),
    )
    ranged_sat = s_var(
        "Ranged",
        s_obj(("policy", s_str("Saturating")), ("lo", s_str("0")), ("hi", s_str("100"))),
    )
    ranged_trap = s_var(
        "Ranged",
        s_obj(("policy", s_str("Trapping")), ("lo", s_str("0")), ("hi", s_str("255"))),
    )
    for_step = s_var(
        "DivCeil",
        s_arr(s_var("Extent", s_obj(("buffer", s_str("in_i64")), ("axis", s_num(0)))), s_var("Literal", s_num(4))),
    )
    env = build_kernel_envelope(
        prog_name="lane_full",
        stage_name="lane_ops",
        params=[
            param_buf("in_i64", ty_scalar("I64"), "Read"),
            param_buf("in_f32", ty_scalar("F32"), "Read"),
            param_buf("in_b32", ty_scalar("B32"), "Read"),
            param_buf("out_i32", ty_scalar("I32"), "Write"),
            param_buf("out_u8", ty_scalar("U8"), "Write"),
            param_buf("out_f32", ty_scalar("F32"), "Write"),
            param_buf("out_b32", ty_scalar("B32"), "Write"),
            param_extent("in_i64", 0),
        ],
        body=[
            s_var("Var", s_obj(("var", s_num(0)), ("ty", ty_scalar("I64")))),
            s_var("Assign", s_obj(("var", s_num(0)), ("value", expr_load(place_buf("in_i64", tid))))),
            # Floor div & divisor-sign rem
            stmt_let(1, s_var("Arith", s_arr(s_str("Div"), expr_var(0), expr_const_int("I64", "-3")))),
            stmt_let(2, s_var("Arith", s_arr(s_str("Rem"), expr_var(0), expr_const_int("I64", "-3")))),
            # WrapArith, Word, Overflows (64-bit & narrow), MulHi, Bitcast
            stmt_let(3, s_var("Arith", s_arr(s_str("WrapAdd"), expr_var(1), expr_var(2)))),
            stmt_let(4, s_var("Word", s_obj(("op", s_str("Mul")), ("carrier", s_str("I64")), ("a", expr_var(3)), ("b", expr_const_int("I64", "7"))))),
            stmt_let(5, s_var("Overflows", s_obj(("op", s_str("Add")), ("carrier", s_str("I64")), ("a", expr_var(4)), ("b", expr_const_int("I64", "1"))))),
            stmt_let(6, s_var("Overflows", s_obj(("op", s_str("Mul")), ("carrier", s_str("I16")), ("a", expr_const_int("I16", "200")), ("b", expr_const_int("I16", "200"))))),
            stmt_let(7, s_var("MulHi", s_arr(expr_var(4), expr_const_int("I64", "9")))),
            stmt_let(8, s_var("Bitcast", s_obj(("value", expr_load(place_buf("in_f32", tid))), ("to", s_str("U32"))))),
            # Raw bits unary & shift
            stmt_let(9, s_var("Unary", s_arr(s_str("BitNot"), expr_load(place_buf("in_b32", tid))))),
            stmt_let(10, s_var("Arith", s_arr(s_str("Shr"), expr_var(9), expr_const_int("U32", "4")))),
            stmt_store(place_buf("out_b32", tid), expr_var(10)),
            # For loop with DivCeil step and Loop/Break
            s_var(
                "For",
                s_obj(
                    ("var", s_num(11)),
                    ("from", expr_const_int("U32", "0")),
                    ("to", expr_const_int("U32", "16")),
                    ("step", for_step),
                    ("law", "(null)"),
                    ("body", s_arr(s_var("Assign", s_obj(("var", s_num(0)), ("value", s_var("Arith", s_arr(s_str("Add"), expr_var(0), expr_const_int("I64", "1")))))))),
                ),
            ),
            s_var(
                "Loop",
                s_obj(
                    (
                        "body",
                        s_arr(
                            s_var(
                                "If",
                                s_obj(
                                    ("cond", expr_var(5)),
                                    ("then_block", s_arr(s_var("Fault", s_obj(("code", s_num(2147483650)), ("detail", expr_var(0)))))),
                                    ("else_block", s_arr(s_str("Break"))),
                                ),
                            )
                        ),
                    )
                ),
            ),
            # Convert with TowardZero int->f32, Saturating float->int, Trapping in Select branch
            stmt_let(
                12,
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_var(7)),
                        ("to", s_str("F32")),
                        ("policy", s_str("Plain")),
                        ("rounding", s_str("TowardZero")),
                    ),
                ),
            ),
            stmt_let(
                13,
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_load(place_buf("in_f32", tid))),
                        ("to", s_str("I32")),
                        ("policy", ranged_sat),
                        ("rounding", s_str("NearestEven")),
                    ),
                ),
            ),
            stmt_let(
                14,
                s_var(
                    "Select",
                    s_obj(
                        ("cond", expr_var(6)),
                        (
                            "then",
                            s_var(
                                "Convert",
                                s_obj(
                                    ("value", expr_var(0)),
                                    ("to", s_str("U8")),
                                    ("policy", ranged_trap),
                                    ("rounding", s_str("NearestEven")),
                                ),
                            ),
                        ),
                        ("otherwise", expr_const_int("U8", "0")),
                    ),
                ),
            ),
            # Pack + unaligned W2 store with ranged wrapping policy
            stmt_let(15, s_var("Pack", s_obj(("lanes", s_arr(expr_var(13), expr_var(13)))))),
            stmt_store(place_buf("out_i32", tid), expr_var(15), width="W2", policy=ranged_wrap, align=s_str("Element")),
            stmt_store(place_buf("out_u8", tid), expr_var(14), policy=s_str("Trapping")),
            stmt_store(place_buf("out_f32", tid), expr_var(12), policy=s_str("Trapping")),
        ],
    )
    progs = json.loads(run_plugin("emit", "--json", stdin_bytes=make_batch_doc([env])).stdout)
    p = progs[0]
    msl = p["msl"]
    generated_units.append(("lane_full", msl))

    for expected_snippet in (
        "KIR_HELPER_FAULT_WRITE",
        "KIR_HELPER_CHECKED_ARITHMETIC",
        "KIR_HELPER_FLOOR_DIV",
        "KIR_HELPER_FLOOR_REM",
        "KIR_HELPER_RANGED_WRAP",
        "KIR_HELPER_FLOAT_TO_INT",
        "KIR_HELPER_INT_TO_FLOAT_RTZ",
        "kir_floor_div(",
        "kir_floor_rem(",
        "kir_add_overflows(",
        "mulhi(",
        "as_type<uint>(",
        "kir_i64_to_f32_rtz(",
        "kir_f32_to_i64_sat(",
        "kir_wrap_range_i64(",
        "(((constant uint*)k_stage)[0] + 3u) >> 2u",
        "kir_fault_write(",
        "while (true)",
        "break;",
        "!isfinite(",
    ):
        assert expected_snippet in msl, f"missing {expected_snippet!r} in lane_full MSL:\n{msl}"

    bindings = p["dispatch"]["stages"][0]["bindings"]
    assert bindings[-1]["source"] == "FaultRecord", bindings[-1]

    # Multi-program `--json --module` deduplicates helpers cleanly across programs.
    mod = json.loads(
        run_plugin("emit", "--json", "--module", stdin_bytes=make_batch_doc([env, env])).stdout
    )
    assert mod["entries"] == ["kir_lane_ops", "kir_lane_ops_2"]
    assert mod["msl"].count("#ifndef KIR_HELPER_FAULT_WRITE") == 1
    assert mod["msl"].count("#ifndef KIR_HELPER_FLOOR_DIV") == 1
    generated_units.append(("lane_full_module", mod["msl"]))


def verify_math_tiers_and_determinism(generated_units: list[tuple[str, str]]):
    tid = s_var("ThreadId", s_str("X"))

    def make_math_env(prog_name: str, tier: str, determinism: str) -> str:
        x = expr_var(0)
        y = expr_var(1)
        ks = expr_var(2)
        ku = expr_var(3)
        return build_kernel_envelope(
            prog_name=prog_name,
            stage_name=prog_name,
            tier=tier,
            determinism=determinism,
            params=[
                param_buf("in_x", ty_scalar("F32"), "Read"),
                param_buf("in_y", ty_scalar("F32"), "Read"),
                param_buf("in_ks", ty_scalar("I32"), "Read"),
                param_buf("in_ku", ty_scalar("U32"), "Read"),
                param_buf("out", ty_scalar("F32"), "Write"),
            ],
            body=[
                stmt_let(0, expr_load(place_buf("in_x", tid))),
                stmt_let(1, expr_load(place_buf("in_y", tid))),
                stmt_let(2, expr_load(place_buf("in_ks", tid))),
                stmt_let(3, expr_load(place_buf("in_ku", tid))),
                stmt_let(4, expr_math("PointwiseExtremum", x)),
                stmt_let(5, expr_math("Abs", expr_var(4))),
                stmt_let(6, expr_math("Floor", expr_var(5))),
                stmt_let(7, expr_math("Ceil", expr_var(6))),
                stmt_let(8, expr_math("Trunc", expr_var(7))),
                stmt_let(9, expr_math("Sqrt", expr_var(8))),
                stmt_let(10, expr_math("Rsqrt", expr_var(9))),
                stmt_let(11, expr_math("Exp", expr_var(10))),
                stmt_let(12, expr_math("Exp2", expr_var(11))),
                stmt_let(13, expr_math("Log", expr_var(12))),
                stmt_let(14, expr_math("Log2", expr_var(13))),
                stmt_let(15, expr_math("Sin", expr_var(14))),
                stmt_let(16, expr_math("Cos", expr_var(15))),
                stmt_let(17, expr_math("Tanh", expr_var(16))),
                stmt_let(18, expr_math("Erf", expr_var(17))),
                stmt_let(19, expr_math("Pow", expr_var(18), y)),
                stmt_let(20, expr_math("Fmod", expr_var(19), y)),
                stmt_let(21, expr_math("Atan2", expr_var(20), y)),
                stmt_let(22, expr_math("Hypot", expr_var(21), y)),
                stmt_let(23, expr_math("Ldexp", expr_var(22), ks)),
                stmt_let(24, expr_math("Ldexp", expr_var(23), ku)),
                stmt_let(25, expr_math("SinCos", expr_var(24))),
                stmt_let(26, s_var("Pack", s_obj(("lanes", s_arr(x, y))))),
                stmt_let(27, s_var("Fma", s_arr(expr_var(24), expr_var(25), expr_var(26)))),
                stmt_let(28, s_var("Extract", s_obj(("vector", expr_var(27)), ("lane", s_num(0))))),
                stmt_let(29, s_var("Extract", s_obj(("vector", expr_var(27)), ("lane", s_num(1))))),
                stmt_store(place_buf("out", tid), s_var("Arith", s_arr(s_str("Add"), expr_var(28), expr_var(29)))),
            ],
        )

    env_default = make_math_env("math_default", "Default", "Bounded")
    env_det = make_math_env("math_det", "Default", "Deterministic")
    env_det_relaxed = make_math_env("math_det_relaxed", "Relaxed", "Deterministic")
    env_relaxed = make_math_env("math_relaxed", "Relaxed", "Bounded")
    env_unsafe = make_math_env("math_unsafe", "Unsafe", "Bounded")

    msl_default = run_plugin("emit", stdin_bytes=make_batch_doc([env_default])).stdout.decode("utf-8")
    msl_det = run_plugin("emit", stdin_bytes=make_batch_doc([env_det])).stdout.decode("utf-8")
    msl_det_relaxed = run_plugin("emit", stdin_bytes=make_batch_doc([env_det_relaxed])).stdout.decode("utf-8")
    msl_relaxed = run_plugin("emit", stdin_bytes=make_batch_doc([env_relaxed])).stdout.decode("utf-8")
    msl_unsafe = run_plugin("emit", stdin_bytes=make_batch_doc([env_unsafe])).stdout.decode("utf-8")
    generated_units.extend(
        [
            ("math_default", msl_default),
            ("math_det", msl_det),
            ("math_det_relaxed", msl_det_relaxed),
            ("math_relaxed", msl_relaxed),
            ("math_unsafe", msl_unsafe),
        ]
    )

    for snippet in (
        "fabs(",
        "floor(",
        "ceil(",
        "trunc(",
        "precise::sqrt(",
        "(1.0f / precise::sqrt(",
        "precise::exp(",
        "precise::exp2(",
        "precise::log(",
        "precise::log2(",
        "precise::sin(",
        "precise::cos(",
        "precise::tanh(",
        "kir_math_erf(",
        "precise::pow(",
        "fmod(",
        "precise::atan2(",
        "kir_math_hypot(",
        "ldexp(v22, clamp(v2, -2048, 2048))",
        "ldexp(v23, int(min(v3, 2048u)))",
        "kir_math_sincos_precise(",
        "metal::fma(float2(",
    ):
        assert snippet in msl_default, f"missing {snippet!r} in Default/Bounded MSL"
    assert "fast::" not in msl_default
    for forbidden in (
        "kir_math_exp(",
        "kir_math_exp2(",
        "kir_math_log(",
        "kir_math_log2(",
        "kir_math_tanh(",
        "kir_math_pow(",
        "KIR_HELPER_MATH_EXP",
    ):
        assert forbidden not in msl_default, f"unexpected {forbidden!r} in Default/Bounded MSL"

    for det_msl in (msl_det, msl_det_relaxed):
        for snippet in (
            "#pragma clang fp contract(off)",
            "kir_math_exp(",
            "kir_math_exp2(",
            "kir_math_log(",
            "kir_math_log2(",
            "kir_math_tanh(",
            "kir_math_erf(",
            "kir_math_pow(",
            "kir_math_atan2(",
            "KIR_HELPER_MATH_SCALE",
            "KIR_HELPER_MATH_EXP",
            "KIR_HELPER_MATH_EXP2",
            "KIR_HELPER_MATH_LOG_PARTS",
            "KIR_HELPER_MATH_LOG",
            "KIR_HELPER_MATH_LOG2",
            "KIR_HELPER_MATH_TANH",
            "KIR_HELPER_MATH_ERF",
            "KIR_HELPER_MATH_POW",
            "KIR_HELPER_MATH_SINCOS",
            "KIR_HELPER_MATH_ATAN2",
        ):
            assert snippet in det_msl, f"missing {snippet!r} in Deterministic MSL"
        assert "fast::" not in det_msl
    for snippet in (
        "kir_math_sincos(v14).x",
        "kir_math_sincos(v15).y",
        "kir_math_sincos(v24)",
    ):
        assert snippet in msl_det, f"missing {snippet!r} in Default/Deterministic MSL"
    assert msl_det.index("KIR_HELPER_MATH_SCALE") < msl_det.index("KIR_HELPER_MATH_EXP")
    assert msl_det.index("KIR_HELPER_MATH_LOG_PARTS") < msl_det.index("KIR_HELPER_MATH_LOG\n")

    for fast_msl in (msl_relaxed, msl_unsafe):
        for snippet in (
            "fast::sqrt(",
            "fast::rsqrt(",
            "fast::exp(",
            "fast::exp2(",
            "fast::log(",
            "fast::log2(",
            "fast::sin(",
            "fast::cos(",
            "fast::tanh(",
            "kir_math_erf(",
            "fast::pow(",
            "fast::atan2(",
            "kir_math_sincos_fast(",
        ):
            assert snippet in fast_msl, f"missing {snippet!r} in Relaxed/Unsafe Bounded MSL"
        assert "kir_math_exp(" not in fast_msl
        assert "precise::exp(" not in fast_msl

    mod = json.loads(
        run_plugin("emit", "--json", "--module", stdin_bytes=make_batch_doc([env_default, env_det])).stdout
    )
    assert mod["entries"] == ["kir_math_default", "kir_math_det"]
    for guard in (
        "#ifndef KIR_HELPER_MATH_SCALE\n",
        "#ifndef KIR_HELPER_MATH_EXP\n",
        "#ifndef KIR_HELPER_MATH_EXP2\n",
        "#ifndef KIR_HELPER_MATH_LOG_PARTS\n",
        "#ifndef KIR_HELPER_MATH_POW\n",
        "#ifndef KIR_HELPER_MATH_SINCOS\n",
        "#ifndef KIR_HELPER_MATH_HYPOT\n",
    ):
        assert mod["msl"].count(guard) == 1, f"expected single {guard!r} in merged module"
    for mode_msl in (msl_det, msl_det_relaxed, msl_relaxed, msl_unsafe):
        assert "kir_math_hypot(" in mode_msl
    assert "if (uh < 0x08000000u)" in mod["msl"]
    assert mod["msl"].index("uy == 0x7f800000u || ux == 0x7f800000u") < mod["msl"].index("uy > 0x7f800000u || ux > 0x7f800000u")
    generated_units.append(("math_module", mod["msl"]))


def verify_f16_bf16_and_narrowing(generated_units: list[tuple[str, str]]):
    tid = s_var("ThreadId", s_str("X"))
    env = build_kernel_envelope(
        prog_name="narrow_floats",
        stage_name="narrow_floats",
        params=[
            param_buf("in_f16", ty_scalar("F16"), "Read"),
            param_buf("in_bf16", ty_scalar("Bf16"), "Read"),
            param_buf("in_u32", ty_scalar("U32"), "Read"),
            param_buf("out_f16", ty_scalar("F16"), "Write"),
            param_buf("out_bf16", ty_scalar("Bf16"), "Write"),
            param_buf("out_f32", ty_scalar("F32"), "Write"),
            param_buf("out_u32", ty_scalar("U32"), "Write"),
        ],
        body=[
            stmt_let(0, expr_load(place_buf("in_f16", tid))),
            stmt_let(1, expr_load(place_buf("in_f16", tid), width="W4", align=s_var("Bytes", s_num(8)))),
            stmt_let(2, expr_load(place_buf("in_bf16", tid))),
            stmt_let(3, expr_load(place_buf("in_bf16", tid), width="W2", align=s_str("Element"))),
            stmt_let(
                4,
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_var(0)),
                        ("to", s_str("F16")),
                        ("policy", s_str("Plain")),
                        ("rounding", s_str("NearestEven")),
                    ),
                ),
            ),
            stmt_let(
                5,
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_var(0)),
                        ("to", s_str("F16")),
                        ("policy", s_str("Trapping")),
                        ("rounding", s_str("TowardZero")),
                    ),
                ),
            ),
            stmt_let(
                6,
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_var(2)),
                        ("to", s_str("Bf16")),
                        ("policy", s_str("Trapping")),
                        ("rounding", s_str("NearestEven")),
                    ),
                ),
            ),
            stmt_let(
                7,
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_var(6)),
                        ("to", s_str("F32")),
                        ("policy", s_str("Plain")),
                        ("rounding", s_str("NearestEven")),
                    ),
                ),
            ),
            stmt_let(8, expr_float_from_bits(expr_load(place_buf("in_u32", tid)), "Half")),
            stmt_let(9, expr_float_from_bits(expr_load(place_buf("in_u32", tid)), "Brain")),
            stmt_let(10, expr_float_to_bits(expr_var(8), "Half")),
            stmt_let(11, expr_float_to_bits(expr_var(9), "Brain")),
            stmt_store(place_buf("out_f16", tid), expr_var(1), width="W4", align=s_var("Bytes", s_num(8))),
            stmt_store(place_buf("out_bf16", tid), expr_var(3), width="W2"),
            stmt_store(place_buf("out_f32", tid), s_var("Arith", s_arr(s_str("Add"), expr_var(7), expr_var(8)))),
            stmt_store(place_buf("out_u32", tid), s_var("Arith", s_arr(s_str("BitXor"), expr_var(10), expr_var(11)))),
            stmt_store(place_buf("out_f16", tid), expr_var(4)),
            stmt_store(place_buf("out_f16", tid), expr_var(5)),
        ],
    )
    progs = json.loads(run_plugin("emit", "--json", stdin_bytes=make_batch_doc([env])).stdout)
    msl = progs[0]["msl"]
    generated_units.append(("narrow_floats", msl))

    for snippet in (
        "device const half* b_in_f16 [[buffer(0)]]",
        "device const bfloat* b_in_bf16 [[buffer(1)]]",
        "device half* b_out_f16 [[buffer(3)]]",
        "device bfloat* b_out_bf16 [[buffer(4)]]",
        "KIR_HELPER_FLOAT16",
        "KIR_HELPER_BFLOAT16",
        "float(b_in_f16[",
        "float4((*(device const half4*)(b_in_f16 + (",
        "kir_bf16_to_f32(b_in_bf16[",
        "kir_bf16x2_to_f32(ushort2(*(device const packed_ushort2*)(b_in_bf16 + (",
        "(*(device half4*)(b_out_f16 + (",
        "(*(device packed_ushort2*)(b_out_bf16 + (",
        "kir_f32x2_to_bf16_rne(",
        "half(",
        "kir_f32_to_f16_rtz(",
        "kir_f32_to_bf16_rne(",
        "as_type<bfloat>(kir_t",
        "0x7c00u",
        "0x7f80u",
        "float(as_type<half>(ushort((",
        "as_type<float>(((",
        "uint(as_type<ushort>(half(",
        "uint(kir_f32_to_bf16_rne(",
    ):
        assert snippet in msl, f"missing {snippet!r} in narrow_floats MSL:\n{msl}"
    assert "bfloat(" not in msl, f"unexpected bare bfloat(...) cast in narrow_floats MSL:\n{msl}"
    assert "bfloat2(" not in msl, f"unexpected bare bfloat2(...) cast in narrow_floats MSL:\n{msl}"
    assert "kir_f32_to_f16_rne" not in msl
    assert "kir_bf16_bits_to_f32" not in msl

    bindings = progs[0]["dispatch"]["stages"][0]["bindings"]
    assert bindings[-1]["source"] == "FaultRecord", bindings[-1]


def verify_bf16_subnormal_safety(generated_units: list[tuple[str, str]]):
    tid = s_var("ThreadId", s_str("X"))
    # f64 bits for smallest positive bf16 subnormal (2^-133 = 0x0001 << 16 in f32): 0x37a0_0000_0000_0000 = 4008203594179248128
    priv_bf16_lut = s_obj(
        ("name", s_str("bf16_subnormals")),
        ("elem", ty_scalar("Bf16")),
        ("len", s_var("Literal", s_num(2))),
        ("max_len", "(null)"),
        ("init", s_arr(s_var("Float", s_obj(("ty", s_str("F32")), ("value", s_num(4008203594179248128)))), s_var("Float", s_obj(("ty", s_str("F32")), ("value", s_num(0)))))),
    )
    env = build_kernel_envelope(
        prog_name="bf16_subnormals",
        stage_name="bf16_subnormals",
        determinism="Deterministic",
        private_arrays=[priv_bf16_lut],
        params=[
            param_buf("in_bf16", ty_scalar("Bf16"), "Read"),
            param_buf("in_u32", ty_scalar("U32"), "Read"),
            param_buf("out_bf16", ty_scalar("Bf16"), "Write"),
            param_buf("out_u32", ty_scalar("U32"), "Write"),
        ],
        body=[
            stmt_let(0, expr_load(place_buf("in_bf16", tid))),
            stmt_let(1, expr_load(place_buf("in_bf16", tid), width="W2", align=s_var("Bytes", s_num(4)))),
            stmt_let(2, expr_load(place_buf("in_bf16", tid), width="W4", align=s_str("Element"))),
            stmt_let(3, expr_load(place_priv("bf16_subnormals", expr_const_int("U32", "0")))),
            stmt_let(4, expr_float_from_bits(expr_load(place_buf("in_u32", tid)), "Brain")),
            stmt_let(
                5,
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_var(4)),
                        ("to", s_str("Bf16")),
                        ("policy", s_str("Plain")),
                        ("rounding", s_str("NearestEven")),
                    ),
                ),
            ),
            stmt_let(
                6,
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_var(4)),
                        ("to", s_str("Bf16")),
                        ("policy", s_str("Trapping")),
                        ("rounding", s_str("TowardZero")),
                    ),
                ),
            ),
            stmt_let(
                7,
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_var(5)),
                        ("to", s_str("F32")),
                        ("policy", s_str("Plain")),
                        ("rounding", s_str("NearestEven")),
                    ),
                ),
            ),
            stmt_let(8, expr_float_to_bits(s_var("Arith", s_arr(s_str("Add"), expr_var(0), expr_var(7))), "Brain")),
            stmt_store(place_buf("out_u32", tid), expr_var(8)),
            stmt_store(place_buf("out_bf16", tid), expr_var(3)),
            stmt_store(place_buf("out_bf16", tid), expr_var(1), width="W2", align=s_var("Bytes", s_num(4))),
            stmt_store(place_buf("out_bf16", tid), expr_var(2), width="W4", align=s_str("Element")),
            stmt_store(place_buf("out_bf16", tid), expr_var(6)),
        ],
    )
    progs = json.loads(run_plugin("emit", "--json", stdin_bytes=make_batch_doc([env])).stdout)
    msl = progs[0]["msl"]
    generated_units.append(("bf16_subnormals", msl))

    for snippet in (
        "KIR_HELPER_BFLOAT16",
        "as_type<bfloat>(static_cast<ushort>(0x0001u))",
        "as_type<bfloat>(static_cast<ushort>(0x0000u))",
        "static inline float kir_bf16_to_f32(bfloat x)",
        "as_type<float>(static_cast<uint>(as_type<ushort>(x)) << 16u);",
        "if ((bits & 0x7fffffffu) > 0x7f800000u)",
        "uint rounding_bias = 0x7fffu + ((bits >> 16u) & 1u);",
        "kir_bf16_to_f32(b_in_bf16[",
        "kir_bf16x2_to_f32(*(device const ushort2*)(b_in_bf16 + (",
        "kir_bf16x4_to_f32(ushort4(*(device const packed_ushort4*)(b_in_bf16 + (",
        "kir_bf16_to_f32(kir_bf16_subnormals_c_bf16_subnormals[",
        "as_type<float>(((",
        "as_type<bfloat>(kir_f32_to_bf16_rne(",
        "kir_f32_to_bf16_rtz(",
        "kir_bf16_to_f32(v5)",
        "uint(kir_f32_to_bf16_rne(",
        "(*(device ushort2*)(b_out_bf16 + (",
        "kir_f32x2_to_bf16_rne(",
        "(*(device packed_ushort4*)(b_out_bf16 + (",
        "kir_f32x4_to_bf16_rne(",
    ):
        assert snippet in msl, f"missing {snippet!r} in bf16_subnormals MSL:\n{msl}"

    for forbidden in (
        "bfloat(",
        "bfloat2(",
        "bfloat4(",
        "float(b_",
        "float(v",
        "float2(",
        "float4(",
    ):
        assert forbidden not in msl, f"forbidden bare narrow cast {forbidden!r} in bf16_subnormals MSL:\n{msl}"

    assert "KIR_HELPER_FLOAT16" not in msl, f"unexpected F16 helper in bf16-only unit:\n{msl}"


def verify_packed_buffers_and_int_dot(generated_units: list[tuple[str, str]]):
    tid = s_var("ThreadId", s_str("X"))
    env = build_kernel_envelope(
        prog_name="packed_dot",
        stage_name="packed_dot",
        params=[
            param_packed_buf("weights", bits=4, block=32, access="Read"),
            param_packed_buf("q8", bits=8, block=32, access="Read"),
            param_buf("out_i32", ty_scalar("I32"), "Write"),
        ],
        body=[
            stmt_let(0, expr_packed_load(place_buf("weights", tid), width="W1")),
            stmt_let(1, expr_packed_load(place_buf("weights", tid), width="W2", align=s_var("Bytes", s_num(2)))),
            stmt_let(2, expr_packed_load(place_buf("weights", tid), width="W2", align=s_str("Element"))),
            stmt_let(3, expr_packed_load(place_buf("q8", tid), width="W4", align=s_var("Bytes", s_num(4)))),
            stmt_let(4, expr_packed_load(place_buf("q8", tid), width="W4", align=s_str("Element"))),
            stmt_let(5, expr_int_dot(expr_var(3), expr_var(4), expr_const_int("I32", "0"), True, True)),
            stmt_let(6, expr_int_dot(expr_var(1), expr_var(2), expr_var(5), True, False)),
            stmt_let(7, expr_int_dot(expr_var(0), expr_var(3), expr_var(6), False, True)),
            stmt_let(8, expr_int_dot(expr_var(0), expr_var(4), expr_var(7), False, False)),
            stmt_store(place_buf("out_i32", tid), expr_var(8)),
        ],
    )
    progs = json.loads(run_plugin("emit", "--json", stdin_bytes=make_batch_doc([env])).stdout)
    p = progs[0]
    msl = p["msl"]
    generated_units.append(("packed_dot", msl))

    for snippet in (
        "device const uchar* b_weights [[buffer(0)]]",
        "device const uchar* b_q8 [[buffer(1)]]",
        "KIR_HELPER_PACKED_LOAD",
        "KIR_HELPER_INT_DOT",
        "static_cast<uint>(b_weights[",
        "static_cast<uint>(*(device const ushort*)(b_weights + (",
        "kir_packed_load_u16(b_weights, static_cast<ulong>(",
        "(*(device const uint*)(b_q8 + (",
        "kir_packed_load_u32(b_q8, static_cast<ulong>(",
        "kir_int_dot_ss(",
        "kir_int_dot_su(",
        "kir_int_dot_us(",
        "kir_int_dot_uu(",
        "as_type<char4>(",
        "as_type<uchar4>(",
        "packed_uchar2",
        "packed_uchar4",
    ):
        assert snippet in msl, f"missing {snippet!r} in packed_dot MSL:\n{msl}"

    bindings = p["dispatch"]["stages"][0]["bindings"]
    assert bindings[0]["source"]["Param"]["Buffer"]["elem"] == {"Packed": {"bits": 4, "block": 32}}, bindings[0]
    assert bindings[1]["source"]["Param"]["Buffer"]["elem"] == {"Packed": {"bits": 8, "block": 32}}, bindings[1]

    mod = json.loads(run_plugin("emit", "--json", "--module", stdin_bytes=make_batch_doc([env, env])).stdout)
    assert mod["msl"].count("#ifndef KIR_HELPER_PACKED_LOAD") == 1
    assert mod["msl"].count("#ifndef KIR_HELPER_INT_DOT") == 1
    generated_units.append(("packed_dot_module", mod["msl"]))


def verify_decimal_d64_and_sqrt(single_envelope: str, generated_units: list[tuple[str, str]]):
    tid = s_var("ThreadId", s_str("X"))
    dec_env = build_kernel_envelope(
        prog_name="dec_full",
        stage_name="dec_full",
        params=[
            param_buf("in_d64", ty_scalar("I64"), "Read"),
            param_buf("in_u64", ty_scalar("U64"), "Read"),
            param_buf("in_dec", ty_decimal(), "Read"),
            param_buf("out_d64", ty_scalar("I64"), "Write"),
            param_buf("out_dec", ty_decimal(), "Write"),
            param_buf("out_i64", ty_scalar("I64"), "Write"),
            param_buf("out_u64", ty_scalar("U64"), "Write"),
            param_buf("out_bool", ty_scalar("Bool"), "Write"),
        ],
        body=[
            stmt_let(0, expr_dec(s_str("Widen"), expr_load(place_buf("in_d64", tid)))),
            stmt_let(1, expr_dec(s_str("FromInt"), expr_load(place_buf("in_d64", tid)))),
            stmt_let(2, expr_dec(s_str("FromInt"), expr_load(place_buf("in_u64", tid)))),
            stmt_let(3, expr_dec(s_str("Add"), expr_var(0), expr_var(1))),
            stmt_let(4, expr_dec(s_str("Sub"), expr_var(3), expr_var(2))),
            stmt_let(5, expr_dec(s_str("Mul"), expr_var(4), expr_load(place_buf("in_dec", tid)))),
            stmt_let(6, expr_dec(s_str("Div"), expr_var(5), expr_var(1))),
            stmt_let(7, expr_dec(s_str("Neg"), expr_var(6))),
            stmt_let(8, expr_dec(s_str("Sqrt"), expr_var(7))),
            s_var(
                "If",
                s_obj(
                    ("cond", expr_dec(s_str("IsBad"), expr_var(8))),
                    ("then_block", s_arr(s_var("Fault", s_obj(("code", s_num(2147483650)), ("detail", "(null)"))))),
                    ("else_block", s_arr()),
                ),
            ),
            stmt_let(9, expr_dec(s_var("Compare", s_str("Lt")), expr_var(8), expr_var(0))),
            stmt_let(10, expr_dec(s_var("Compare", s_str("Ge")), expr_var(8), expr_var(0))),
            stmt_let(11, expr_dec(s_str("Store"), expr_var(8))),
            stmt_let(12, expr_dec(s_var("Mantissa", s_str("I64")), expr_var(11))),
            stmt_let(13, expr_dec(s_var("ToInt", s_obj(("mode", s_str("HalfEven")), ("to", s_str("I64")))), expr_var(8))),
            stmt_let(14, expr_dec(s_var("ToInt", s_obj(("mode", s_str("Floor")), ("to", s_str("U64")))), expr_var(8))),
            stmt_let(15, expr_dec(s_var("Mantissa", s_str("I64")), expr_var(13))),
            stmt_let(16, expr_dec(s_var("Mantissa", s_str("U64")), expr_var(14))),
            s_var("Var", s_obj(("var", s_num(17)), ("ty", ty_decimal()))),
            s_var("Assign", s_obj(("var", s_num(17)), ("value", expr_var(8)))),
            stmt_store(place_buf("out_d64", tid), expr_var(12)),
            stmt_store(place_buf("out_dec", tid), expr_var(17)),
            stmt_store(place_buf("out_i64", tid), expr_var(15)),
            stmt_store(place_buf("out_u64", tid), expr_var(16)),
            stmt_store(place_buf("out_bool", tid), s_var("Arith", s_arr(s_str("Or"), expr_var(9), expr_var(10)))),
        ],
    )
    progs = json.loads(run_plugin("emit", "--json", stdin_bytes=make_batch_doc([dec_env])).stdout)
    msl = progs[0]["msl"]
    generated_units.append(("dec_full", msl))

    for snippet in (
        "KIR_HELPER_DECIMAL128_TYPE",
        "KIR_HELPER_DECIMAL128_CORE",
        "KIR_HELPER_DECIMAL128_SQRT",
        "struct alignas(8) kir_dec128",
        "device const kir_dec128* b_in_dec",
        "device kir_dec128* b_out_dec",
        "kir_dec_widen(",
        "kir_dec_from_i64(",
        "kir_dec_from_u64(",
        "kir_dec_add(",
        "kir_dec_sub(",
        "kir_dec_mul(",
        "kir_dec_div(",
        "kir_dec_neg(",
        "kir_dec_sqrt(",
        "(kir_dec_cmp(",
        "kir_dec_store(",
        "kir_dec_to_int(",
        "as_type<long>((v11).lo)",
        "(v14).lo",
        ".bad != 0u",
        "kir_fault_write(",
    ):
        assert snippet in msl, f"missing {snippet!r} in dec_full MSL"
    assert msl.index("KIR_HELPER_DECIMAL128_TYPE") < msl.index("KIR_HELPER_DECIMAL128_CORE")
    assert msl.index("KIR_HELPER_DECIMAL128_CORE") < msl.index("KIR_HELPER_DECIMAL128_SQRT")
    assert progs[0]["dispatch"]["stages"][0]["bindings"][-1]["source"] == "FaultRecord"

    # Record containing a Decimal128 field emits only KIR_HELPER_DECIMAL128_TYPE before the record struct.
    price_rec = ty_record("PriceRow", 32, 8, [("id", 0, ty_scalar("U64")), ("amt", 8, ty_decimal())])
    rec_env = build_kernel_envelope(
        prog_name="dec_rec",
        stage_name="dec_rec",
        params=[
            param_buf("src", price_rec, "Read"),
            param_buf("dst", price_rec, "Write"),
        ],
        body=[stmt_store(place_buf("dst", tid), expr_load(place_buf("src", tid)))],
    )
    rec_msl = run_plugin("emit", stdin_bytes=make_batch_doc([rec_env])).stdout.decode("utf-8")
    generated_units.append(("dec_rec", rec_msl))
    assert "KIR_HELPER_DECIMAL128_TYPE" in rec_msl
    assert "KIR_HELPER_DECIMAL128_CORE" not in rec_msl
    assert "KIR_HELPER_DECIMAL128_SQRT" not in rec_msl
    assert rec_msl.index("KIR_HELPER_DECIMAL128_TYPE") < rec_msl.index("struct alignas(8) kir_rec_PriceRow")

    # Batched `--json --module`: non-decimal + two decimal programs deduplicate helpers once
    # while keeping each program's `isolated_msl` self-contained and zero-bloat for non-decimal.
    mod = json.loads(
        run_plugin("emit", "--json", "--module", stdin_bytes=make_batch_doc([single_envelope, dec_env, dec_env])).stdout
    )
    assert mod["entries"] == ["kir_k0", "kir_dec_full", "kir_dec_full_2"]
    for guard in (
        "#ifndef KIR_HELPER_DECIMAL128_TYPE\n",
        "#ifndef KIR_HELPER_DECIMAL128_CORE\n",
        "#ifndef KIR_HELPER_DECIMAL128_SQRT\n",
    ):
        assert mod["msl"].count(guard) == 1, f"expected single {guard!r} in merged module"
        assert guard not in mod["programs"][0]["isolated_msl"]
        assert mod["programs"][1]["isolated_msl"].count(guard) == 1
        assert mod["programs"][2]["isolated_msl"].count(guard) == 1
    generated_units.append(("dec_module", mod["msl"]))


def place_shared(name: str, idx: str) -> str:
    return s_var("Shared", s_obj(("array", s_str(name)), ("index", idx)))


def shared_arr(name: str, elem_ty: str, length: int) -> str:
    return s_obj(
        ("name", s_str(name)),
        ("elem", elem_ty),
        ("len", s_var("Literal", s_num(length))),
        ("stride", "(null)"),
        ("max_len", "(null)"),
    )


def verify_cooperative_folds_scans_atomics(generated_units: list[tuple[str, str]]):
    tid = s_var("ThreadId", s_str("X"))
    fold_wg_sum = s_var(
        "Fold",
        s_obj(
            ("op", s_str("Sum")),
            ("ty", s_str("F32")),
            ("domain", s_obj(("count", s_var("Literal", s_num(1024))), ("index", s_num(10)), ("elem", expr_load(place_buf("in_f", expr_var(10)))))),
            ("scope", s_str("Workgroup")),
            ("order", s_var("Defined", s_obj(("partials", s_num(256)), ("tree", "(null)"), ("grid", "(null)")))),
            ("result", s_num(11)),
        ),
    )
    fold_wg_argmax = s_var(
        "Fold",
        s_obj(
            ("op", s_str("ArgMax")),
            ("ty", s_str("I64")),
            ("domain", s_obj(("count", s_var("Literal", s_num(512))), ("index", s_num(12)), ("elem", expr_load(place_buf("in_f", expr_var(12)))))),
            ("scope", s_str("Workgroup")),
            ("order", s_var("Defined", s_obj(("partials", s_num(128)), ("tree", "(null)"), ("grid", "(null)")))),
            ("result", s_num(13)),
        ),
    )
    fold_sg_min = s_var(
        "Fold",
        s_obj(
            ("op", s_str("Min")),
            ("ty", s_str("F32")),
            ("domain", s_obj(("count", s_var("Literal", s_num(64))), ("index", s_num(14)), ("elem", expr_load(place_buf("in_f", expr_var(14)))))),
            ("scope", s_str("Subgroup")),
            ("order", s_var("Defined", s_obj(("partials", s_num(32)), ("tree", "(null)"), ("grid", "(null)")))),
            ("result", s_num(15)),
        ),
    )
    fold_sg_all = s_var(
        "Fold",
        s_obj(
            ("op", s_str("All")),
            ("ty", s_str("Bool")),
            ("domain", s_obj(("count", s_var("Literal", s_num(32))), ("index", s_num(16)), ("elem", s_var("Compare", s_arr(s_str("Gt"), expr_load(place_buf("in_f", expr_var(16))), expr_const_f32_bits(0)))))),
            ("scope", s_str("Subgroup")),
            ("order", s_str("Target")),
            ("result", s_num(17)),
        ),
    )
    fold_serial_prod = s_var(
        "Fold",
        s_obj(
            ("op", s_str("Product")),
            ("ty", s_str("I64")),
            ("domain", s_obj(("count", s_var("Literal", s_num(8))), ("index", s_num(18)), ("elem", expr_load(place_buf("in_i64", expr_var(18)))))),
            ("scope", s_str("Serial")),
            ("order", s_var("Defined", s_obj(("partials", s_num(4)), ("tree", "(null)"), ("grid", "(null)")))),
            ("result", s_num(19)),
        ),
    )
    scan_inc = s_var(
        "Scan",
        s_obj(
            ("op", s_str("Sum")),
            ("total", s_str("Inclusive")),
            ("domain", s_obj(("count", s_var("Literal", s_num(64))), ("index", s_num(20)), ("elem", expr_load(place_buf("in_f", expr_var(20)))))),
            ("order", s_var("Blocked", s_obj(("block", s_var("Literal", s_num(64))), ("carry_order", s_str("Ascending"))))),
            ("output", place_buf("out_f", expr_var(20))),
        ),
    )
    env = build_kernel_envelope(
        prog_name="coop_full",
        stage_name="coop_full",
        domain="Cooperative",
        determinism="Deterministic",
        workgroup=(256, 1, 1),
        shared_arrays=[shared_arr("buf", ty_scalar("F32"), 256), shared_arr("tickets", ty_scalar("U32"), 1)],
        params=[
            param_buf("in_f", ty_scalar("F32"), "Read"),
            param_buf("in_i64", ty_scalar("I64"), "Read"),
            param_buf("in_i32", ty_scalar("I32"), "Read"),
            param_buf("out_f", ty_scalar("F32"), "ReadWrite"),
            param_buf("out_i64", ty_scalar("I64"), "Write"),
            param_buf("out_u32", ty_scalar("U32"), "ReadWrite"),
        ],
        body=[
            stmt_let(0, s_str("SubgroupLane")),
            stmt_let(1, s_str("SubgroupWidth")),
            stmt_store(place_shared("buf", tid), expr_load(place_buf("in_f", tid))),
            s_str("Barrier"),
            s_var("Fence", s_obj(("scope", s_str("Workgroup")), ("order", s_str("AcquireRelease")))),
            s_var("Fence", s_obj(("scope", s_str("Device")), ("order", s_str("Release")))),
            stmt_let(2, s_var("SubgroupBroadcast", s_obj(("value", expr_load(place_shared("buf", tid))), ("lane", expr_const_int("U32", "0"))))),
            stmt_let(3, s_var("SubgroupShuffle", s_obj(("value", expr_load(place_buf("in_i64", tid))), ("src_lane", expr_var(0))))),
            stmt_let(4, s_var("WorkgroupBroadcast", s_obj(("value", expr_var(2))))),
            s_var(
                "Atomic",
                s_obj(
                    ("op", s_str("Add")),
                    ("scope", s_str("Workgroup")),
                    ("order", s_str("AcquireRelease")),
                    ("target", place_shared("tickets", expr_const_int("U32", "0"))),
                    ("value", expr_const_int("U32", "1")),
                    ("expected", "(null)"),
                    ("result", s_num(5)),
                ),
            ),
            s_var(
                "Atomic",
                s_obj(
                    ("op", s_str("Add")),
                    ("scope", s_str("Device")),
                    ("order", s_str("Relaxed")),
                    ("target", place_buf("out_f", expr_const_int("U32", "0"))),
                    ("value", expr_var(4)),
                    ("expected", "(null)"),
                    ("result", "(null)"),
                ),
            ),
            s_var(
                "Atomic",
                s_obj(
                    ("op", s_str("CompareExchange")),
                    ("scope", s_str("Device")),
                    ("order", s_str("AcquireRelease")),
                    ("target", place_buf("out_u32", expr_const_int("U32", "0"))),
                    ("value", expr_var(1)),
                    ("expected", expr_var(5)),
                    ("result", s_num(6)),
                ),
            ),
            stmt_let(7, s_var("Dot", s_obj(("a", expr_load(place_buf("in_f", tid), width="W4")), ("b", expr_load(place_shared("buf", tid), width="W4")), ("width", s_str("W4")), ("order", s_str("Target"))))),
            stmt_let(8, s_var("Dot", s_obj(("a", expr_load(place_buf("in_i32", tid), width="W4")), ("b", expr_load(place_buf("in_i32", tid), width="W4")), ("width", s_str("W4")), ("order", s_str("Target"))))),
            fold_wg_sum,
            fold_wg_argmax,
            fold_sg_min,
            fold_sg_all,
            fold_serial_prod,
            scan_inc,
            stmt_store(place_buf("out_f", tid), s_var("Arith", s_arr(s_str("Add"), s_var("Arith", s_arr(s_str("Add"), expr_var(11), expr_var(15))), expr_var(7)))),
            stmt_store(place_buf("out_i64", tid), s_var("Arith", s_arr(s_str("Add"), s_var("Arith", s_arr(s_str("Add"), expr_var(13), expr_var(19))), expr_var(3)))),
            stmt_store(place_buf("out_u32", tid), expr_var(6)),
        ],
    )
    progs = json.loads(run_plugin("emit", "--json", stdin_bytes=make_batch_doc([env])).stdout)
    msl = progs[0]["msl"]
    generated_units.append(("coop_full", msl))

    for snippet in (
        "uint kir_sl [[thread_index_in_simdgroup]]",
        "threadgroup float sh_buf[256];",
        "threadgroup uint sh_tickets[1];",
        "threadgroup float kir_fold_v_float[256];",
        "threadgroup uint kir_fold_i[128];",
        "threadgroup float kir_wb",
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        "atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);",
        "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);",
        "simd_broadcast(",
        "kir_simd_shuffle_u64(",
        "atomic_fetch_add_explicit((threadgroup atomic_uint*)(&sh_tickets[",
        "kir_atomic_add_f32((device atomic_uint*)(&b_out_f[",
        "atomic_compare_exchange_weak_explicit((device atomic_uint*)(&b_out_u32[",
        "dot(",
        "kir_outranks_max(",
        "kir_outranks_min(",
        "KIR_HELPER_ORDERED_CLASS",
        "KIR_HELPER_OUTRANKS_MAX",
        "KIR_HELPER_OUTRANKS_MIN",
        "KIR_HELPER_SIMD_SHUFFLE64",
        "KIR_HELPER_ATOMIC_FLOAT",
        "simd_all(",
        "if (!",
        "kir_fold_v_float[kir_tid.x + 32u]",
    ):
        assert snippet in msl, f"missing {snippet!r} in coop_full MSL"

    # Dedicated PR 3 fold fast-path tests:
    # 1. Target-order subgroup f32 Sum -> simd_sum
    # 2. Workgroup bool All (wg=256) -> compact threadgroup bool[8] + simd_all + early break
    # 3. Workgroup Defined(partials=512, wg=256) -> unrolled registers fN_v0/fN_v1, TG[256], fused step-32
    # 4. Workgroup integer non-arg Max (I64) -> zero kir_fold_i index array
    fold_opt_env = build_kernel_envelope(
        prog_name="fold_opts",
        stage_name="fold_opts",
        domain="Cooperative",
        determinism="Bounded",
        workgroup=(256, 1, 1),
        params=[
            param_buf("in_f", ty_scalar("F32"), "Read"),
            param_buf("in_i64", ty_scalar("I64"), "Read"),
            param_buf("out_f", ty_scalar("F32"), "Write"),
            param_buf("out_i64", ty_scalar("I64"), "Write"),
            param_buf("out_b", ty_scalar("Bool"), "Write"),
        ],
        body=[
            s_var(
                "Fold",
                s_obj(
                    ("op", s_str("Sum")),
                    ("ty", s_str("F32")),
                    ("domain", s_obj(("count", s_var("Literal", s_num(128))), ("index", s_num(0)), ("elem", expr_load(place_buf("in_f", expr_var(0)))))),
                    ("scope", s_str("Subgroup")),
                    ("order", s_str("Target")),
                    ("result", s_num(1)),
                ),
            ),
            s_var(
                "Fold",
                s_obj(
                    ("op", s_str("All")),
                    ("ty", s_str("Bool")),
                    ("domain", s_obj(("count", s_var("Literal", s_num(512))), ("index", s_num(2)), ("elem", s_var("Compare", s_arr(s_str("Gt"), expr_load(place_buf("in_f", expr_var(2))), expr_const_f32_bits(0)))))),
                    ("scope", s_str("Workgroup")),
                    ("order", s_str("Target")),
                    ("result", s_num(3)),
                ),
            ),
            s_var(
                "Fold",
                s_obj(
                    ("op", s_str("Sum")),
                    ("ty", s_str("F32")),
                    ("domain", s_obj(("count", s_var("Literal", s_num(1024))), ("index", s_num(4)), ("elem", expr_load(place_buf("in_f", expr_var(4)))))),
                    ("scope", s_str("Workgroup")),
                    ("order", s_var("Defined", s_obj(("partials", s_num(512)), ("tree", "(null)"), ("grid", "(null)")))),
                    ("result", s_num(5)),
                ),
            ),
            s_var(
                "Fold",
                s_obj(
                    ("op", s_str("Max")),
                    ("ty", s_str("I64")),
                    ("domain", s_obj(("count", s_var("Literal", s_num(512))), ("index", s_num(6)), ("elem", expr_load(place_buf("in_i64", expr_var(6)))))),
                    ("scope", s_str("Workgroup")),
                    ("order", s_var("Defined", s_obj(("partials", s_num(256)), ("tree", "(null)"), ("grid", "(null)")))),
                    ("result", s_num(7)),
                ),
            ),
            stmt_store(place_buf("out_f", tid), s_var("Arith", s_arr(s_str("Add"), expr_var(1), expr_var(5)))),
            stmt_store(place_buf("out_i64", tid), expr_var(7)),
            stmt_store(place_buf("out_b", tid), expr_var(3)),
        ],
    )
    fold_opt_msl = run_plugin("emit", stdin_bytes=make_batch_doc([fold_opt_env])).stdout.decode("utf-8")
    generated_units.append(("fold_opts", fold_opt_msl))
    for snippet in (
        "simd_sum(",
        "threadgroup bool kir_fold_v_bool[8];",
        "threadgroup float kir_fold_v_float[256];",
        "threadgroup long kir_fold_v_long[256];",
        "simd_all(",
        "if (kir_sl == 0u) { kir_fold_v_bool[kir_tid.x / 32u] =",
        "_v0 =",
        "_v1 =",
        "kir_fold_v_float[kir_tid.x + 32u]",
        "kir_fold_v_long[kir_tid.x + 32u]",
    ):
        assert snippet in fold_opt_msl, f"missing {snippet!r} in fold_opts MSL:\n{fold_opt_msl}"
    assert "kir_fold_i" not in fold_opt_msl, f"unexpected kir_fold_i for integer non-arg Max:\n{fold_opt_msl}"
    assert "kir_fold_v_uint" not in fold_opt_msl, f"unexpected kir_fold_v_uint for bool All:\n{fold_opt_msl}"


def verify_tiles_epilogues_and_matmul2d(generated_units: list[tuple[str, str]]):
    spec_f32 = s_obj(("elem", s_str("F32")), ("shape", s_obj(("m", s_num(8)), ("n", s_num(8)), ("k", s_num(8)))))
    spec_f16 = s_obj(("elem", s_str("F16")), ("shape", s_obj(("m", s_num(8)), ("n", s_num(8)), ("k", s_num(8)))))
    zero = expr_const_int("U32", "0")
    pitch8 = expr_const_int("U32", "8")
    tile_env = build_kernel_envelope(
        prog_name="tile_gemm",
        stage_name="tile_gemm",
        domain="Cooperative",
        workgroup=(128, 1, 1),
        shared_arrays=[shared_arr("sa", ty_scalar("F32"), 64), shared_arr("sb", ty_scalar("F32"), 64), shared_arr("sh16", ty_scalar("F16"), 64)],
        params=[
            param_buf("bias", ty_scalar("F32"), "Read"),
            param_buf("bias_b", ty_scalar("F32"), "Read"),
            param_buf("res", ty_scalar("F32"), "ReadWrite"),
            param_buf("out_f32", ty_scalar("F32"), "Write"),
            param_buf("out_f16", ty_scalar("F16"), "Write"),
        ],
        body=[
            s_var("FragFill", s_obj(("frag", s_num(0)), ("spec", spec_f32), ("value", expr_const_f32_bits(0)))),
            s_var("FragFill", s_obj(("frag", s_num(1)), ("spec", spec_f32), ("value", expr_const_f32_bits(0)))),
            s_var("FragLoad", s_obj(("frag", s_num(2)), ("spec", spec_f32), ("from", place_shared("sa", zero)), ("pitch", pitch8), ("transpose", s_bool(False)))),
            s_var("FragLoad", s_obj(("frag", s_num(3)), ("spec", spec_f32), ("from", place_shared("sb", zero)), ("pitch", pitch8), ("transpose", s_bool(True)))),
            s_var("TileMma", s_obj(("a", s_num(2)), ("b", s_num(3)), ("acc", s_num(0)), ("spec", spec_f32))),
            s_var("TileMma", s_obj(("a", s_num(2)), ("b", s_num(3)), ("acc", s_num(1)), ("spec", spec_f32))),
            s_var("FragStore", s_obj(("frag", s_num(0)), ("to", place_buf("out_f32", zero)), ("pitch", pitch8), ("epilogue", "(null)"))),
            s_var("FragStore", s_obj(("frag", s_num(0)), ("to", place_buf("out_f32", zero)), ("pitch", pitch8), ("epilogue", s_var("BiasSilu", s_obj(("place", place_buf("bias", zero))))))),
            s_var("FragStore", s_obj(("frag", s_num(0)), ("to", place_buf("out_f32", zero)), ("pitch", pitch8), ("epilogue", s_var("ScaledResidual", s_obj(("residual", place_buf("res", zero)), ("scale", expr_const_f32_bits(4607182418800017408))))))),
            s_var("FragStore", s_obj(("frag", s_num(0)), ("to", place_buf("out_f32", zero)), ("pitch", pitch8), ("epilogue", s_var("PairedSwiGLU", s_obj(("gate", s_num(1)), ("bias_a", place_buf("bias", zero)), ("bias_b", place_buf("bias_b", zero))))))),
            s_var("FragFill", s_obj(("frag", s_num(4)), ("spec", spec_f16), ("value", expr_const_f32_bits(0)))),
            s_var("FragLoad", s_obj(("frag", s_num(5)), ("spec", spec_f16), ("from", place_shared("sh16", zero)), ("pitch", pitch8), ("transpose", s_bool(False)))),
            s_var("TileMma", s_obj(("a", s_num(5)), ("b", s_num(5)), ("acc", s_num(4)), ("spec", spec_f16))),
            s_var("FragStore", s_obj(("frag", s_num(4)), ("to", place_buf("out_f16", zero)), ("pitch", pitch8), ("epilogue", s_str("Silu")))),
            s_var(
                "If",
                s_obj(
                    ("cond", s_var("Compare", s_arr(s_str("Eq"), s_var("ThreadId", s_str("X")), zero))),
                    ("then_block", s_arr(s_var("FragFill", s_obj(("frag", s_num(6)), ("spec", spec_f32), ("value", expr_const_f32_bits(0)))))),
                    ("else_block", s_arr(s_var("FragFill", s_obj(("frag", s_num(6)), ("spec", spec_f32), ("value", expr_const_f32_bits(4607182418800017408)))))),
                ),
            ),
        ],
    )
    tile_msl = run_plugin("emit", stdin_bytes=make_batch_doc([tile_env])).stdout.decode("utf-8")
    tile_det_env = build_kernel_envelope(
        prog_name="tile_gemm_det",
        stage_name="tile_gemm_det",
        domain="Cooperative",
        workgroup=(128, 1, 1),
        determinism="Deterministic",
        shared_arrays=[shared_arr("sa", ty_scalar("F32"), 64), shared_arr("sb", ty_scalar("F32"), 64)],
        params=[param_buf("out_f32", ty_scalar("F32"), "Write")],
        body=[
            s_var("FragFill", s_obj(("frag", s_num(0)), ("spec", spec_f32), ("value", expr_const_f32_bits(0)))),
            s_var("FragStore", s_obj(("frag", s_num(0)), ("to", place_buf("out_f32", zero)), ("pitch", pitch8), ("epilogue", s_str("Silu")))),
        ],
    )
    tile_rel_env = build_kernel_envelope(
        prog_name="tile_gemm_rel",
        stage_name="tile_gemm_rel",
        domain="Cooperative",
        workgroup=(128, 1, 1),
        tier="Relaxed",
        shared_arrays=[shared_arr("sa", ty_scalar("F32"), 64), shared_arr("sb", ty_scalar("F32"), 64)],
        params=[param_buf("out_f32", ty_scalar("F32"), "Write")],
        body=[
            s_var("FragFill", s_obj(("frag", s_num(0)), ("spec", spec_f32), ("value", expr_const_f32_bits(0)))),
            s_var("FragStore", s_obj(("frag", s_num(0)), ("to", place_buf("out_f32", zero)), ("pitch", pitch8), ("epilogue", s_str("Silu")))),
        ],
    )
    tile_det_msl = run_plugin("emit", stdin_bytes=make_batch_doc([tile_det_env])).stdout.decode("utf-8")
    tile_rel_msl = run_plugin("emit", stdin_bytes=make_batch_doc([tile_rel_env])).stdout.decode("utf-8")
    generated_units.extend([("tile_gemm", tile_msl), ("tile_gemm_det", tile_det_msl), ("tile_gemm_rel", tile_rel_msl)])

    for snippet in (
        "simdgroup_float8x8 kir_frag0 = make_filled_simdgroup_matrix<float, 8>(",
        "simdgroup_half8x8 kir_frag5;",
        "simdgroup_load(kir_frag2, &sh_sa[0u], static_cast<ulong>(8u));",
        "simdgroup_load(kir_frag3, &sh_sb[0u], static_cast<ulong>(8u), ulong2(0, 0), true);",
        "simdgroup_multiply_accumulate(kir_frag0, kir_frag2, kir_frag3, kir_frag0);",
        "simdgroup_store(kir_frag0, &b_out_f32[static_cast<uint>(0u)], static_cast<ulong>(8u));",
        ".thread_elements()[",
        ", 0ul);",
        "precise::exp(",
        "simdgroup_half8x8 ",
        "half(kir_frag4.thread_elements()[",
    ):
        assert snippet in tile_msl, f"missing {snippet!r} in tile_gemm MSL:\n{tile_msl}"
    assert "kir_math_exp(" not in tile_msl, tile_msl
    assert "kir_math_exp(" in tile_det_msl, tile_det_msl
    assert "fast::exp(" in tile_rel_msl, tile_rel_msl
    assert "kir_ep_stage" not in tile_msl, tile_msl
    assert "kir_ep_gate" not in tile_msl, tile_msl
    assert "simdgroup_barrier(" not in tile_msl, tile_msl
    assert tile_msl.count("simdgroup_float8x8 kir_frag6 =") == 2, tile_msl

    # Metal 4 Matmul2d
    mm_stmt = s_var(
        "Matmul2d",
        s_obj(
            ("a", place_buf("a", zero)),
            ("b", place_buf("b", zero)),
            ("c", place_buf("c", zero)),
            ("m", expr_const_int("U32", "64")),
            ("n", expr_const_int("U32", "64")),
            ("k", expr_const_int("U32", "64")),
            ("tile_row", zero),
            ("tile_col", zero),
            ("tile_m", s_num(32)),
            ("tile_n", s_num(32)),
            ("simdgroups", s_num(4)),
            ("transpose_right", s_bool(True)),
            ("elem", s_str("F16")),
            ("acc", s_str("F32")),
            ("out_elem", s_str("F32")),
        ),
    )
    mm_env = build_kernel_envelope(
        prog_name="mm4",
        stage_name="mm4",
        target="metal4",
        domain="Cooperative",
        workgroup=(128, 1, 1),
        params=[
            param_buf("a", ty_scalar("F16"), "Read"),
            param_buf("b", ty_scalar("F16"), "Read"),
            param_buf("c", ty_scalar("F32"), "Write"),
        ],
        body=[mm_stmt],
    )
    mm_msl = run_plugin("emit", stdin_bytes=make_batch_doc([mm_env])).stdout.decode("utf-8")
    assert "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>" in mm_msl
    assert "using namespace mpp::tensor_ops;" in mm_msl
    assert "matmul2d_descriptor(32, 32, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply)" in mm_msl
    assert "execution_simdgroups<4>" in mm_msl
    assert "get_destination_cooperative_tensor<" in mm_msl
    assert "_acc.store(" in mm_msl

    # Matmul2d refused on Metal 3 target
    mm_bad = build_kernel_envelope(
        prog_name="mm3_bad",
        stage_name="mm3_bad",
        target="metal",
        domain="Cooperative",
        workgroup=(128, 1, 1),
        params=[
            param_buf("a", ty_scalar("F16"), "Read"),
            param_buf("b", ty_scalar("F16"), "Read"),
            param_buf("c", ty_scalar("F32"), "Write"),
        ],
        body=[mm_stmt],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([mm_bad]), expected=2).stderr)["issue"] == "metal_unsupported_matmul2d"


def verify_refusals_and_exit_codes(fixture_bytes: bytes, single_envelope: str):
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
        assert parse_refusal(r.stderr)["category"] == "usage"

    for bad_kir in (
        b'+++ toml\nlocale = "en"\n',
        fixture_bytes.replace(b'("schema" (number 1))', b'("schema" (number 2))'),
        b"+++ toml\n\n+++ sexp kir\n(kir (object\n",
    ):
        r = run_plugin("emit", stdin_bytes=bad_kir, expected=65)
        assert r.stdout == b""
        assert parse_refusal(r.stderr)["category"] == "kir"

    r_no_file = run_plugin("emit", "/nonexistent/faber-emit-metal-missing.kir", expected=66)
    assert r_no_file.stdout == b"" and parse_refusal(r_no_file.stderr)["category"] == "io"

    r_bad_out = run_plugin("emit", "-o", "/nonexistent/faber-emit-metal-dir/out.metal", stdin_bytes=fixture_bytes, expected=66)
    assert r_bad_out.stdout == b"" and parse_refusal(r_bad_out.stderr)["category"] == "io"

    mismatched_target = single_envelope.replace('("target" (string "metal"))', '("target" (string "nvptx-sm80"))')
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([mismatched_target]), expected=65).stderr)["category"] == "kir"

    cuda_env = mismatched_target.replace('\\"id\\":\\"metal\\"', '\\"id\\":\\"nvptx-sm80\\"').replace('\\"kind\\":\\"metal\\"', '\\"kind\\":\\"nvptx\\"')
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([cuda_env]), expected=2).stderr)["issue"] == "metal_unsupported_target"

    # Routine stage refusal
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
    work_start = single_envelope.index('("work" (object (') + len('("work" (object ')
    work_end = single_envelope.index('))))) ("target" (string "metal"))')
    routine_env = single_envelope[:work_start] + routine_work + single_envelope[work_end:]
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([routine_env]), expected=2).stderr)["issue"] == "metal_unsupported_routine"

    # F64 refusal
    f64_env = single_envelope.replace('("Scalar" (string "F32"))', '("Scalar" (string "F64"))')
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([f64_env]), expected=2).stderr)["issue"] == "metal_unsupported_f64"

    # Multi-dimensional Fault launch refusal
    multidim_fault = build_kernel_envelope(
        prog_name="bad_fault",
        stage_name="bad_fault",
        grid=(1, 2, 1),
        params=[param_buf("out", ty_scalar("F32"), "Write")],
        body=[s_var("Fault", s_obj(("code", s_num(1)), ("detail", "(null)")))],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([multidim_fault]), expected=2).stderr)["issue"] == "metal_fault_multidim_launch"

    # Float Wrapping policy refusal
    float_wrap = build_kernel_envelope(
        prog_name="bad_wrap",
        stage_name="bad_wrap",
        params=[param_buf("out", ty_scalar("F32"), "Write")],
        body=[stmt_store(place_buf("out", s_var("ThreadId", s_str("X"))), expr_const_f32_bits(0), policy=s_str("Wrapping"))],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([float_wrap]), expected=2).stderr)["issue"] == "metal_unsupported_float_wrapping"

    # Direct integer -> narrow float conversion refusal
    narrow_int_conv = build_kernel_envelope(
        prog_name="bad_narrow_int",
        stage_name="bad_narrow_int",
        params=[param_buf("out", ty_scalar("F16"), "Write")],
        body=[
            stmt_store(
                place_buf("out", s_var("ThreadId", s_str("X"))),
                s_var(
                    "Convert",
                    s_obj(
                        ("value", expr_const_int("I32", "7")),
                        ("to", s_str("F16")),
                        ("policy", s_str("Plain")),
                        ("rounding", s_str("NearestEven")),
                    ),
                ),
            )
        ],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([narrow_int_conv]), expected=2).stderr)["issue"] == "metal_unsupported_narrow_int_conv"

    # Plain Load/Store on packed buffer and PackedLoad on regular buffer refusals
    packed_plain_load = build_kernel_envelope(
        prog_name="bad_packed_load",
        stage_name="bad_packed_load",
        params=[param_packed_buf("w", 4, 32, "Read"), param_buf("out", ty_scalar("U8"), "Write")],
        body=[stmt_store(place_buf("out", s_var("ThreadId", s_str("X"))), expr_load(place_buf("w", s_var("ThreadId", s_str("X")))))],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([packed_plain_load]), expected=2).stderr)["issue"] == "metal_packed_plain_load"

    packed_plain_store = build_kernel_envelope(
        prog_name="bad_packed_store",
        stage_name="bad_packed_store",
        params=[param_packed_buf("w", 4, 32, "Write")],
        body=[stmt_store(place_buf("w", s_var("ThreadId", s_str("X"))), expr_const_int("U8", "0"))],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([packed_plain_store]), expected=2).stderr)["issue"] == "metal_packed_plain_store"

    non_packed_load = build_kernel_envelope(
        prog_name="bad_nonpacked_load",
        stage_name="bad_nonpacked_load",
        params=[param_buf("a", ty_scalar("U8"), "Read"), param_buf("out", ty_scalar("U32"), "Write")],
        body=[stmt_store(place_buf("out", s_var("ThreadId", s_str("X"))), expr_packed_load(place_buf("a", s_var("ThreadId", s_str("X")))))],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([non_packed_load]), expected=2).stderr)["issue"] == "metal_invalid_packed_load"

    # Unsupported fragment shape (non-8x8) and unsupported atomic scalar type (I8) fail closed
    bad_frag = build_kernel_envelope(
        prog_name="bad_frag",
        stage_name="bad_frag",
        domain="Cooperative",
        params=[param_buf("out", ty_scalar("F32"), "Write")],
        body=[
            s_var(
                "FragFill",
                s_obj(
                    ("frag", s_num(0)),
                    ("spec", s_obj(("elem", s_str("F32")), ("shape", s_obj(("m", s_num(16)), ("n", s_num(16)), ("k", s_num(16)))))),
                    ("value", expr_const_f32_bits(0)),
                ),
            )
        ],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([bad_frag]), expected=2).stderr)["issue"] == "metal_unsupported_frag_shape"

    bad_atomic = build_kernel_envelope(
        prog_name="bad_atomic",
        stage_name="bad_atomic",
        domain="Cooperative",
        params=[param_buf("out", ty_scalar("I8"), "ReadWrite")],
        body=[
            s_var(
                "Atomic",
                s_obj(
                    ("op", s_str("Add")),
                    ("scope", s_str("Device")),
                    ("order", s_str("Relaxed")),
                    ("target", place_buf("out", expr_const_int("U32", "0"))),
                    ("value", expr_const_int("I8", "1")),
                    ("expected", "(null)"),
                    ("result", "(null)"),
                ),
            )
        ],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([bad_atomic]), expected=2).stderr)["issue"] == "metal_unsupported_atomic_type"


def find_faber_bin() -> str | None:
    faber_bin = os.environ.get("FABER_BIN")
    if faber_bin:
        return faber_bin
    candidate = REPO_ROOT / "target" / "debug" / "faber-full"
    if candidate.is_file():
        return str(candidate)
    return shutil.which("faber")


def verify_edge_probe_and_corpus(generated_units: list[tuple[str, str]]):
    probe = json.loads(EDGE_PROBE.read_text(encoding="utf-8"))
    assert probe["tier"] == "preview"
    assert isinstance(probe["source"], str) and probe["source"].strip()
    assert isinstance(probe["contains"], str) and probe["contains"]

    faber_bin = find_faber_bin()
    if not faber_bin:
        print("NOTE: skipping live faber KIR lowering checks (no faber binary found)")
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
        assert probe["contains"] in emitted, f"edge-probe missing {probe['contains']!r}"
        generated_units.append(("edge_probe", emitted))

    for case in (
        "c2-device-scalar",
        "c4-kernel-throw",
        "c4-lane-inner-loop",
        "kir-lane-records",
        "c4-vector-expr",
        "c4-lane-extrema",
        "c4-scalar-extrema",
        "device-function-floor",
        "metal-lifted-select",
        "a1-matmul",
        "a1-matmul-return",
        "attention-cached",
        "c4-grid-reduce",
        "c4-grid-reduce-bool",
        "c4-grid-argmax-int",
        "c4-group-softmax",
        "c4-scan-device",
        "qkv-transpose-matmul",
        "whole-tensor-scalar-sqrt",
        "c4-ping-pong-halo",
        "a1-rungs",
        "c4-nested-reduce",
    ):
        src_path = REPO_ROOT / "corpus" / "device" / case / "src" / "main.fab"
        if not src_path.is_file():
            continue
        kir = subprocess.run(
            [faber_bin, "emit", "--target", "kir", "--kir-target", "metal", str(src_path)],
            capture_output=True,
            timeout=30,
        )
        assert kir.returncode == 0, f"{case}: {kir.stderr.decode(errors='replace')}"
        mod = json.loads(run_plugin("emit", "--json", "--module", stdin_bytes=kir.stdout).stdout)
        assert mod["entries"] and "kernel void " in mod["msl"]
        assert "§" not in mod["msl"]
        generated_units.append((case, mod["msl"]))

    for dcase in (
        "arithmetic-computes-wide-and-stores-rounded",
        "comparisons-scale-decimal-literals",
        "floor-to-i32-boundaries",
        "grid-max-picks-the-greatest-mantissa",
        "grid-sum-is-exact-and-cancels",
        "integer-to-d64-scales-into-the-store",
        "intermediate-times-a-stored-value-keeps-every-digit",
        "sqrt-rounds-and-faults-negative",
        "store-rounds-half-even-to-the-cell-scale",
        "three-term-sum-keeps-the-carrier-exact",
        "to-integer-rounds-and-recovers",
        "to-integer-rounds-by-mode-without-an-intermediate",
        "wide-intermediates-compare-negate-and-convert",
    ):
        src_path = REPO_ROOT / "corpus" / "behavior" / "kernel-d64-metal" / dcase / "main.fab"
        if not src_path.is_file():
            continue
        kir = subprocess.run(
            [faber_bin, "emit", "--target", "kir", "--kir-target", "metal", str(src_path)],
            capture_output=True,
            timeout=30,
        )
        assert kir.returncode == 0, f"{dcase}: {kir.stderr.decode(errors='replace')}"
        mod = json.loads(run_plugin("emit", "--json", "--module", stdin_bytes=kir.stdout).stdout)
        assert mod["entries"] and "kernel void " in mod["msl"]
        if not dcase.startswith("grid-"):
            assert "KIR_HELPER_DECIMAL128_CORE" in mod["msl"], dcase
        assert "§" not in mod["msl"]
        generated_units.append((f"d64_{dcase}", mod["msl"]))


def maybe_compile_msl_units(units: list[tuple[str, str]]):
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
        for name, msl in units:
            src = Path(tmp) / f"{name}.metal"
            air = Path(tmp) / f"{name}.air"
            src.write_text(msl, encoding="utf-8")
            res = subprocess.run(
                ["xcrun", "-sdk", "macosx", "metal", "-c", str(src), "-o", str(air)],
                capture_output=True,
                timeout=30,
            )
            assert res.returncode == 0, f"{name}.metal failed xcrun metal:\n{res.stderr.decode(errors='replace')}\n{msl}"
        print(f"PASS xcrun -sdk macosx metal -c ({len(units)} generated .metal units)")


def verify_all_corpus_device(generated_units: list[tuple[str, str]]):
    faber_bin = find_faber_bin()
    assert faber_bin, "--all-corpus requires FABER_BIN or faber on PATH"
    corpus_root = REPO_ROOT / "corpus" / "device"
    passed = 0
    for case_dir in sorted(corpus_root.iterdir()):
        src_path = case_dir / "src" / "main.fab"
        if not src_path.is_file():
            continue
        kir = subprocess.run(
            [faber_bin, "emit", "--target", "kir", "--kir-target", "metal", str(src_path)],
            capture_output=True,
            timeout=60,
        )
        if kir.returncode != 0 or b"(kir" not in kir.stdout:
            continue
        res = subprocess.run(
            [str(PLUGIN), "emit", "--json", "--module"],
            input=kir.stdout,
            capture_output=True,
            timeout=120,
        )
        assert res.returncode == 0, f"{case_dir.name}: {res.stderr.decode(errors='replace')}"
        mod = json.loads(res.stdout)
        assert mod["entries"] and "kernel void " in mod["msl"], case_dir.name
        assert "§" not in mod["msl"], case_dir.name
        generated_units.append((f"all_{case_dir.name}", mod["msl"]))
        passed += 1
    assert passed > 0, "no Metal-eligible corpus/device cases found"
    print(f"PASS --all-corpus ({passed} Metal-eligible corpus/device programs emitted cleanly)")


def verify_live_metal_gpu():
    if sys.platform != "darwin":
        print("NOTE: skipping --metal live GPU tests (non-macOS)")
        return
    faber_bin = find_faber_bin()
    assert faber_bin, "--metal requires FABER_BIN or faber on PATH"
    plugin_resolved = PLUGIN.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        emit_dir = Path(tmp) / ".faber" / "emitters"
        emit_dir.mkdir(parents=True)
        os.symlink(plugin_resolved, emit_dir / "faber-emit-metal")
        env = os.environ.copy()
        env["HOME"] = tmp
        env["PATH"] = f"{plugin_resolved.parent}:{env.get('PATH', '')}"

        # Live GPU device corpus checks (Lane, math, cooperative reductions, scan, softmax, records, matmul)
        gpu_device_cases = [
            ("c2-device-scalar", []),
            ("a1-matmul", []),
            ("c4-grid-reduce", ["4", "64"]),
            ("c4-grid-reduce-bool", ["4", "64"]),
            ("c4-group-softmax", ["4", "64"]),
            ("c4-scan-device", []),
            ("whole-tensor-scalar-sqrt", []),
            ("c4-lane-extrema", []),
            ("c4-ping-pong-halo", []),
            ("kir-lane-records", []),
        ]
        for name, extra_args in gpu_device_cases:
            src_path = REPO_ROOT / "corpus" / "device" / name / "src" / "main.fab"
            if not src_path.is_file():
                continue
            cmd = [faber_bin, "run", "--device", "metal", str(src_path)]
            if extra_args:
                cmd.extend(["--", *extra_args])
            res = subprocess.run(cmd, env=env, capture_output=True, timeout=60)
            assert res.returncode == 0, (
                f"--metal dev/{name} failed (rc={res.returncode}):\n"
                f"stdout={res.stdout.decode(errors='replace')}\n"
                f"stderr={res.stderr.decode(errors='replace')}"
            )

        # Live GPU d64 decimal suite (all 13 cases including grid reductions & negative-sqrt fault)
        d64_root = REPO_ROOT / "corpus" / "behavior" / "kernel-d64-metal"
        d64_count = 0
        if d64_root.is_dir():
            for case_dir in sorted(d64_root.iterdir()):
                src_path = case_dir / "main.fab"
                if not src_path.is_file():
                    continue
                res = subprocess.run(
                    [faber_bin, "run", "--device", "metal", str(src_path)],
                    env=env,
                    capture_output=True,
                    timeout=60,
                )
                if case_dir.name == "sqrt-rounds-and-faults-negative":
                    assert res.returncode != 0 and "E_DEVICE_KERNEL_FAULT" in res.stderr.decode(errors="replace"), (
                        f"expected E_DEVICE_KERNEL_FAULT for {case_dir.name}: rc={res.returncode}\n"
                        f"stderr={res.stderr.decode(errors='replace')}"
                    )
                    assert "1.41421356" in res.stdout.decode(errors="replace")
                else:
                    assert res.returncode == 0, (
                        f"--metal d64/{case_dir.name} failed (rc={res.returncode}):\n"
                        f"stderr={res.stderr.decode(errors='replace')}"
                    )
                d64_count += 1
        print(f"PASS --metal live GPU execution ({len(gpu_device_cases)} device + {d64_count} d64 cases)")


def verify_fastpaths(generated_units: list[tuple[str, str]]):
    tid = s_var("ThreadId", s_str("X"))
    v0 = expr_var(0)
    v1 = expr_var(1)
    v2 = expr_var(2)
    fzero = expr_const_f32_bits(0)

    def sel(c, t, e):
        return s_var("Select", s_obj(("cond", c), ("then", t), ("otherwise", e)))

    def cmp(op, l, r):
        return s_var("Compare", s_arr(s_str(op), l, r))

    # PointwiseExtremum (both fmax and fmin with NaN guards)
    zeros_max = s_var("Arith", s_arr(s_str("Add"), v0, v1))
    tie_max = sel(cmp("Eq", v0, fzero), zeros_max, v0)
    ord_max = sel(cmp("Gt", v1, v0), v1, sel(cmp("Gt", v0, v1), v0, tie_max))
    nan_max = sel(cmp("Ne", v0, v0), v0, sel(cmp("Ne", v1, v1), v1, ord_max))

    neg_a = s_var("Unary", s_arr(s_str("Neg"), v0))
    neg_b = s_var("Unary", s_arr(s_str("Neg"), v1))
    zeros_min = s_var("Unary", s_arr(s_str("Neg"), s_var("Arith", s_arr(s_str("Add"), neg_a, neg_b))))
    tie_min = sel(cmp("Eq", v0, fzero), zeros_min, v0)
    ord_min = sel(cmp("Lt", v1, v0), v1, sel(cmp("Lt", v0, v1), v0, tie_min))

    def make_ext_env(name: str, tier: str, det: str) -> str:
        return build_kernel_envelope(
            prog_name=name,
            stage_name=name,
            tier=tier,
            determinism=det,
            params=[
                param_buf("a", ty_scalar("F32"), "Read"),
                param_buf("b", ty_scalar("F32"), "Read"),
                param_buf("iv", ty_scalar("I32"), "Read"),
                param_buf("out", ty_scalar("F32"), "Write"),
                param_buf("out_i", ty_scalar("I32"), "Write"),
            ],
            body=[
                stmt_let(0, expr_load(place_buf("a", tid))),
                stmt_let(1, expr_load(place_buf("b", tid))),
                stmt_let(2, expr_load(place_buf("iv", tid))),
                stmt_let(3, expr_math("PointwiseExtremum", nan_max)),
                stmt_let(4, expr_math("PointwiseExtremum", ord_min)),
                stmt_let(5, s_var("Arith", s_arr(s_str("Div"), expr_var(3), expr_var(4)))),
                stmt_let(6, expr_math("Abs", v2)),
                stmt_let(
                    7,
                    s_var(
                        "Convert",
                        s_obj(
                            ("value", expr_var(5)),
                            ("to", s_str("I32")),
                            ("policy", s_str("Saturating")),
                            ("rounding", s_str("NearestEven")),
                        ),
                    ),
                ),
                stmt_store(place_buf("out", tid), expr_var(5)),
                stmt_store(place_buf("out_i", tid), s_var("Arith", s_arr(s_str("Add"), expr_var(6), expr_var(7)))),
            ],
        )

    msl_unsafe = run_plugin("emit", stdin_bytes=make_batch_doc([make_ext_env("ext_unsafe", "Unsafe", "Bounded")])).stdout.decode("utf-8")
    msl_det = run_plugin("emit", stdin_bytes=make_batch_doc([make_ext_env("ext_det", "Unsafe", "Deterministic")])).stdout.decode("utf-8")
    generated_units.extend([("ext_unsafe", msl_unsafe), ("ext_det", msl_det)])

    assert "fmax(v0, v1)" in msl_unsafe, msl_unsafe
    assert "fmin(v0, v1)" in msl_unsafe, msl_unsafe
    assert "fast::divide(v3, v4)" in msl_unsafe, msl_unsafe
    assert "abs(v2)" in msl_unsafe, msl_unsafe
    assert "KIR_HELPER_SAT_F2I32" in msl_unsafe, msl_unsafe
    assert "kir_sat_f2i32(v5)" in msl_unsafe, msl_unsafe

    assert "fmax(" not in msl_det, msl_det
    assert "fmin(" not in msl_det, msl_det
    assert "fast::divide(" not in msl_det, msl_det
    assert "(v3 / v4)" in msl_det, msl_det
    assert "abs(v2)" in msl_det, msl_det

    # Sin/Cos division fusion + adjacent Sin/Cos pair fusion
    def make_sc_env(name: str, tier: str, det: str) -> str:
        return build_kernel_envelope(
            prog_name=name,
            stage_name=name,
            tier=tier,
            determinism=det,
            params=[
                param_buf("x", ty_scalar("F32"), "Read"),
                param_buf("out", ty_scalar("F32"), "Write"),
            ],
            body=[
                stmt_let(0, expr_load(place_buf("x", tid))),
                stmt_let(1, expr_math("Sin", v0)),
                stmt_let(2, expr_math("Cos", v0)),
                stmt_let(3, s_var("Arith", s_arr(s_str("Div"), expr_math("Sin", v0), expr_math("Cos", v0)))),
                stmt_store(
                    place_buf("out", tid),
                    s_var("Arith", s_arr(s_str("Add"), s_var("Arith", s_arr(s_str("Add"), v1, v2)), expr_var(3))),
                ),
            ],
        )

    sc_def = run_plugin("emit", stdin_bytes=make_batch_doc([make_sc_env("sc_def", "Default", "Bounded")])).stdout.decode("utf-8")
    sc_det = run_plugin("emit", stdin_bytes=make_batch_doc([make_sc_env("sc_det", "Default", "Deterministic")])).stdout.decode("utf-8")
    sc_rel = run_plugin("emit", stdin_bytes=make_batch_doc([make_sc_env("sc_rel", "Relaxed", "Bounded")])).stdout.decode("utf-8")
    generated_units.extend([("sc_def", sc_def), ("sc_det", sc_det), ("sc_rel", sc_rel)])

    assert "const float2 kir_sc_v1 = kir_math_sincos_precise(v0);" in sc_def, sc_def
    assert "kir_math_sincos_div(v0)" in sc_def, sc_def
    assert "const float2 kir_sc_v1 = kir_math_sincos(v0);" in sc_det, sc_det
    assert "kir_math_sincos_div(v0)" in sc_det, sc_det
    assert "kir_math_sincos_div(" not in sc_rel, sc_rel
    assert "kir_sc_v1" not in sc_rel, sc_rel

    # Leading pure stop-gate hoisting before mutable private arrays + constant half LUT + SplitLanes fault window
    priv_mut = s_obj(("name", s_str("acc")), ("elem", ty_scalar("F32")), ("len", s_var("Literal", s_num(8))), ("max_len", "(null)"), ("init", "(null)"))
    priv_f16 = s_obj(
        ("name", s_str("halves")),
        ("elem", ty_scalar("F16")),
        ("len", s_var("Literal", s_num(2))),
        ("max_len", "(null)"),
        ("init", s_arr(s_var("Float", s_obj(("ty", s_str("F32")), ("value", s_num(0)))), s_var("Float", s_obj(("ty", s_str("F32")), ("value", s_num(4607182418800017408)))))),
    )
    split_span = s_var(
        "SplitLanes",
        s_obj(
            ("range", s_str("win")),
            ("lanes", s_var("Literal", s_num(64))),
            ("owned", s_arr()),
            ("reads", s_arr()),
        ),
    )
    sg_env = build_kernel_envelope(
        prog_name="stop_gate",
        stage_name="stop_gate",
        span=split_span,
        params=[
            s_var("Range", s_obj(("name", s_str("win")))),
            param_buf("out", ty_scalar("F32"), "Write"),
        ],
        private_arrays=[priv_mut, priv_f16],
        body=[
            s_var(
                "If",
                s_obj(
                    ("cond", cmp("Ge", tid, expr_const_int("U32", "4"))),
                    ("then_block", s_arr(s_str("Return"))),
                    ("else_block", s_arr()),
                ),
            ),
            s_var(
                "If",
                s_obj(
                    ("cond", cmp("Eq", tid, expr_const_int("U32", "3"))),
                    ("then_block", s_arr(s_var("Fault", s_obj(("code", s_num(7)), ("detail", "(null)"))))),
                    ("else_block", s_arr()),
                ),
            ),
            stmt_let(0, expr_load(place_priv("halves", s_var("Arith", s_arr(s_str("BitAnd"), tid, expr_const_int("U32", "1")))))),
            stmt_store(place_priv("acc", tid), v0),
            stmt_store(place_buf("out", tid), expr_load(place_priv("acc", tid))),
        ],
    )
    sg_msl = run_plugin("emit", stdin_bytes=make_batch_doc([sg_env])).stdout.decode("utf-8")
    generated_units.append(("stop_gate", sg_msl))

    assert "constant half kir_stop_gate_c_halves[2] = { half(as_type<float>(0x00000000u)), half(as_type<float>(0x3f800000u)) };" in sg_msl, sg_msl
    assert sg_msl.index("constant half kir_stop_gate_c_halves[2]") < sg_msl.index("kernel void kir_stop_gate(")
    sg_body = sg_msl[sg_msl.index("kernel void kir_stop_gate("):]
    assert "if (kir_tid.x >= 4u) {" in sg_body, sg_body
    assert "if (kir_tid.x == 3u) {" in sg_body, sg_body
    assert "if ((" not in sg_body, f"redundant outer parens in if: {sg_body}"
    assert "float pr_acc[8] = {};" in sg_body, sg_body
    assert sg_body.index("if (kir_tid.x >= 4u) {") < sg_body.index("float pr_acc[8] = {};"), sg_body
    assert "(k_stage[0].x + (kir_gid.x * kir_gsz.x + kir_tid.x)) + 1u" in sg_body, sg_body


def verify_facts_and_d64_opts(generated_units: list[tuple[str, str]]):
    tid = s_var("ThreadId", s_str("X"))
    gid = s_var("GroupId", s_str("X"))
    gsz = s_var("GroupSize", s_str("X"))

    def cvt(val, to_ty, pol="Plain", rnd="NearestEven"):
        return s_var("Convert", s_obj(("value", val), ("to", s_str(to_ty)), ("policy", s_str(pol)), ("rounding", s_str(rnd))))

    def arith(op, a, b):
        return s_var("Arith", s_arr(s_str(op), a, b))

    gl = arith("Add", arith("Mul", cvt(gid, "U64"), cvt(gsz, "U64")), cvt(tid, "U64"))
    env = build_kernel_envelope(
        prog_name="facts_opt",
        stage_name="facts_opt",
        workgroup=(64, 1, 1),
        grid=(16, 1, 1),
        params=[
            param_buf("in_i32", ty_scalar("I32"), "Read"),
            param_buf("in_u32", ty_scalar("U32"), "Read"),
            param_buf("out_f32", ty_scalar("F32"), "Write"),
            param_buf("out_u32", ty_scalar("U32"), "Write"),
            param_buf("out_i32", ty_scalar("I32"), "Write"),
            param_scalar("alpha", ty_scalar("F32")),
            param_extent("in_i32", 0),
        ],
        body=[
            # Global lane CSE hoisting (used twice) + bounded 64->32 Add + I64->F32 narrowing
            stmt_let(0, gl),
            stmt_let(1, arith("Add", gl, expr_const_int("U64", "1"))),
            stmt_let(2, cvt(expr_var(0), "I64")),
            stmt_let(3, cvt(expr_var(2), "F32")),
            # ScalarOf CSE hoisting (used twice)
            stmt_let(4, arith("Add", s_var("ScalarOf", s_str("alpha")), s_var("ScalarOf", s_str("alpha")))),
            # Signed I32 floor_div32 vs proven non-neg pow2 shift/mask
            stmt_let(5, arith("Div", expr_load(place_buf("in_i32", tid)), expr_const_int("I32", "-3"))),
            stmt_let(6, arith("Div", expr_var(2), expr_const_int("I64", "8"))),
            stmt_let(7, arith("Rem", expr_var(2), expr_const_int("I64", "8"))),
            # Unsigned proven non-zero non-pow2 vs unproven kir_udiv32
            stmt_let(8, arith("Div", tid, expr_const_int("U32", "3"))),
            stmt_let(9, arith("Div", tid, expr_load(place_buf("in_u32", tid)))),
            # Reduced 32-bit ring word conversion + immediate 64->32 Shr narrowing
            stmt_let(10, cvt(arith("WrapAdd", arith("WrapMul", expr_var(2), expr_const_int("I64", "4")), expr_const_int("I64", "1")), "U32")),
            stmt_let(11, arith("Shr", expr_var(0), expr_const_int("U64", "2"))),
            # Non-pow2 DivCeil still emits kir_div_ceil
            s_var(
                "For",
                s_obj(
                    ("var", s_num(12)),
                    ("from", expr_const_int("U32", "0")),
                    ("to", expr_const_int("U32", "9")),
                    ("step", s_var("DivCeil", s_arr(s_var("Extent", s_obj(("buffer", s_str("in_i32")), ("axis", s_num(0)))), s_var("Literal", s_num(3))))),
                    ("law", "(null)"),
                    ("body", s_arr()),
                ),
            ),
            stmt_store(place_buf("out_f32", tid), arith("Add", expr_var(3), expr_var(4))),
            stmt_store(place_buf("out_u32", tid), arith("Add", arith("Add", expr_var(8), expr_var(9)), arith("Add", expr_var(10), cvt(expr_var(11), "U32")))),
            stmt_store(place_buf("out_i32", tid), arith("Add", expr_var(5), cvt(arith("Add", expr_var(6), expr_var(7)), "I32"))),
        ],
    )
    msl = run_plugin("emit", stdin_bytes=make_batch_doc([env])).stdout.decode("utf-8")
    generated_units.append(("facts_opt", msl))
    for snippet in (
        "const ulong kir_global_lane_x = static_cast<ulong>(kir_gid.x) * static_cast<ulong>(kir_gsz.x) + static_cast<ulong>(kir_tid.x);",
        "const float kir_stage_scalar_0 = ((constant float*)k_stage)[0];",
        "static_cast<ulong>(static_cast<uint>(kir_global_lane_x) + static_cast<uint>(1ul))",
        "static_cast<float>(static_cast<int>(v2))",
        "(kir_stage_scalar_0 + kir_stage_scalar_0)",
        "KIR_HELPER_FLOOR_DIV32",
        "kir_floor_div32(",
        "static_cast<long>(static_cast<ulong>(v2) >> 3u)",
        "static_cast<long>(static_cast<ulong>(v2) & static_cast<ulong>(7))",
        "(kir_tid.x / 3u)",
        "KIR_HELPER_UDIV",
        "kir_udiv32(",
        "((static_cast<uint>(v2) * 4u) + 1u)",
        "static_cast<ulong>(static_cast<uint>(v0) >> 2u)",
        "KIR_HELPER_DIV_CEIL",
        "kir_div_ceil(",
    ):
        assert snippet in msl, f"missing {snippet!r} in facts_opt MSL:\n{msl}"
    assert msl.count("const ulong kir_global_lane_x =") == 1, msl
    assert msl.count("const float kir_stage_scalar_0 =") == 1, msl

    # Verify upgraded d64 library markers in already-emitted dec_full unit
    dec_units = [m for (name, m) in generated_units if name == "dec_full"]
    assert dec_units, "missing dec_full unit"
    dec_msl = dec_units[0]
    for snippet in (
        "kir_u128_pow10_u64(",
        "kir_u128_udiv_small(",
        "kir_u128_udiv_pow10(",
        "kir_u128_mod10(",
        "kir_d64_unscale_if_exact(",
        "0xC767074B22E90E21ul",
    ):
        assert snippet in dec_msl, f"missing {snippet!r} in dec_full MSL"


def main():
    parser = argparse.ArgumentParser(description="Verify faber-emit-metal protocol v1 and MSL codegen.")
    parser.add_argument("--metal", action="store_true", help="Run live --device metal GPU execution checks on macOS")
    parser.add_argument("--all-corpus", action="store_true", help="Sweep all Metal-eligible corpus/device programs")
    args = parser.parse_args()

    assert PLUGIN.is_file(), f"missing plugin binary: {PLUGIN}"
    assert FIXTURE.is_file(), f"missing fixture: {FIXTURE}"
    fixture_bytes = FIXTURE.read_bytes()
    single_envelope = extract_single_kir_envelope(fixture_bytes.decode("utf-8"))
    generated_units: list[tuple[str, str]] = []

    verify_capabilities(single_envelope)
    plain_msl = verify_plain_and_flags(fixture_bytes, single_envelope, generated_units)
    verify_json_and_module(single_envelope, plain_msl)
    verify_bindings_records_scratch_private(generated_units)
    verify_arith_control_flow_and_policies(generated_units)
    verify_math_tiers_and_determinism(generated_units)
    verify_f16_bf16_and_narrowing(generated_units)
    verify_bf16_subnormal_safety(generated_units)
    verify_packed_buffers_and_int_dot(generated_units)
    verify_decimal_d64_and_sqrt(single_envelope, generated_units)
    verify_cooperative_folds_scans_atomics(generated_units)
    verify_tiles_epilogues_and_matmul2d(generated_units)
    verify_fastpaths(generated_units)
    verify_facts_and_d64_opts(generated_units)
    verify_refusals_and_exit_codes(fixture_bytes, single_envelope)
    verify_edge_probe_and_corpus(generated_units)
    if args.all_corpus:
        verify_all_corpus_device(generated_units)
    maybe_compile_msl_units(generated_units)
    if args.metal:
        verify_live_metal_gpu()
    print(f"PASS faber-emit-metal full Lane + Cooperative + Tiles + d64 & protocol v1 ({len(generated_units)} MSL units verified)")


if __name__ == "__main__":
    main()
