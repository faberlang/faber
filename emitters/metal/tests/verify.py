#!/usr/bin/env python3
"""Verify protocol v1 CLI, capabilities, --module assembly, and core Lane MSL codegen for faber-emit-metal."""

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
    determinism: str = "Bounded",
    tier: str = "Default",
    private_arrays: list[str] | None = None,
    scratch: list[str] | None = None,
    wide_buffers: list[str] | None = None,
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
            ("domain", s_str("Lane")),
            ("params", s_arr(*params)),
            ("signature", s_arr(*params)),
            ("assumptions", s_arr()),
            ("private", s_arr(*(private_arrays or []))),
            ("shared", s_arr()),
            ("body", s_arr(*body)),
        ),
    )
    stage_pairs = [
        ("launch", launch),
        ("span", s_str("Replicate")),
        ("work", kernel),
    ]
    if wide_buffers is not None:
        stage_pairs.append(("wide_buffers", s_arr(*(s_str(b) for b in wide_buffers))))
    prog = s_obj(
        ("name", s_str(prog_name)),
        ("target", s_str("metal")),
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
            ("target", s_str(METAL_TARGET_JSON)),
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
    assert "float pr_tmp[4];" in msl
    assert "const float pr_lut[2] = { as_type<float>(0x3f800000u), as_type<float>(0x40000000u) };" in msl
    assert "b_wide_in[static_cast<ulong>(v1)]" in msl
    assert "b_narrow_out[static_cast<uint>(kir_tid.x)]" in msl
    assert "x_work[kir_tid.x]" in msl
    assert "(*(constant float*)(r_cfg + 0))" in msl
    assert "((*(constant uchar*)(r_cfg + 4)) != 0u)" in msl
    assert "(*(constant long*)(r_cfg + 8))" in msl
    assert "fma(v9, v6, v3)" in msl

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
        "KIR_HELPER_DIV_CEIL",
        "kir_floor_div(",
        "kir_floor_rem(",
        "kir_add_overflows(",
        "mulhi(",
        "as_type<uint>(",
        "kir_i64_to_f32_rtz(",
        "kir_f32_to_i64_sat(",
        "kir_wrap_range_i64(",
        "kir_div_ceil(",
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

    # Unimplemented #87/#84/#85 nodes fail closed with metal_not_yet
    math_env = build_kernel_envelope(
        prog_name="math_stub",
        stage_name="math_stub",
        params=[param_buf("out", ty_scalar("F32"), "Write")],
        body=[stmt_store(place_buf("out", s_var("ThreadId", s_str("X"))), s_var("Math", s_obj(("func", s_str("Exp")), ("args", s_arr(expr_const_f32_bits(0))))))],
    )
    assert parse_refusal(run_plugin("emit", stdin_bytes=make_batch_doc([math_env]), expected=2).stderr)["issue"] == "metal_not_yet"


def find_faber_bin() -> str | None:
    faber_bin = os.environ.get("FABER_BIN")
    if faber_bin:
        return faber_bin
    candidate = REPO_ROOT / "target" / "debug" / "faber"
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

    for case in ("c2-device-scalar", "c4-kernel-throw", "c4-lane-inner-loop", "kir-lane-records", "c4-vector-expr"):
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


def main():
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
    verify_refusals_and_exit_codes(fixture_bytes, single_envelope)
    verify_edge_probe_and_corpus(generated_units)
    maybe_compile_msl_units(generated_units)
    print(f"PASS faber-emit-metal core Lane codegen & protocol v1 ({len(generated_units)} MSL units verified)")


if __name__ == "__main__":
    main()
