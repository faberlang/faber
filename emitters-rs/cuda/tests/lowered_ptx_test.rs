//! PTX codegen assertions migrated from `radix-kir-lower` tests.
//!
//! Each test builds KIR directly (via `radix_kir::build` or `radix_kir_lower`
//! recipes), prints it with `PtxPrinter::nvptx()`, lints the PTX, and checks
//! the exact PTX instruction / ABI shape that used to be asserted inside
//! `crates/radix-kir-lower`.

use std::collections::BTreeMap;

use crate::common::{lint::lint, recipes::nvptx};
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{ArithOp, CompareOp, Constant, Expr, MathFn, Stmt, StorePolicy};
use radix_kir::printer::{BindingSource, Printer};
use radix_kir::types::AccessWidth;
use radix_kir::{
    Access, AlignFact, Determinism, FAULT_FATAL_GATHER_BOUNDS, FAULT_FATAL_GATHER_SIGNED_BOUNDS,
    KernelDomain, KernelTier, Launch, Program, ScalarType, Size, validate,
};

fn print_and_lint(program: &Program) -> String {
    let target = nvptx();
    validate(program, &target).expect("KIR validates for NVPTX");
    let printed = PtxPrinter::nvptx()
        .print(program, &target)
        .expect("PTX prints");
    let text = printed.artifact.text().expect("PTX text").to_owned();
    lint(&text).unwrap_or_else(|e| panic!("PTX lint failed: {e}\n{text}"));
    text
}

/// Migrated from `radix-kir-lower/src/device_program/constructor_i16_test.rs`.
#[test]
fn i16_and_u16_lane_copy_emit_s16_and_u16() {
    let target = nvptx();
    for (scalar, suffix) in [(ScalarType::I16, ".s16"), (ScalarType::U16, ".u16")] {
        let mut k = KernelBuilder::new("copy16");
        let src = k.buffer("src", scalar, Access::Read);
        let dst = k.buffer("dst", scalar, Access::Write);
        let i = expr::thread_x();
        k.store(dst.at(i.clone()), src.load(i));
        let mut p = ProgramBuilder::new("copy16", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
        let text = print_and_lint(&p.build());
        assert!(text.contains(suffix), "{scalar:?}: {text}");
    }
}

/// Migrated from `radix-kir-lower/tests/narrow_product.rs` and
/// `src/device_program/widened_product_test.rs`.
#[test]
fn narrow_product_f16_and_bf16_emit_mma_and_deterministic_fallback() {
    use radix_kir_lower::product::{ProductSpec, RightLayout, build_mixed_classes};

    let target = nvptx();
    let make_spec = |elem: ScalarType, determinism: Determinism, k_dim: u64| ProductSpec {
        name: "mixed".to_owned(),
        left: ("a".into(), elem),
        right: ("b".into(), elem),
        output: ("c".into(), ScalarType::F32),
        m: Size::lit(32),
        k: Size::lit(k_dim),
        n: Size::lit(16),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout: RightLayout::RowMajor,
        determinism,
        gemm_extents: None,
        scaled: None,
        bias: None,
    };

    for (elem, instruction) in [
        (
            ScalarType::F16,
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
        ),
        (
            ScalarType::Bf16,
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        ),
    ] {
        for layout in [RightLayout::RowMajor, RightLayout::OutIn] {
            let mut s = make_spec(elem, Determinism::Bounded, 32);
            s.layout = layout;
            let classes = build_mixed_classes(&s, &target, KernelTier::Default)
                .expect("narrow product builds");
            for program in &classes {
                validate(program, &target).expect("KIR validates");
                let printed = PtxPrinter::nvptx()
                    .print(program, &target)
                    .expect("narrow MMA prints");
                let text = printed.artifact.text().expect("PTX text");
                assert!(text.contains(instruction), "{elem:?} {layout:?}: {text}");
                assert!(!text.contains("tf32"), "{elem:?} {layout:?}: {text}");
            }
        }

        // Deterministic or odd edge shapes fall back from tensor-core MMA.
        for (det, k_dim) in [(Determinism::Deterministic, 32), (Determinism::Bounded, 3)] {
            let classes =
                build_mixed_classes(&make_spec(elem, det, k_dim), &target, KernelTier::Default)
                    .expect("fallback product builds");
            for program in &classes {
                let text = print_and_lint(program);
                assert!(
                    !text.contains(".bf16.bf16.") && !text.contains(".f16.f16."),
                    "{elem:?} {det:?} k={k_dim}: {text}"
                );
                assert!(!text.contains("tf32"), "{elem:?} {det:?}: {text}");
            }
        }
    }
}

/// Migrated from `radix-kir-lower/src/lane/nested_test.rs`:
/// cooperative outer fold emits warp shuffles + barriers, and cooperative outer
/// faults widen `%ctaid.x` to 64-bit before offsetting by 1.
#[test]
fn cooperative_outer_fold_and_fault_emit_shuffle_barriers_and_group_lane() {
    let target = nvptx();

    // 1. Cooperative outer workgroup fold
    let mut k = KernelBuilder::new("coop_fold");
    let src = k.buffer("src", ScalarType::F32, Access::Read);
    let dst = k.buffer("dst", ScalarType::F32, Access::Write);
    let folded = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Workgroup,
        FoldOrder::defined(64),
        Size::lit(128),
        |i| src.load(i),
    );
    k.if_then(expr::eq(expr::thread_x(), expr::lit_u32(0)), |k| {
        k.store(dst.at(expr::group_x()), folded);
    });
    let mut kernel = k.finish();
    kernel.domain = KernelDomain::CooperativeOuter;
    let mut p = ProgramBuilder::new("coop_fold", &target, KernelTier::Default);
    p.stage(kernel, Launch::linear(Size::lit(64), Size::lit(4)));
    let text = print_and_lint(&p.build());
    assert!(text.contains("shfl.sync.down.b32"), "{text}");
    assert!(text.contains("bar.sync"), "{text}");

    // 2. Cooperative outer fault widens `%ctaid.x` via `cvt.u64.u32`
    let mut kf = KernelBuilder::new("coop_fault");
    let input = kf.buffer("input", ScalarType::I32, Access::Read);
    let out = kf.buffer("out", ScalarType::I32, Access::Write);
    let x = kf.bind(input.load(expr::group_x()));
    kf.if_then(expr::eq(x.clone(), expr::lit_i32(0)), |k| {
        k.fault(1, Some(expr::lit_u64(0)));
    });
    kf.store(out.at(expr::group_x()), x);
    let mut kernel_f = kf.finish();
    kernel_f.domain = KernelDomain::CooperativeOuter;
    let mut pf = ProgramBuilder::new("coop_fault", &target, KernelTier::Default);
    pf.stage(kernel_f, Launch::linear(Size::lit(64), Size::lit(4)));
    let ptx = print_and_lint(&pf.build());
    let group = ptx
        .lines()
        .find(|line| line.contains(", %ctaid.x;"))
        .expect("group register");
    let reg = group
        .trim()
        .strip_prefix("mov.u32 ")
        .unwrap()
        .split(',')
        .next()
        .unwrap();
    let lines: Vec<_> = ptx.lines().map(str::trim).collect();
    assert!(
        lines.windows(2).any(|pair| {
            let Some(dest) = pair[0]
                .strip_prefix("cvt.u64.u32 ")
                .and_then(|line| line.strip_suffix(&format!(", {reg};")))
            else {
                return false;
            };
            pair[1].contains("add.u64 ") && pair[1].contains(&format!(", {dest}, 1;"))
        }),
        "cooperative fault must widen group id and offset by one:\n{ptx}"
    );
}

/// Migrated from `radix-kir-lower/src/lane/simplify_bitwise_test.rs`:
/// a mutated guarded variable must retain the trapping `mul.hi.s64` overflow check,
/// and masked vs unmasked selects/faults emit or elide `setp.gt.s64`, `selp.`,
/// and `atom.acquire.gpu.global.cas.b64`.
#[test]
fn guarded_mutated_var_keeps_mul_hi_and_select_fault_elision_shapes() {
    let target = nvptx();

    // Mutated guarded variable keeps `mul.hi.s64` check
    let mut k = KernelBuilder::new("mutated_guard");
    let input = k.scalar("input", ScalarType::I64);
    let replacement = k.scalar("replacement", ScalarType::I64);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let x = k.var(ScalarType::I64, input);
    let value = Expr::Var(x.id());
    let int = |v| expr::lit_int(ScalarType::I64, v);
    k.push(Stmt::If {
        cond: Expr::arith(
            ArithOp::And,
            Expr::compare(CompareOp::Ge, value.clone(), int(0)),
            Expr::compare(CompareOp::Le, value.clone(), int(255)),
        ),
        then_block: vec![
            Stmt::Assign {
                var: x.id(),
                value: replacement,
            },
            Stmt::Store {
                target: out.at(expr::lit_u32(0)),
                value: Expr::arith(ArithOp::Mul, value, int(16)),
                width: AccessWidth::W1,
                policy: StorePolicy::Trapping,
                align: AlignFact::Element,
            },
        ],
        else_block: vec![],
    });
    let mut p = ProgramBuilder::new("mutated_guard", &target, KernelTier::Unsafe);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = print_and_lint(&p.build());
    assert!(text.contains("mul.hi.s64"), "{text}");

    // Unmutated guarded variable elides `mul.hi.s64`
    let mut k2 = KernelBuilder::new("guarded_ok");
    let g_in = k2.buffer("input", ScalarType::I64, Access::Read);
    let out2 = k2.buffer("out", ScalarType::I64, Access::Write);
    let g = k2.bind(g_in.load(expr::lit_u32(0)));
    k2.push(Stmt::If {
        cond: Expr::arith(
            ArithOp::And,
            Expr::compare(CompareOp::Ge, g.clone(), int(0)),
            Expr::compare(CompareOp::Le, g.clone(), int(255)),
        ),
        then_block: vec![Stmt::Store {
            target: out2.at(expr::lit_u32(0)),
            value: Expr::arith(ArithOp::Mul, g, int(16)),
            width: AccessWidth::W1,
            policy: StorePolicy::Trapping,
            align: AlignFact::Element,
        }],
        else_block: vec![],
    });
    let mut p2 = ProgramBuilder::new("guarded_ok", &target, KernelTier::Unsafe);
    p2.stage(k2.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text2 = print_and_lint(&p2.build());
    assert!(!text2.contains("mul.hi.s64"), "{text2}");
}

/// Migrated from `radix-kir-lower/src/lane/simplify_if_convert_test.rs` and
/// `tests/scalar_select_source.rs`: nested selects emit `selp.` with no branch.
#[test]
fn nested_selects_emit_selp_without_branch() {
    let target = nvptx();
    let mut k = KernelBuilder::new("nested_select");
    let q = k.scalar("q", ScalarType::I64);
    let acc = k.scalar("acc", ScalarType::F32);
    let x = k.scalar("x", ScalarType::F32);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let inner = expr::select(
        Expr::compare(CompareOp::Lt, q.clone(), expr::lit_int(ScalarType::I64, 0)),
        Expr::arith(ArithOp::Sub, acc.clone(), x.clone()),
        acc.clone(),
    );
    let outer = expr::select(
        Expr::compare(CompareOp::Gt, q, expr::lit_int(ScalarType::I64, 0)),
        Expr::arith(ArithOp::Add, acc, x),
        inner,
    );
    k.store(out.at(expr::lit_u32(0)), outer);
    let mut p = ProgramBuilder::new("nested_select", &target, KernelTier::Unsafe);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = print_and_lint(&p.build());
    assert_eq!(text.matches("selp.").count(), 2, "{text}");
    assert!(!text.contains("bra "), "{text}");
}

/// Migrated from `radix-kir-lower/src/lane/tensor_compare_test.rs` and
/// `src/lane/tensor_test.rs` and `src/lane/vectorize_slp_test.rs`:
/// wide W4 loads with scalar bool or scalar s32 stores.
#[test]
fn wide_loads_pair_with_scalar_bool_and_s32_stores() {
    let target = nvptx();

    // Wide f32 load + 4 scalar bool stores
    let mut k = KernelBuilder::new("gt_zero");
    let src = k.aligned_buffer("b0", ScalarType::F32, Access::Read, AlignFact::Bytes(16));
    let dst = k.buffer("b1", ScalarType::Bool, Access::Write);
    let base = expr::mul(expr::thread_x(), expr::lit_u32(4));
    let quad = k.bind(expr::load_wide(
        src.at(base.clone()),
        AccessWidth::W4,
        AlignFact::Bytes(16),
    ));
    for lane in 0..4u8 {
        let elem = Expr::Extract {
            vector: Box::new(quad.clone()),
            lane,
        };
        let idx = expr::add(base.clone(), expr::lit_u32(u32::from(lane)));
        k.store(
            dst.at(idx),
            Expr::compare(CompareOp::Gt, elem, expr::lit_f32(0.0)),
        );
    }
    let mut p = ProgramBuilder::new("gt_zero", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let text = print_and_lint(&p.build());
    assert!(text.contains("ld.global.v4.f32"), "{text}");
    assert!(text.contains("st.global.u8"), "{text}");
    assert!(!text.contains("st.global.v4"), "{text}");

    // Wide i32 load + scalar s32 stores
    let mut ki = KernelBuilder::new("xor_i32");
    let src_i = ki.aligned_buffer("b0", ScalarType::I32, Access::Read, AlignFact::Bytes(16));
    let dst_i = ki.buffer("b1", ScalarType::I32, Access::Write);
    let base_i = expr::mul(expr::thread_x(), expr::lit_u32(4));
    let quad_i = ki.bind(expr::load_wide(
        src_i.at(base_i.clone()),
        AccessWidth::W4,
        AlignFact::Bytes(16),
    ));
    for lane in 0..4u8 {
        let elem = Expr::Extract {
            vector: Box::new(quad_i.clone()),
            lane,
        };
        let idx = expr::add(base_i.clone(), expr::lit_u32(u32::from(lane)));
        ki.store(
            dst_i.at(idx),
            Expr::arith(ArithOp::BitXor, elem, expr::lit_i32(7)),
        );
    }
    let mut pi = ProgramBuilder::new("xor_i32", &target, KernelTier::Default);
    pi.stage(ki.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let text_i = print_and_lint(&pi.build());
    assert!(text_i.contains("ld.global.v4.s32"), "{text_i}");
    assert!(!text_i.contains("st.global.v4"), "{text_i}");
    assert!(text_i.contains("st.global.s32"), "{text_i}");
}

/// Migrated from `radix-kir-lower/src/lane/tensor_scalar_sqrt_test.rs` and
/// `tests/lane_policy_float.rs`: pointwise float min/max emission across
/// tiers, determinism modes, and scalar widths (f32, f64).
#[test]
fn pointwise_float_extrema_ptx_tiers_and_widths() {
    let target = nvptx();
    for (cmp, name) in [(CompareOp::Lt, "min"), (CompareOp::Gt, "max")] {
        for width in [ScalarType::F32, ScalarType::F64] {
            for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
                for deterministic in [false, true] {
                    let mut k = KernelBuilder::new("extrema");
                    let a_buf = k.buffer("a", width, Access::Read);
                    let b_buf = k.buffer("b", width, Access::Read);
                    let out = k.buffer("out", width, Access::Write);
                    let i = expr::thread_x();
                    let a = k.bind(a_buf.load(i.clone()));
                    let b = k.bind(b_buf.load(i.clone()));
                    let zero = if width == ScalarType::F32 {
                        expr::lit_f32(0.0)
                    } else {
                        expr::lit_f64(0.0)
                    };
                    let zeros = if cmp == CompareOp::Gt {
                        expr::add(a.clone(), b.clone())
                    } else {
                        expr::neg(expr::add(expr::neg(a.clone()), expr::neg(b.clone())))
                    };
                    let tie = expr::select(expr::eq(a.clone(), zero), zeros, a.clone());
                    let ordered = expr::select(
                        Expr::compare(cmp, b.clone(), a.clone()),
                        b.clone(),
                        expr::select(Expr::compare(cmp, a.clone(), b.clone()), a.clone(), tie),
                    );
                    let body = expr::select(
                        Expr::compare(CompareOp::Ne, a.clone(), a.clone()),
                        a.clone(),
                        expr::select(
                            Expr::compare(CompareOp::Ne, b.clone(), b.clone()),
                            b.clone(),
                            ordered,
                        ),
                    );
                    k.store(out.at(i), expr::math1(MathFn::PointwiseExtremum, body));
                    let mut p = ProgramBuilder::new("extrema", &target, tier);
                    p.determinism(if deterministic {
                        Determinism::Deterministic
                    } else {
                        Determinism::Bounded
                    });
                    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
                    let text = print_and_lint(&p.build());
                    if tier == KernelTier::Unsafe && !deterministic && width == ScalarType::F32 {
                        assert!(
                            text.contains(&format!("{name}.ftz.f32")),
                            "{cmp:?} {width:?}: {text}"
                        );
                        assert!(!text.contains("setp.neu"), "{text}");
                    } else if tier == KernelTier::Unsafe && !deterministic {
                        let c = if name == "max" { "gt" } else { "lt" };
                        assert!(text.contains(&format!("setp.{c}.f64")), "{text}");
                        assert!(text.contains("selp.f64"), "{text}");
                        assert!(!text.contains("min.f64"), "{text}");
                        assert!(!text.contains("max.f64"), "{text}");
                    } else if width == ScalarType::F32 {
                        assert!(text.contains(&format!("{name}.NaN.f32")), "{text}");
                        assert!(!text.contains(&format!("{name}.NaN.ftz")), "{text}");
                    } else {
                        assert!(text.contains("setp.neu.f64"), "{text}");
                        assert!(!text.contains(&format!("{name}.f64")), "{text}");
                    }
                }
            }
        }
    }
}

/// Migrated from `radix-kir-lower/tests/lane_f16_fma.rs` and `src/lane/tensor_test.rs`.
#[test]
fn f16_fma_emits_native_fma_rn_f16() {
    let target = nvptx();
    let mut k = KernelBuilder::new("f16_fma");
    let a = k.buffer("a", ScalarType::F16, Access::Read);
    let b = k.buffer("b", ScalarType::F16, Access::Read);
    let c = k.buffer("c", ScalarType::F16, Access::Read);
    let out = k.buffer("out", ScalarType::F16, Access::Write);
    let i = expr::thread_x();
    k.store(
        out.at(i.clone()),
        expr::fma(
            expr::convert(a.load(i.clone()), ScalarType::F16),
            expr::convert(b.load(i.clone()), ScalarType::F16),
            expr::convert(c.load(i), ScalarType::F16),
        ),
    );
    let mut p = ProgramBuilder::new("f16_fma", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let text = print_and_lint(&p.build());
    assert!(text.contains("fma.rn.f16"), "{text}");
}

/// Migrated from `radix-kir-lower/tests/const_lut.rs`: u8 and bool const tables.
#[test]
fn const_lut_u8_and_bool_emit_const_align_1_u8() {
    let target = nvptx();
    for (scalar, elems) in [
        (
            ScalarType::U8,
            vec![
                Constant::Int {
                    ty: ScalarType::U8,
                    value: 3,
                },
                Constant::Int {
                    ty: ScalarType::U8,
                    value: 7,
                },
            ],
        ),
        (
            ScalarType::Bool,
            vec![Constant::Bool(false), Constant::Bool(true)],
        ),
    ] {
        let mut k = KernelBuilder::new("lut_byte");
        let lut = k.const_array("tbl", scalar, elems);
        let out = k.buffer("out", scalar, Access::Write);
        k.store(out.at(expr::thread_x()), lut.load(expr::thread_x()));
        let mut p = ProgramBuilder::new("lut_byte", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(2), Size::lit(1)));
        let text = print_and_lint(&p.build());
        assert!(text.contains(".const .align 1 .u8 "), "{scalar:?}: {text}");
        assert!(text.contains("ld.const.u8 "), "{scalar:?}: {text}");
    }
}

/// Migrated from `radix-kir-lower/tests/lane_bits.rs`:
/// 64-bit clamped shifts and f32/u32 bitcasts.
#[test]
fn clamped_64_bit_shifts_and_bitcasts_emit_min_shl_shr_mov() {
    let target = nvptx();
    let mut k = KernelBuilder::new("bits_ops");
    let x = k.buffer("x", ScalarType::U64, Access::Read);
    let s = k.buffer("s", ScalarType::U64, Access::Read);
    let f = k.buffer("f", ScalarType::F32, Access::Read);
    let out_l = k.buffer("out_l", ScalarType::U64, Access::Write);
    let out_r = k.buffer("out_r", ScalarType::U64, Access::Write);
    let out_b = k.buffer("out_b", ScalarType::U32, Access::Write);
    let i = expr::thread_x();
    let xv = k.bind(x.load(i.clone()));
    let sv = k.bind(s.load(i.clone()));
    k.store(
        out_l.at(i.clone()),
        Expr::arith(ArithOp::WrapShl, xv.clone(), sv.clone()),
    );
    k.store(out_r.at(i.clone()), Expr::arith(ArithOp::Shr, xv, sv));
    k.store(
        out_b.at(i.clone()),
        expr::bitcast(f.load(i), ScalarType::U32),
    );
    let mut p = ProgramBuilder::new("bits_ops", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let text = print_and_lint(&p.build());
    assert!(
        text.contains("shl.b64") && text.contains("shr.u64"),
        "{text}"
    );
    assert!(text.contains("min.u64"), "{text}");
    assert!(text.contains("mov.b32"), "{text}");
}

/// Migrated from `radix-kir-lower/tests/lane_floor_i32.rs`:
/// `cvt.rmi.s32.f32` fusion for `convert(floor(f32), i32)` and branchless `selp.s32`/`selp.s64`.
#[test]
fn floor_f32_to_i32_fuses_cvt_rmi_and_branchless_selp() {
    let target = nvptx();
    for out_ty in [ScalarType::I32, ScalarType::I64] {
        let mut k = KernelBuilder::new("floor_i32");
        let src = k.buffer("x", ScalarType::F32, Access::Read);
        let out = k.buffer("out", out_ty, Access::Write);
        let i = expr::thread_x();
        let x = k.bind(src.load(i.clone()));
        let floored = expr::convert(expr::math1(MathFn::Floor, x.clone()), ScalarType::I32);
        let wide = if out_ty == ScalarType::I64 {
            expr::convert(floored, ScalarType::I64)
        } else {
            floored
        };
        let in_range = Expr::arith(
            ArithOp::And,
            Expr::compare(CompareOp::Ge, x.clone(), expr::lit_f32(-2_147_483_648.0)),
            Expr::compare(CompareOp::Lt, x, expr::lit_f32(2_147_483_648.0)),
        );
        let fallback = expr::lit_int(out_ty, -99);
        k.store(out.at(i), expr::select(in_range, wide, fallback));
        let mut p = ProgramBuilder::new("floor_i32", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
        let text = print_and_lint(&p.build());
        assert!(text.contains("cvt.rmi.s32.f32"), "{out_ty:?}: {text}");
        assert!(!text.contains("cvt.rzi.s64.f32"), "{out_ty:?}: {text}");
        let expected_selp = if out_ty == ScalarType::I32 {
            "selp.s32"
        } else {
            "selp.s64"
        };
        assert!(text.contains(expected_selp), "{out_ty:?}: {text}");
        assert!(!text.contains(" bra "), "{out_ty:?}: {text}");
    }
}

/// Migrated from `radix-kir-lower/tests/lane_scalar_math_width.rs`:
/// transcendentals respect tier (`approx` only in Relaxed/Unsafe for F32, never in Default or F64).
#[test]
fn scalar_transcendentals_reach_ptx_math_tiers() {
    let target = nvptx();
    let build_math = |func: MathFn, width: ScalarType, tier: KernelTier, det: Determinism| {
        let mut k = KernelBuilder::new("math_tier");
        let src = k.buffer("x", width, Access::Read);
        let out = k.buffer("out", width, Access::Write);
        let i = expr::thread_x();
        k.store(out.at(i.clone()), expr::math1(func, src.load(i)));
        let mut p = ProgramBuilder::new("math_tier", &target, tier);
        p.determinism(det);
        p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
        p.build()
    };

    for (func, instruction) in [
        (MathFn::Sin, "sin.approx.ftz.f32"),
        (MathFn::Cos, "cos.approx.ftz.f32"),
        (MathFn::Exp, "ex2.approx.ftz.f32"),
        (MathFn::Log, "lg2.approx.ftz.f32"),
        (MathFn::Tanh, "tanh.approx.f32"),
        (MathFn::Rsqrt, "rsqrt.approx.ftz.f32"),
    ] {
        for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
            let text = print_and_lint(&build_math(
                func,
                ScalarType::F32,
                tier,
                Determinism::Bounded,
            ));
            assert!(text.contains(instruction), "{func:?} {tier:?}: {text}");
            assert!(!text.contains(".f64"), "{func:?} {tier:?}: {text}");
        }
        for det in [Determinism::Bounded, Determinism::Deterministic] {
            let text = print_and_lint(&build_math(func, ScalarType::F32, KernelTier::Default, det));
            assert!(
                !text.contains("approx") && text.contains(".f32"),
                "{func:?} {det:?}: {text}"
            );
        }
        if func != MathFn::Tanh {
            let text = print_and_lint(&build_math(
                func,
                ScalarType::F64,
                KernelTier::Unsafe,
                Determinism::Bounded,
            ));
            assert!(
                !text.contains("approx") && text.contains(".f64"),
                "{func:?} f64: {text}"
            );
        }
    }
}

/// Migrated from `radix-kir-lower/tests/lane_workgroup.rs`:
/// 128-lane workgroup launch emits `.maxntid 128, 1, 1`.
#[test]
fn workgroup_128_emits_maxntid_128() {
    let target = nvptx();
    let mut k = KernelBuilder::new("wg128");
    let src = k.buffer("b0", ScalarType::I64, Access::Read);
    let dst = k.buffer("b1", ScalarType::I64, Access::Write);
    let i = expr::thread_x();
    k.store(
        dst.at(i.clone()),
        Expr::arith(ArithOp::Add, src.load(i), expr::lit_int(ScalarType::I64, 7)),
    );
    let mut p = ProgramBuilder::new("wg128", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(128), Size::lit(2)));
    let text = print_and_lint(&p.build());
    assert!(text.contains(".maxntid 128, 1, 1"), "{text}");
}

/// Migrated from `radix-kir-lower/tests/gemv.rs` and `tests/shared_gemv_source.rs`:
/// fused shared-input GEMV (including 15 outputs) prints a single PTX entry.
#[test]
fn shared_input_gemv_prints_single_ptx_entry() {
    use radix_kir_lower::gemv::{CrossLaneFold, GemvProduct, GemvSpec, build};

    let target = nvptx();
    for outputs in [3usize, 15] {
        let products = (0..outputs)
            .map(|idx| GemvProduct {
                weight: (format!("w{idx}"), ScalarType::F32),
                output: (format!("y{idx}"), ScalarType::F32),
                rows: Size::lit(8 + idx as u64),
            })
            .collect();
        let spec = GemvSpec {
            name: format!("shared_gemv_{outputs}"),
            input: ("x".into(), ScalarType::F32),
            products,
            width: Size::lit(32),
            cross_lane: CrossLaneFold::Target,
            determinism: Determinism::Bounded,
            scaled: None,
        };
        let program = build(&spec, &target, KernelTier::Default).expect("shared GEMV builds");
        let printed = PtxPrinter::nvptx()
            .print(&program, &target)
            .expect("shared GEMV prints");
        assert_eq!(printed.stages.len(), 1);
        let text = printed.artifact.text().expect("PTX text");
        lint(text).unwrap_or_else(|e| panic!("GEMV {outputs} lint: {e}\n{text}"));
        assert!(text.contains(".visible .entry"), "{text}");
    }
}

/// Migrated from `radix-kir-lower/tests/quantized.rs`:
/// all 7 quantized layouts print on PTX with `ElemType::Packed` and unaligned
/// byte loads inside the reduction loop (including exact 22 byte loads for Q5_0).
#[test]
fn quantized_layouts_print_unaligned_byte_loads_on_ptx() {
    use radix_kir_lower::quantized::{QuantizedSpec, build};
    use radix_mir::abi::PackedStorageLayout as Layout;

    let target = nvptx();
    let layouts = [
        (Layout::Q8_0, (3, 160, 5)),
        (Layout::Q5_0, (3, 160, 5)),
        (Layout::Q4_K, (3, 512, 5)),
        (Layout::Q5_K, (3, 512, 5)),
        (Layout::Q6_K, (3, 512, 5)),
        (Layout::F16, (3, 70, 5)),
        (Layout::Bf16, (3, 70, 5)),
    ];

    for (layout, (m, k, n)) in layouts {
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            let spec = QuantizedSpec {
                name: format!("q_{layout:?}"),
                layout,
                m,
                k,
                n,
                left: ("x".into(), ScalarType::F32),
                right: "w".into(),
                output: ("y".into(), ScalarType::F32),
                determinism,
            };
            let program = build(&spec, &target, KernelTier::Default).expect("quantized builds");
            validate(&program, &target).expect("quantized validates");
            let printed = PtxPrinter::nvptx()
                .print(&program, &target)
                .unwrap_or_else(|e| panic!("{layout:?} on PTX: {e}"));
            assert_eq!(printed.stages[0].launch, program.stages[0].launch);
            assert!(
                printed.stages[0].bindings.iter().any(|b| matches!(
                    b.param(),
                    Some(radix_kir::BoundParam::Buffer {
                        name,
                        elem: radix_kir::ElemType::Packed(_),
                        ..
                    }) if name == "w"
                )),
                "{layout:?} missing packed buffer binding"
            );
            if determinism == Determinism::Bounded {
                let text = printed.artifact.text().unwrap();
                lint(text).unwrap_or_else(|e| panic!("{layout:?} lint: {e}\n{text}"));
                assert!(text.contains("ld.global.u8 "), "{layout:?}: {text}");
                let loop_body = text
                    .split("$L__BB1:")
                    .nth(1)
                    .unwrap()
                    .split("$L__BB2:")
                    .next()
                    .unwrap();
                assert!(
                    !loop_body.contains("ld.global.u16 "),
                    "{layout:?}: {loop_body}"
                );
                assert!(
                    !loop_body.contains("ld.global.u32 "),
                    "{layout:?}: {loop_body}"
                );
                if layout == Layout::Q5_0 {
                    assert_eq!(loop_body.matches("ld.global.u8 ").count(), 22);
                }
                if layout == Layout::Q8_0 {
                    assert_eq!(loop_body.matches("ld.global.u8 ").count(), 34);
                }
                let k_bytes = match layout {
                    Layout::Q4_K => Some(48),
                    Layout::Q5_K => Some(80),
                    Layout::Q6_K => Some(68),
                    _ => None,
                };
                if let Some(expected) = k_bytes {
                    assert_eq!(
                        loop_body.matches("ld.global.u8 ").count(),
                        expected,
                        "{layout:?}"
                    );
                }
            }
        }
    }
}

/// Migrated from `radix-kir-lower/tests/scatter_add_device.rs`:
/// two-stage scatter-add emits validation (with fault record CAS/release and
/// packed `(rows + 1) << 32 | id`) and deterministic accumulation loop.
#[test]
fn scatter_add_prints_validation_and_accumulation_stages() {
    use radix_kir_lower::kernel_plan::{PlanDim, ScatterAddPlan};
    use radix_kir_lower::recipes::{ScatterAddOperands, lower_scatter_add_kernel};
    use radix_mir::MirScalarLayout;

    let target = nvptx();
    let operands = ScatterAddOperands {
        ids: 0,
        updates: 1,
        output: 2,
    };
    for signed in [true, false] {
        let code = if signed {
            FAULT_FATAL_GATHER_SIGNED_BOUNDS
        } else {
            FAULT_FATAL_GATHER_BOUNDS
        };
        let plan = ScatterAddPlan {
            id_count: PlanDim::Literal(3),
            update_rows: PlanDim::Literal(3),
            update_cols: PlanDim::Literal(3),
            result_rows: PlanDim::Literal(4),
            result_cols: PlanDim::Literal(3),
            ids_layout: if signed {
                MirScalarLayout::I32
            } else {
                MirScalarLayout::U32
            },
            element_layout: MirScalarLayout::F32,
        };
        let elems = BTreeMap::from([
            (
                0,
                if signed {
                    ScalarType::I32
                } else {
                    ScalarType::U32
                },
            ),
            (1, ScalarType::F32),
            (2, ScalarType::F32),
        ]);
        let programs = lower_scatter_add_kernel(
            if signed { "signed" } else { "unsigned" },
            &plan,
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .expect("scatter-add lowers");
        let program = &programs[0];
        let printed = PtxPrinter::nvptx()
            .print(program, &target)
            .expect("scatter-add prints");
        assert_eq!(printed.stages.len(), 2);
        let entries: Vec<&str> = printed.stages.iter().map(|s| s.entry.as_str()).collect();
        assert!(
            entries[0].ends_with("scatter_add_validate_ids"),
            "{entries:?}"
        );
        assert!(
            entries[1].ends_with("scatter_add_accumulate"),
            "{entries:?}"
        );
        let record = printed.stages[0]
            .bindings
            .last()
            .expect("validate bindings");
        assert_eq!(record.source, BindingSource::FaultRecord);
        assert!(
            printed.stages[1]
                .bindings
                .iter()
                .all(|b| b.source != BindingSource::FaultRecord)
        );
        let text = printed.artifact.text().expect("PTX text");
        lint(text).unwrap_or_else(|e| panic!("scatter-add lint: {e}\n{text}"));
        assert!(text.starts_with("// Generated from KIR by the PTX printer."));
        assert!(text.contains(".version 7.8"));
        assert!(!text.contains("target triple"));
        let validation = text
            .split(&format!(".visible .entry {}(", entries[0]))
            .nth(1)
            .unwrap()
            .split(&format!(".visible .entry {}(", entries[1]))
            .next()
            .unwrap();
        let accumulation = text
            .split(&format!(".visible .entry {}(", entries[1]))
            .nth(1)
            .unwrap();
        assert!(
            validation.contains("atom.acquire.gpu.global.cas.b64"),
            "{validation}"
        );
        assert!(
            validation.contains("st.release.gpu.global.u64"),
            "{validation}"
        );
        assert!(validation.contains(&format!("{code};")), "{validation}");
        assert!(accumulation.contains("add.rn.f32"), "{accumulation}");
        assert!(accumulation.contains("div.u64"), "{accumulation}");
        assert!(accumulation.contains("rem.u64"), "{accumulation}");
    }
}

/// Migrated from `radix-kir-lower/tests/shaped_compare.rs`:
/// `radix_kir_lower::shaped_compare::build` emits warp vote for small counts,
/// `bar.red.and.pred` for large/runtime counts, and typed `setp` across f32/i64/u64/f64.
#[test]
fn shaped_compare_recipe_emits_fused_vote_and_bar_red_on_ptx() {
    use radix_kir_lower::shaped_compare::{
        ShapedCompareBroadcast, ShapedCompareOp, ShapedCompareSpec, build,
    };

    let target = nvptx();
    let make_spec = |name: &str,
                     op: ShapedCompareOp,
                     broadcast: ShapedCompareBroadcast,
                     elem: ScalarType,
                     count: Size,
                     extents: Vec<(String, u8)>| ShapedCompareSpec {
        name: name.to_owned(),
        op,
        broadcast,
        left: "left".to_owned(),
        right: "right".to_owned(),
        output: "out".to_owned(),
        elem,
        count,
        extents,
        determinism: Determinism::Bounded,
    };

    for (op, ptx_cmp) in [
        (ShapedCompareOp::Below, "lt"),
        (ShapedCompareOp::BelowEq, "le"),
        (ShapedCompareOp::Above, "gt"),
        (ShapedCompareOp::AboveEq, "ge"),
    ] {
        for broadcast in [
            ShapedCompareBroadcast::Shapes,
            ShapedCompareBroadcast::ShapeScalar,
            ShapedCompareBroadcast::ScalarShape,
        ] {
            let small = make_spec(
                "small_f32",
                op,
                broadcast,
                ScalarType::F32,
                Size::lit(16),
                vec![],
            );
            let ptx = print_and_lint(&build(&small, &target, KernelTier::Default).unwrap());
            assert!(ptx.contains("vote.sync.all.pred "), "{ptx}");
            assert!(ptx.contains(&format!("setp.{ptx_cmp}.f32 ")), "{ptx}");
            assert!(!ptx.contains(&format!("setp.{ptx_cmp}u.f32 ")), "{ptx}");
            assert!(!ptx.contains(".shared "), "{ptx}");
            assert_eq!(ptx.matches("st.global.u8 ").count(), 1, "{ptx}");

            let large = make_spec(
                "large_f32",
                op,
                broadcast,
                ScalarType::F32,
                Size::lit(512),
                vec![],
            );
            let ptx_large = print_and_lint(&build(&large, &target, KernelTier::Default).unwrap());
            assert!(ptx_large.contains("bar.red.and.pred "), "{ptx_large}");
            assert!(!ptx_large.contains(".shared "), "{ptx_large}");
        }
    }

    let runtime = make_spec(
        "runtime_2d",
        ShapedCompareOp::AboveEq,
        ShapedCompareBroadcast::ShapeScalar,
        ScalarType::I64,
        Size::Mul(
            Box::new(Size::extent("left", 0)),
            Box::new(Size::extent("left", 1)),
        ),
        vec![("left".into(), 0), ("left".into(), 1)],
    );
    let ptx_rt = print_and_lint(&build(&runtime, &target, KernelTier::Default).unwrap());
    assert!(ptx_rt.contains("setp.ge.s64 "), "{ptx_rt}");
    assert!(ptx_rt.contains("bar.red.and.pred "), "{ptx_rt}");

    let u64_spec = make_spec(
        "u64_cmp",
        ShapedCompareOp::Above,
        ShapedCompareBroadcast::ScalarShape,
        ScalarType::U64,
        Size::lit(64),
        vec![],
    );
    assert!(
        print_and_lint(&build(&u64_spec, &target, KernelTier::Default).unwrap())
            .contains("setp.gt.u64 ")
    );

    let f64_spec = make_spec(
        "f64_cmp",
        ShapedCompareOp::BelowEq,
        ShapedCompareBroadcast::ShapeScalar,
        ScalarType::F64,
        Size::lit(128),
        vec![],
    );
    let ptx_f64 = print_and_lint(&build(&f64_spec, &target, KernelTier::Default).unwrap());
    assert!(ptx_f64.contains("setp.le.f64 "), "{ptx_f64}");
    assert!(ptx_f64.contains("bar.red.and.pred "), "{ptx_f64}");
}

/// Migrated from `radix-kir-lower/tests/grid_reduce.rs`:
/// integer arg reductions across element/output widths and combine strategies print on PTX.
#[test]
fn integer_arg_grid_reductions_print_on_ptx() {
    use radix_kir_lower::grid_reduce::{ArgCoords, GridCombine, GridReduceSpec, OutIndex, build};

    let target = nvptx();
    for elem in [
        ScalarType::I8,
        ScalarType::U16,
        ScalarType::I32,
        ScalarType::U64,
    ] {
        for output in [ScalarType::I32, ScalarType::U32] {
            for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
                for op in [FoldOp::ArgMin, FoldOp::ArgMax] {
                    let spec = GridReduceSpec {
                        virtual_domain: None,
                        ordered: false,
                        name: "int_arg".into(),
                        op,
                        elem,
                        value: radix_kir_lower::lane::ReduceValue::Number,
                        term: None,
                        group: None,
                        group_captures: Vec::new(),
                        group_empty: None,
                        input: "x".into(),
                        output: "out".into(),
                        output_elem: output,
                        output_policy: StorePolicy::Plain,
                        out_index: OutIndex::Const(1),
                        arg_coords: ArgCoords::Flat,
                        count: Size::lit(1024),
                        determinism: Determinism::Bounded,
                        combine,
                    };
                    let program = build(&spec, &target, KernelTier::Default).unwrap_or_else(|e| {
                        panic!("{elem:?} {output:?} {combine:?} {op:?}: {e:?}")
                    });
                    let _ = print_and_lint(&program);
                }
            }
        }
    }
}

/// Migrated from `radix-kir-lower/src/lane/vectorize_test.rs`:
/// unaligned 64-bit W4 loads fall back to scalar loads instead of `.v2`,
/// and aligned/unaligned W2/W4 loads across types assemble cleanly with `ptxas`.
#[test]
fn unaligned_64_bit_w4_loads_fall_back_to_scalar_ptx() {
    let target = nvptx();
    for (scalar, op) in [
        (ScalarType::I64, "s64"),
        (ScalarType::U64, "u64"),
        (ScalarType::F64, "f64"),
    ] {
        let mut k = KernelBuilder::new("unaligned64");
        let src = k.buffer("src", scalar, Access::Read);
        let dst = k.buffer("dst", scalar, Access::Write);
        let quad = k.bind(expr::load_wide(
            src.at(expr::lit_u32(0)),
            AccessWidth::W4,
            AlignFact::Element,
        ));
        for lane in 0..4u8 {
            let elem = Expr::Extract {
                vector: Box::new(quad.clone()),
                lane,
            };
            k.store(dst.at(expr::lit_u32(u32::from(lane))), elem);
        }
        let mut p = ProgramBuilder::new("unaligned64", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = print_and_lint(&p.build());
        assert!(
            !text.contains(&format!("ld.global.v2.{op}")),
            "{scalar:?}: {text}"
        );
        assert!(
            text.contains(&format!("ld.global.{op} ")),
            "{scalar:?}: {text}"
        );
    }
}

/// Migrated from `radix-kir-lower/src/lane/simplify_coords_test.rs` and
/// `tests/range_guard_pipeline.rs`: hoisted power-of-two shift/mask stays before
/// the loop (`setp.lt.s64`), and widened unsigned extent guard uses `setp.ge.u64`.
#[test]
fn hoisted_coord_ops_stay_before_loop_and_extent_guard_is_unsigned() {
    let target = nvptx();
    let mut k = KernelBuilder::new("hoisted");
    let dst = k.buffer("b2", ScalarType::I64, Access::Write);
    let n = k.extent("b2", 0);
    let lane = expr::add(
        expr::mul(expr::group_x(), expr::lit_u32(64)),
        expr::thread_x(),
    );
    let row = k.bind(expr::convert(
        Expr::arith(ArithOp::Shr, lane.clone(), expr::lit_u32(4)),
        ScalarType::I64,
    ));
    let part = k.bind(expr::convert(
        Expr::arith(ArithOp::BitAnd, lane.clone(), expr::lit_u32(15)),
        ScalarType::I64,
    ));
    let lane_i64 = k.bind(expr::convert(lane, ScalarType::I64));
    let n_i64 = expr::convert(n, ScalarType::I64);
    k.if_then(Expr::compare(CompareOp::Lt, lane_i64.clone(), n_i64), |k| {
        k.for_range(
            expr::lit_int(ScalarType::I64, 0),
            expr::lit_int(ScalarType::I64, 2),
            Size::lit(1),
            |k, i| {
                k.store(
                    dst.at(lane_i64.clone()),
                    Expr::arith(
                        ArithOp::Add,
                        Expr::arith(ArithOp::Add, row.clone(), part.clone()),
                        i,
                    ),
                );
            },
        );
    });
    let mut p = ProgramBuilder::new("hoisted", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(2)));
    let text = print_and_lint(&p.build());
    let (before_loop, loop_and_after) = text.split_once("setp.lt.s64").unwrap();
    assert!(
        before_loop.contains("shr.u32")
            && (before_loop.contains("and.b32") || before_loop.contains("and.b64")),
        "{text}"
    );
    assert!(
        !loop_and_after.contains("shr.u32")
            && !loop_and_after.contains("and.b32")
            && !loop_and_after.contains("and.b64"),
        "{text}"
    );
    assert!(
        !text.contains("div.u32") && !text.contains("rem.u32"),
        "{text}"
    );
}

/// Migrated from `radix-kir-lower/src/lane/vectorize_test.rs`.
#[test]
#[ignore = "requires ptxas"]
fn wide_vector_loads_assemble_with_ptxas() {
    let ptxas = std::env::var_os("PTXAS").unwrap_or_else(|| "ptxas".into());
    let dir = tempfile::tempdir().unwrap();
    let target = nvptx();
    for scalar in [
        ScalarType::F32,
        ScalarType::I32,
        ScalarType::U32,
        ScalarType::U8,
        ScalarType::F16,
        ScalarType::Bf16,
    ] {
        for (width, lanes) in [(AccessWidth::W2, 2u8), (AccessWidth::W4, 4u8)] {
            let align = AlignFact::Bytes(u32::from(lanes) * scalar.size_bytes());
            let mut k = KernelBuilder::new("vec_ptxas");
            let src = k.aligned_buffer("src", scalar, Access::Read, align);
            let dst = k.buffer("dst", scalar, Access::Write);
            let base = expr::mul(expr::thread_x(), expr::lit_u32(u32::from(lanes)));
            let vec = k.bind(expr::load_wide(src.at(base.clone()), width, align));
            for lane in 0..lanes {
                let elem = Expr::Extract {
                    vector: Box::new(vec.clone()),
                    lane,
                };
                k.store(
                    dst.at(expr::add(base.clone(), expr::lit_u32(u32::from(lane)))),
                    elem,
                );
            }
            let mut p = ProgramBuilder::new("vec_ptxas", &target, KernelTier::Default);
            p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
            let ptx = print_and_lint(&p.build());
            let source = dir.path().join("k.ptx");
            std::fs::write(&source, ptx).unwrap();
            let output = std::process::Command::new(&ptxas)
                .arg("-arch=sm_80")
                .arg(&source)
                .arg("-o")
                .arg(dir.path().join("k.cubin"))
                .output()
                .expect("run ptxas");
            assert!(
                output.status.success(),
                "{scalar:?} {width:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

#[test]
fn tensor_topk_lowers_to_warp_butterfly_shuffle_ptx() {
    use radix_kir_lower::tensor_topk::{TopkParam, TopkSpec, build};

    let target = nvptx();
    let spec = TopkSpec {
        name: "topk_256_8".into(),
        outer: Size::lit(1),
        width: 256,
        inner: Size::lit(1),
        k: 8,
        runtime_width: None,
        descending: true,
        elem: ScalarType::F32,
        params: vec![
            TopkParam::Input("x".into(), ScalarType::F32),
            TopkParam::ValuesOut("vals".into(), ScalarType::F32),
            TopkParam::IndicesOut("idxs".into()),
        ],
        determinism: Determinism::Bounded,
    };
    let program = build(&spec, &target, KernelTier::Default)
        .expect("topk lowers")
        .expect("non-empty topk");
    let ptx = print_and_lint(&program);
    assert!(
        ptx.contains("shfl.sync."),
        "subgroup-parallel topk must emit PTX warp shuffle:\n{ptx}"
    );
    assert!(
        !ptx.contains("bar.sync"),
        "single-warp topk should stay in warp registers without CTA barriers:\n{ptx}"
    );
    assert!(
        !ptx.contains(".local "),
        "subgroup-parallel topk must not spill to local memory:\n{ptx}"
    );
}
