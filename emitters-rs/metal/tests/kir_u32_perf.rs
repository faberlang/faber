//! Metal word-width and range-check regression tests.

use faber_emit_metal::kir::MetalPrinter;
use radix_kir::build::expr::{add, convert, group_size_x, group_x, index, lit_int, mul, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::StorePolicy;
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::types::AccessWidth;
use radix_kir::validate::validate;
use radix_kir::{Expr, KernelTier, Launch, Program, ScalarType, Size, Target};

/// `out[i] = op(a[i], b[i])` into a cell of `out_ty` under `policy`.
fn program(
    elem: ScalarType,
    out_ty: ScalarType,
    policy: StorePolicy,
    op: impl FnOnce(Expr, Expr) -> Expr,
) -> Program {
    let target = Target::metal();
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", elem, Access::Read);
    let b = k.buffer("b", elem, Access::Read);
    let out = k.buffer("out", out_ty, Access::Write);
    let i = k.bind(index(add(mul(group_x(), group_size_x()), thread_x())));
    let value = op(a.load(i.clone()), b.load(i.clone()));
    k.store_with(out.at(i), value, AccessWidth::W1, policy);
    let mut p = ProgramBuilder::new("k", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

fn msl(program: &Program) -> Result<String, String> {
    let target = Target::metal();
    validate(program, &target).map_err(|error| format!("{error:?}"))?;
    let printed = MetalPrinter
        .print(program, &target)
        .map_err(|error| error.to_string())?;
    Ok(printed.artifact.text().expect("MSL is text").to_owned())
}

#[test]
fn reduced_ring_operations_use_uint_without_changing_wide_results() {
    use radix_kir::ir::ArithOp;
    for (op, symbol) in [
        (ArithOp::WrapAdd, "+"),
        (ArithOp::WrapSub, "-"),
        (ArithOp::WrapMul, "*"),
    ] {
        let text = msl(&program(
            ScalarType::U32,
            ScalarType::U32,
            StorePolicy::Plain,
            |a, b| convert(Expr::arith(op, a, b), ScalarType::U32),
        ))
        .expect("prints");
        assert!(
            text.contains(&format!("b_a[v0] {symbol} b_b[v0]"))
                || text.contains(&format!("(uint)b_a[v0] {symbol} (uint)b_b[v0]")),
            "{text}"
        );
        let stored = msl(&program(
            ScalarType::U32,
            ScalarType::U32,
            StorePolicy::Wrapping,
            |a, b| Expr::arith(op, a, b),
        ))
        .expect("prints");
        assert!(
            stored.contains(&format!("b_a[v0] {symbol} b_b[v0]"))
                || stored.contains(&format!("(uint)b_a[v0] {symbol} (uint)b_b[v0]")),
            "{stored}"
        );
        let wide = msl(&program(
            ScalarType::U32,
            ScalarType::I64,
            StorePolicy::Plain,
            |a, b| Expr::arith(op, a, b),
        ))
        .expect("prints");
        assert!(wide.contains(&format!("{symbol} (ulong)")), "{wide}");
    }
}

#[test]
fn proven_word_sum_and_product_are_native_but_unbounded_sum_is_wide() {
    use radix_kir::ir::ArithOp;
    for op in [ArithOp::Add, ArithOp::Mul] {
        let text = msl(&program(
            ScalarType::U32,
            ScalarType::U64,
            StorePolicy::Plain,
            |a, b| {
                let mask = || lit_int(ScalarType::U32, 255);
                convert(
                    Expr::arith(
                        op,
                        Expr::arith(ArithOp::BitAnd, a, mask()),
                        Expr::arith(ArithOp::BitAnd, b, mask()),
                    ),
                    ScalarType::U64,
                )
            },
        ))
        .expect("prints");
        let symbol = if op == ArithOp::Add { "+" } else { "*" };
        let carrier = if op == ArithOp::Add { "long" } else { "ulong" };
        assert!(
            text.contains(&format!(
                "(uint)(({carrier})(b_a[v0] & 255u)) {symbol} (uint)(({carrier})(b_b[v0] & 255u))"
            )),
            "{text}"
        );
    }
    let text = msl(&program(
        ScalarType::U32,
        ScalarType::U64,
        StorePolicy::Plain,
        |a, b| convert(add(a, b), ScalarType::U64),
    ))
    .expect("prints");
    assert!(text.contains("((long)b_a[v0]) + ((long)b_b[v0])"), "{text}");
}

#[test]
fn repeated_global_lane_is_hoisted_out_of_loop() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("lane_loop");
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    k.for_range(
        lit_int(ScalarType::U32, 0),
        lit_int(ScalarType::U32, 4),
        Size::lit(1),
        |k, i| {
            let lane = add(mul(group_x(), group_size_x()), thread_x());
            k.store(out.at(i.clone()), convert(lane.clone(), ScalarType::U64));
            k.store(out.at(i), convert(lane, ScalarType::U64));
        },
    );
    let mut p = ProgramBuilder::new("lane_loop", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(32)));
    let text = msl(&p.build()).expect("prints");
    assert_eq!(text.matches("kir_gid.x").count(), 1, "{text}");
    assert_eq!(text.matches("kir_global_lane_x").count(), 3, "{text}");
    assert!(
        text.find("kir_global_lane_x").unwrap() < text.find("for (").unwrap(),
        "{text}"
    );
}

#[test]
fn trapping_loop_store_elides_only_proven_range_checks() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("loop_checks");
    let input = k.buffer("input", ScalarType::I64, Access::Read);
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    k.for_range(
        lit_int(ScalarType::I64, 0),
        lit_int(ScalarType::I64, 64),
        Size::lit(1),
        |k, i| {
            k.store_with(
                out.at(i.clone()),
                i.clone(),
                AccessWidth::W1,
                StorePolicy::Trapping,
            );
            k.store_with(
                out.at(i.clone()),
                input.load(i),
                AccessWidth::W1,
                StorePolicy::Trapping,
            );
        },
    );
    let mut p = ProgramBuilder::new("loop_checks", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert_eq!(
        text.matches("kir_fault_write(kir_fault").count(),
        1,
        "{text}"
    );
    let first_store = text.find("b_out[v0] = (int)((int)v0);").expect(&text);
    let load = text.find("const long v1 = b_input[v0];").expect(&text);
    let guard = text
        .find("if (((((ulong)(v1) + 0x80000000ul) >> 32u) != 0ul))")
        .expect(&text);
    let fault = text
        .find("kir_fault_write(kir_fault, kir_f_want, 2147483650u, 0ul);")
        .expect(&text);
    let second_store = text.find("b_out[v0] = (int)v1;").expect(&text);
    assert!(
        first_store < load && load < guard && guard < fault && fault < second_store,
        "{text}"
    );
}

#[test]
fn signed_widened_words_use_native_bitwise_but_keep_signed_wide_type() {
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
    let mut k = KernelBuilder::new("signed_words");
    let input = k.buffer("input", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let word = k.bind(convert(input.load(thread_x()), ScalarType::I64));
    let bits = k.bind(Expr::arith(
        ArithOp::BitAnd,
        word,
        lit_int(ScalarType::I64, 0xffff_ffff),
    ));
    k.store(out.at(thread_x()), bits);
    let mut p = ProgramBuilder::new("signed_words", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const uint v0 = b_input[kir_tid.x]"),
        "{text}"
    );
    assert!(
        text.contains("const uint v1 = (v0 & 4294967295u)"),
        "{text}"
    );
    assert!(text.contains("((long)v1)"), "{text}");
}

#[test]
fn reduced_ring_keeps_low_bits_at_wide_boundaries() {
    use radix_kir::ir::ArithOp;
    for (op, symbol) in [
        (ArithOp::WrapAdd, "+"),
        (ArithOp::WrapSub, "-"),
        (ArithOp::WrapMul, "*"),
    ] {
        let text = msl(&program(
            ScalarType::U64,
            ScalarType::U32,
            StorePolicy::Wrapping,
            |a, b| Expr::arith(op, a, b),
        ))
        .expect("prints");
        assert!(
            text.contains(&format!("(uint)b_a[v0] {symbol} (uint)b_b[v0]")),
            "{text}"
        );
        for a in [
            0_u64,
            1,
            u32::MAX as u64,
            1 << 32,
            u64::MAX,
            i64::MIN as u64,
        ] {
            for b in [0_u64, 1, u32::MAX as u64, 1 << 32, u64::MAX] {
                let wide = match op {
                    ArithOp::WrapAdd => a.wrapping_add(b),
                    ArithOp::WrapSub => a.wrapping_sub(b),
                    _ => a.wrapping_mul(b),
                } as u32;
                let (a, b) = (a as u32, b as u32);
                let word = match op {
                    ArithOp::WrapAdd => a.wrapping_add(b),
                    ArithOp::WrapSub => a.wrapping_sub(b),
                    _ => a.wrapping_mul(b),
                };
                assert_eq!(wide, word, "{op:?} {a} {b}");
            }
        }
    }
}

#[test]
fn truncated_lane_product_is_not_replaced_with_wide_lane() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("truncated_lane");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let product = convert(mul(group_x(), group_size_x()), ScalarType::U32);
    let value = add(product, thread_x());
    k.store(out.at(thread_x()), value);
    let mut p = ProgramBuilder::new("truncated_lane", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(2)));
    let text = msl(&p.build()).expect("prints");
    assert!(!text.contains("kir_global_lane_x"), "{text}");
}

#[test]
fn let_and_assign_aliased_bounded_offsets_fold_in_msl_buffer_loads() {
    use radix_kir::build::expr::lit_u32;
    use radix_kir::ir::{ArithOp, Stmt};
    use radix_kir::{Type, VarId};
    let target = Target::metal();
    let mut k = KernelBuilder::new("aliased_msl_offsets");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let raw = k.scalar("raw", ScalarType::U32);
    let base_val = convert(
        Expr::arith(ArithOp::BitAnd, raw, lit_u32(1023)),
        ScalarType::I64,
    );
    let kb = VarId(10);
    let k1_let = VarId(11);
    let k1 = VarId(12);
    let k2_let = VarId(13);
    let k2 = VarId(14);
    k.push(Stmt::Var {
        var: kb,
        ty: Type::Scalar(ScalarType::I64),
    });
    k.push(Stmt::Var {
        var: k1,
        ty: Type::Scalar(ScalarType::I64),
    });
    k.push(Stmt::Var {
        var: k2,
        ty: Type::Scalar(ScalarType::I64),
    });
    k.push(Stmt::Assign {
        var: kb,
        value: base_val,
    });
    k.push(Stmt::Let {
        var: k1_let,
        value: Expr::arith(ArithOp::Add, Expr::Var(kb), lit_int(ScalarType::I64, 1)),
    });
    k.push(Stmt::Assign {
        var: k1,
        value: Expr::Var(k1_let),
    });
    k.push(Stmt::Let {
        var: k2_let,
        value: Expr::arith(ArithOp::Add, Expr::Var(kb), lit_int(ScalarType::I64, 2)),
    });
    k.push(Stmt::Assign {
        var: k2,
        value: Expr::Var(k2_let),
    });
    k.store(out.at(lit_u32(0)), input.load(Expr::Var(kb)));
    k.store(out.at(lit_u32(1)), input.load(Expr::Var(k1)));
    k.store(out.at(lit_u32(2)), input.load(Expr::Var(k2)));
    // Reassigning kb must invalidate stale offsets derived from kb.
    k.push(Stmt::Assign {
        var: kb,
        value: lit_int(ScalarType::I64, 100),
    });
    k.store(out.at(lit_u32(3)), input.load(Expr::Var(k1)));

    let mut p = ProgramBuilder::new("aliased_msl_offsets", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("b_input[(v10 + 1l)]") && text.contains("b_input[(v10 + 2l)]"),
        "{text}"
    );
    assert!(text.contains("b_input[v12]"), "{text}");
}

#[test]
fn reduced_bindings_chain_emits_32bit_ring_mul_in_msl() {
    use radix_kir::VarId;
    use radix_kir::ir::{ArithOp, Rounding, Stmt};
    let target = Target::metal();
    let mut k = KernelBuilder::new("reduced_ring_chain");
    let a = k.buffer("a", ScalarType::U64, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let prod = VarId(10);
    let alias = VarId(11);
    k.push(Stmt::Let {
        var: prod,
        value: Expr::arith(
            ArithOp::WrapMul,
            a.load(thread_x()),
            lit_int(ScalarType::U64, 2_212_286_765),
        ),
    });
    k.push(Stmt::Let {
        var: alias,
        value: Expr::Var(prod),
    });
    k.store(
        out.at(thread_x()),
        Expr::Convert {
            value: Box::new(Expr::Var(alias)),
            to: ScalarType::U32,
            policy: StorePolicy::Wrapping,
            rounding: Rounding::NearestEven,
        },
    );
    let mut p = ProgramBuilder::new("reduced_ring_chain", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const uint v10 = ((uint)b_a[kir_tid.x] * 2212286765u);"),
        "{text}"
    );
    assert!(text.contains("const uint v11 = v10;"), "{text}");
    assert!(!text.contains("(ulong)"), "{text}");
}

#[test]
fn reduced_bindings_skips_multi_use_ring_mul_in_msl() {
    use radix_kir::VarId;
    use radix_kir::ir::{ArithOp, Rounding, Stmt};
    let target = Target::metal();
    let mut k = KernelBuilder::new("reduced_ring_multi_use");
    let a = k.buffer("a", ScalarType::U64, Access::Read);
    let out32 = k.buffer("out32", ScalarType::U32, Access::Write);
    let out64 = k.buffer("out64", ScalarType::U64, Access::Write);
    let prod = VarId(10);
    k.push(Stmt::Let {
        var: prod,
        value: Expr::arith(
            ArithOp::WrapMul,
            a.load(thread_x()),
            lit_int(ScalarType::U64, 2_212_286_765),
        ),
    });
    k.store(
        out32.at(thread_x()),
        Expr::Convert {
            value: Box::new(Expr::Var(prod)),
            to: ScalarType::U32,
            policy: StorePolicy::Wrapping,
            rounding: Rounding::NearestEven,
        },
    );
    k.store(out64.at(thread_x()), Expr::Var(prod));
    let mut p = ProgramBuilder::new("reduced_ring_multi_use", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(text.contains("const ulong v10 ="), "{text}");
}
