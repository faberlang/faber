use super::PtxPrinter;
use radix_kir::build::expr::{lit_int, lit_u32};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::capability::Feature;
use radix_kir::ir::{ArithOp, Expr};
use radix_kir::param::Access;
use radix_kir::printer::{PrintError, Printer};
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};

#[test]
fn a_signed_word_intermediate_outside_i64_is_refused_by_capability_name() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wide_intermediate");
    let a = k.scalar("a", ScalarType::I64);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let sum = Expr::arith(ArithOp::Add, a, lit_int(ScalarType::I64, 1));
    let value = Expr::arith(ArithOp::Div, sum, lit_int(ScalarType::I64, 2));
    k.store(out.at(lit_u32(0)), value);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));

    match PtxPrinter.print(&p.build(), &target) {
        Err(PrintError::Refused { missing }) => assert!(
            missing
                .missing
                .iter()
                .any(|requirement| requirement.feature == Feature::WideIntegerCarrier),
            "{}",
            missing.render()
        ),
        other => panic!("expected wide-carrier refusal, got {other:?}"),
    }
}

#[test]
fn math_ldexp_emits_branchless_three_step_ptx_for_f32_and_f64() {
    use radix_kir::ir::MathFn;

    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("ldexp_ptx");
    let xf = k.scalar("xf", ScalarType::F32);
    let xd = k.scalar("xd", ScalarType::F64);
    let ki = k.scalar("ki", ScalarType::I64);
    let ku = k.scalar("ku", ScalarType::U64);
    let out_f = k.buffer("out_f", ScalarType::F32, Access::Write);
    let out_d = k.buffer("out_d", ScalarType::F64, Access::Write);
    k.store(
        out_f.at(lit_u32(0)),
        Expr::math(MathFn::Ldexp, vec![xf, ki]),
    );
    k.store(
        out_d.at(lit_u32(0)),
        Expr::math(MathFn::Ldexp, vec![xd, ku]),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));

    let emitted = PtxPrinter.print(&p.build(), &target).expect("ldexp PTX");
    let text = emitted.artifact.text().expect("utf8 PTX");
    assert!(text.contains("min.s64"), "{text}");
    assert!(text.contains("min.u64"), "{text}");
    assert!(text.contains("mul.rn.f32"), "{text}");
    assert!(text.contains("mul.rn.f64"), "{text}");
    assert!(!text.contains("__nv_"), "must never call libdevice: {text}");
}

#[test]
fn signed_overflow_checks_only_flagged_sites_with_a_fault_record() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("signed_sites");
    let n = k.scalar("n", ScalarType::I32);
    let x = k.scalar("x", ScalarType::I64);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    for (index, op) in [ArithOp::Add, ArithOp::Sub, ArithOp::Mul]
        .into_iter()
        .enumerate()
    {
        let one = lit_int(ScalarType::I64, 1);
        k.store(
            out.at(lit_u32(index as u32)),
            Expr::arith(op, n.clone(), one.clone()),
        );
        k.store(
            out.at(lit_u32(index as u32 + 3)),
            Expr::arith(
                op,
                x.clone(),
                if op == ArithOp::Mul { x.clone() } else { one },
            ),
        );
    }
    let kernel = k.finish();
    assert_eq!(kernel.signed_word_sites(&[]).len(), 3);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).expect("PTX");
    let text = emitted.artifact.text().expect("utf8 PTX");
    assert_eq!(text.matches("setp.lt.s64").count(), 6, "{text}");
    assert_eq!(text.matches("mul.hi.s64").count(), 1, "{text}");
}

#[test]
fn consecutive_bounded_loads_share_base_with_constant_offsets() {
    let target = Target::nvptx_sm80();
    for bounded in [true, false] {
        let mut k = KernelBuilder::new("offset_loads");
        let input = k.buffer("input", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let raw = k.scalar("raw", ScalarType::U64);
        let base = k.bind(if bounded {
            Expr::arith(ArithOp::BitAnd, raw, lit_int(ScalarType::U64, 127))
        } else {
            raw
        });
        for i in 0..3 {
            let index = if i == 0 {
                base.clone()
            } else {
                Expr::arith(ArithOp::Add, base.clone(), lit_int(ScalarType::U64, i))
            };
            k.store(out.at(lit_u32(i as u32)), input.load(index));
        }
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
        let text = emitted.artifact.text().unwrap();
        if bounded {
            assert!(text.contains("+4]") && text.contains("+8]"), "{text}");
            assert_eq!(text.matches("cvt.u32.u64").count(), 1, "{text}");
        } else {
            assert!(!text.contains("+4]") && !text.contains("+8]"), "{text}");
            assert!(text.contains("add.u64"), "{text}");
        }
    }
}

#[test]
fn consecutive_bounded_scalar_stores_share_base_with_constant_offsets() {
    let target = Target::nvptx_sm80();
    for bounded in [true, false] {
        let mut k = KernelBuilder::new("offset_stores");
        let input = k.buffer("input", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let raw = k.scalar("raw", ScalarType::U64);
        let base = k.bind(if bounded {
            Expr::arith(ArithOp::BitAnd, raw, lit_int(ScalarType::U64, 127))
        } else {
            raw
        });
        let first = k.bind(input.load(base.clone()));
        let second = k.bind(input.load(Expr::arith(
            ArithOp::Add,
            base.clone(),
            lit_int(ScalarType::U64, 1),
        )));
        let third = k.bind(input.load(Expr::arith(
            ArithOp::Add,
            base.clone(),
            lit_int(ScalarType::U64, 2),
        )));
        k.store(out.at(base.clone()), first);
        k.store(
            out.at(Expr::arith(
                ArithOp::Add,
                base.clone(),
                lit_int(ScalarType::U64, 1),
            )),
            second,
        );
        k.store(
            out.at(Expr::arith(
                ArithOp::Add,
                base.clone(),
                lit_int(ScalarType::U64, 2),
            )),
            third,
        );
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
        let text = emitted.artifact.text().unwrap();
        let scalar_stores: Vec<&str> = text
            .lines()
            .filter(|l| l.contains("st.global.f32"))
            .collect();
        assert_eq!(scalar_stores.len(), 3, "{text}");
        if bounded {
            assert!(
                scalar_stores[1].contains("+4]") && scalar_stores[2].contains("+8]"),
                "the second and third stores reuse one base at byte offsets:\n{text}"
            );
            assert!(
                !scalar_stores[1].contains("+1]") && !scalar_stores[2].contains("+2]"),
                "the displacement is bytes, not elements:\n{text}"
            );
        } else {
            assert!(
                !scalar_stores[1].contains("+4]") && !scalar_stores[2].contains("+8]"),
                "an unproven index keeps the plain address computation:\n{text}"
            );
        }
    }
}

#[test]
fn cached_load_addresses_do_not_cross_branch_boundaries() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("branch_offsets");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let raw = k.scalar("raw", ScalarType::U64);
    let condition = Expr::compare(
        radix_kir::ir::CompareOp::Ne,
        k.scalar("condition", ScalarType::U32),
        lit_u32(0),
    );
    let base = k.bind(Expr::arith(
        ArithOp::BitAnd,
        raw,
        lit_int(ScalarType::U64, 127),
    ));
    k.if_then(condition, |k| {
        k.store(out.at(lit_u32(0)), input.load(base.clone()));
    });
    k.store(
        out.at(lit_u32(1)),
        input.load(Expr::arith(ArithOp::Add, base, lit_int(ScalarType::U64, 1))),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert_eq!(text.matches("cvt.u32.u64").count(), 2, "{text}");
}

#[test]
fn repeated_global_lane_is_computed_once_before_loop() {
    use radix_kir::build::expr;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("lane_reuse");
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let wide = |x| expr::convert(x, ScalarType::U64);
    let lane = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            wide(expr::group_x()),
            wide(expr::group_size_x()),
        ),
        wide(expr::thread_x()),
    );
    k.for_range(
        lit_int(ScalarType::I64, 0),
        lit_int(ScalarType::I64, 4),
        Size::lit(1),
        |k, i| {
            k.store(
                out.at(lit_u32(0)),
                Expr::arith(ArithOp::Add, lane.clone(), lane.clone()),
            );
            k.store(out.at(lit_u32(1)), expr::convert(i, ScalarType::U64));
        },
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(2)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert_eq!(text.matches("mul.wide.u32").count(), 1, "{text}");
    assert_eq!(text.matches("mul.lo.u64").count(), 0, "{text}");
    let (before, after) = text.split_once("setp.lt.s64").unwrap();
    assert!(
        before.contains("mul.wide.u32") && !after.contains("mul.wide.u32"),
        "{text}"
    );
}

#[test]
fn consecutive_loads_use_a_widened_word_base_without_repeated_conversion() {
    use radix_kir::build::expr;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("word_offsets");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let raw = k.scalar("raw", ScalarType::U32);
    let base = k.bind(expr::convert(
        Expr::arith(ArithOp::BitAnd, raw, lit_u32(127)),
        ScalarType::U64,
    ));
    for i in 0..3 {
        let index = if i == 0 {
            base.clone()
        } else {
            Expr::arith(ArithOp::Add, base.clone(), lit_int(ScalarType::U64, i))
        };
        k.store(out.at(lit_u32(i as u32)), input.load(index));
    }
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert!(text.contains("+4]") && text.contains("+8]"), "{text}");
    assert_eq!(text.matches("cvt.u32.u64").count(), 0, "{text}");
}

#[test]
fn offset_load_does_not_narrow_a_base_that_can_cross_u32_max() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("cross_u32");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let raw = k.scalar("raw", ScalarType::U64);
    let base = k.bind(Expr::arith(
        ArithOp::BitAnd,
        raw,
        lit_int(ScalarType::U64, u32::MAX.into()),
    ));
    let index = Expr::arith(ArithOp::Add, base, lit_int(ScalarType::U64, 1));
    k.store(out.at(lit_u32(0)), input.load(index));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert!(
        text.contains("add.u64") && text.contains("mad.lo.u64"),
        "{text}"
    );
    assert!(!text.contains("+4]"), "{text}");
}

#[test]
fn mixed_axis_coordinate_is_not_replaced_by_same_axis_lane() {
    use radix_kir::build::expr;
    use radix_kir::ir::Axis;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("mixed_axis");
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let wide = |x| expr::convert(x, ScalarType::U64);
    let mixed = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            wide(expr::group_x()),
            wide(expr::group_size_x()),
        ),
        wide(expr::thread_id(Axis::Y)),
    );
    k.store(out.at(lit_u32(0)), mixed);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert!(
        text.contains("%tid.y") && text.contains("mul.lo.u64"),
        "{text}"
    );
    assert!(!text.contains("mul.wide.u32"), "{text}");
}

#[test]
fn varying_load_base_is_recomputed_inside_each_loop_iteration() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("loop_offsets");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.for_range(
        lit_int(ScalarType::I64, 0),
        lit_int(ScalarType::I64, 4),
        Size::lit(1),
        |k, i| {
            let base = k.bind(Expr::arith(
                ArithOp::BitAnd,
                i,
                lit_int(ScalarType::I64, 15),
            ));
            k.store(out.at(lit_u32(0)), input.load(base.clone()));
            k.store(
                out.at(lit_u32(1)),
                input.load(Expr::arith(ArithOp::Add, base, lit_int(ScalarType::I64, 1))),
            );
        },
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    let (before, after) = text.split_once("setp.lt.s64").unwrap();
    assert!(!before.contains("+4]"), "{text}");
    assert!(after.contains("and.b64") && after.contains("+4]"), "{text}");
    assert_eq!(after.matches("cvt.u32.u64").count(), 1, "{text}");
}

#[test]
fn unused_extents_are_elided_but_nested_extents_are_loaded() {
    use radix_kir::ir::CompareOp;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("extent_liveness");
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let unused = k.extent(&a, 0);
    let used = k.extent(&a, 1);
    let _ = unused;
    let cond = Expr::compare(CompareOp::Ne, k.scalar("flag", ScalarType::U32), lit_u32(0));
    k.if_then(cond, |k| {
        k.for_range(lit_u32(0), lit_u32(2), Size::lit(1), |k, _| {
            k.store(out.at(lit_u32(0)), used);
        });
    });
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert!(
        !text
            .lines()
            .any(|l| l.contains("ld.param.u32") && l.contains("+0]")),
        "{text}"
    );
    assert!(
        text.lines()
            .any(|l| l.contains("ld.param.u32") && l.contains("+4]")),
        "{text}"
    );
}

#[test]
fn power_of_two_products_preserve_width_and_checked_overflow() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("strength");
    let x = k.scalar("x", ScalarType::I32);
    let y = k.scalar("y", ScalarType::I64);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    k.store(
        out.at(lit_u32(0)),
        Expr::arith(ArithOp::Mul, x.clone(), lit_int(ScalarType::I32, 8)),
    );
    k.store(
        out.at(lit_u32(1)),
        Expr::arith(ArithOp::Mul, x, lit_int(ScalarType::I32, 3)),
    );
    k.store(
        out.at(lit_u32(2)),
        Expr::arith(ArithOp::Mul, y, lit_int(ScalarType::I64, 8)),
    );
    let z = k.scalar("z", ScalarType::U32);
    k.store(
        out.at(lit_u32(3)),
        Expr::arith(ArithOp::Mul, z, lit_int(ScalarType::I64, 256)),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert!(text.contains("shl.b64") && text.contains(", 3;"), "{text}");
    assert!(
        text.lines()
            .any(|line| line.contains("shl.b64") && line.ends_with(", 8;")),
        "{text}"
    );
    assert!(text.contains("cvt.s64.s32"), "{text}");
    assert!(text.matches("mul.lo.s64").count() >= 2, "{text}");
    assert!(text.contains("mul.hi.s64"), "{text}");
}

#[test]
fn boolean_select_literals_keep_other_operand_evaluation() {
    use radix_kir::build::expr::{lit_bool, select};
    use radix_kir::ir::CompareOp;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("predicates");
    let input = k.buffer("input", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let flag = k.scalar("flag", ScalarType::U32);
    let a = Expr::compare(CompareOp::Ne, flag, lit_u32(0));
    let b = Expr::compare(CompareOp::Ne, input.load(lit_u32(0)), lit_u32(0));
    k.if_then(select(a.clone(), b.clone(), lit_bool(false)), |k| {
        k.store(out.at(lit_u32(0)), lit_u32(1))
    });
    k.if_then(select(a, lit_bool(true), b), |k| {
        k.store(out.at(lit_u32(1)), lit_u32(2))
    });
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert_eq!(text.matches("and.pred").count(), 1, "{text}");
    assert_eq!(text.matches("or.pred").count(), 1, "{text}");
    assert_eq!(text.matches("not.pred").count(), 0, "{text}");
    // Two buffer loads; the folded `flag` scalar comes from the inline block.
    assert_eq!(text.matches("ld.global.u32").count(), 2, "{text}");
    assert_eq!(text.matches("ld.param.u32").count(), 1, "{text}");
}

#[test]
fn predicate_select_keeps_load_inside_enclosing_branch() {
    use radix_kir::build::expr::{lit_bool, select};
    use radix_kir::ir::CompareOp;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("guarded_predicate");
    let input = k.buffer("input", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let flag = k.scalar("flag", ScalarType::U32);
    let guard = Expr::compare(CompareOp::Ne, flag.clone(), lit_u32(0));
    k.if_then(guard, |k| {
        let left = Expr::compare(CompareOp::Ne, flag, lit_u32(1));
        let right = Expr::compare(CompareOp::Ne, input.load(lit_u32(0)), lit_u32(0));
        k.if_then(select(left, right, lit_bool(false)), |k| {
            k.store(out.at(lit_u32(0)), lit_u32(1));
        });
    });
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    let guard_branch = text.find(" bra ").unwrap();
    let load = text.rfind("ld.global.u32").unwrap();
    assert!(guard_branch < load, "{text}");
    assert_eq!(text.matches("and.pred").count(), 1, "{text}");
}

#[test]
fn extent_used_only_as_loop_step_is_loaded() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("extent_step");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let _ = k.extent(&out, 0);
    k.for_range(lit_u32(0), lit_u32(8), Size::extent("out", 0), |k, i| {
        k.store(out.at(i), lit_u32(1));
    });
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert!(
        text.lines()
            .any(|l| l.contains("ld.param.u32") && l.contains("+0]")),
        "{text}"
    );
}

#[test]
fn nonconstant_boolean_select_keeps_both_arms() {
    use radix_kir::build::expr::select;
    use radix_kir::ir::CompareOp;
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("general_select");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let x = k.scalar("x", ScalarType::U32);
    let a = Expr::compare(CompareOp::Lt, x.clone(), lit_u32(1));
    let b = Expr::compare(CompareOp::Lt, x.clone(), lit_u32(2));
    let c = Expr::compare(CompareOp::Lt, x, lit_u32(3));
    k.if_then(select(a, b, c), |k| k.store(out.at(lit_u32(0)), lit_u32(1)));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert_eq!(text.matches("not.pred").count(), 1, "{text}");
    assert_eq!(text.matches("and.pred").count(), 2, "{text}");
    assert_eq!(text.matches("or.pred").count(), 1, "{text}");
}

#[test]
fn let_and_assign_aliased_bounded_offsets_share_one_ptx_load_base() {
    use radix_kir::build::expr;
    use radix_kir::ir::Stmt;
    use radix_kir::{Type, VarId};
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("aliased_offsets");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let raw = k.scalar("raw", ScalarType::U32);
    let base_val = expr::convert(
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

    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    assert!(text.contains("+4]") && text.contains("+8]"), "{text}");
    // One shared load base for kb/k1/k2, one fresh load for k1 after kb is reassigned,
    // plus four constant output stores.
    let f32_loads: Vec<&str> = text
        .lines()
        .filter(|l| l.trim_start().starts_with("ld.global.f32"))
        .collect();
    assert_eq!(f32_loads.len(), 4, "{text}");
    assert!(f32_loads[1].contains("+4]"), "{text}");
    assert!(f32_loads[2].contains("+8]"), "{text}");
    assert!(!f32_loads[3].contains("+4]"), "{text}");
}

fn build_swar_byte_sum_ptx(truncate_u32: bool, reassign_root: bool, bounded_root: bool) -> String {
    use radix_kir::build::expr;
    use radix_kir::ir::{Rounding, Stmt, StorePolicy};
    use radix_kir::{Type, VarId};
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("swar_byte_sum");
    let input = k.buffer(
        "input",
        if bounded_root {
            ScalarType::U32
        } else {
            ScalarType::U64
        },
        Access::Read,
    );
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let p = VarId(10);
    let even = VarId(11);
    let shr8 = VarId(12);
    let odd = VarId(13);
    let pair = VarId(14);
    let pair_i64 = VarId(15);
    let prod = VarId(16);
    let prod_alias = VarId(17);
    let prod_narrow = VarId(18);
    let sum = VarId(19);

    k.push(Stmt::Var {
        var: p,
        ty: Type::Scalar(ScalarType::U64),
    });
    k.push(Stmt::Var {
        var: prod_narrow,
        ty: Type::Scalar(ScalarType::I64),
    });
    let loaded = if bounded_root {
        expr::convert(input.load(lit_u32(0)), ScalarType::U64)
    } else {
        input.load(lit_u32(0))
    };
    k.push(Stmt::Assign {
        var: p,
        value: loaded,
    });
    k.push(Stmt::Let {
        var: even,
        value: Expr::arith(
            ArithOp::BitAnd,
            Expr::Var(p),
            lit_int(ScalarType::U64, 0x00ff_00ff),
        ),
    });
    k.push(Stmt::Let {
        var: shr8,
        value: Expr::arith(ArithOp::Shr, Expr::Var(p), lit_int(ScalarType::U64, 8)),
    });
    k.push(Stmt::Let {
        var: odd,
        value: Expr::arith(
            ArithOp::BitAnd,
            Expr::Var(shr8),
            lit_int(ScalarType::U64, 0x00ff_00ff),
        ),
    });
    k.push(Stmt::Let {
        var: pair,
        value: Expr::arith(ArithOp::Add, Expr::Var(even), Expr::Var(odd)),
    });
    k.push(Stmt::Let {
        var: pair_i64,
        value: Expr::Convert {
            value: Box::new(Expr::Var(pair)),
            to: ScalarType::I64,
            policy: StorePolicy::Wrapping,
            rounding: Rounding::NearestEven,
        },
    });
    k.push(Stmt::Let {
        var: prod,
        value: Expr::arith(
            ArithOp::WrapMul,
            Expr::Var(pair_i64),
            lit_int(ScalarType::I64, 65537),
        ),
    });
    k.push(Stmt::Let {
        var: prod_alias,
        value: Expr::Var(prod),
    });
    k.push(Stmt::Assign {
        var: prod_narrow,
        value: if truncate_u32 {
            Expr::Convert {
                value: Box::new(Expr::Var(prod_alias)),
                to: ScalarType::U32,
                policy: StorePolicy::Wrapping,
                rounding: Rounding::NearestEven,
            }
        } else {
            Expr::Var(prod_alias)
        },
    });
    if reassign_root {
        k.push(Stmt::Assign {
            var: p,
            value: lit_int(ScalarType::U64, 0),
        });
    }
    k.push(Stmt::Let {
        var: sum,
        value: Expr::arith(
            ArithOp::Shr,
            Expr::Var(prod_narrow),
            lit_int(ScalarType::I64, 16),
        ),
    });
    k.store(
        out.at(lit_u32(0)),
        Expr::Convert {
            value: Box::new(Expr::Var(sum)),
            to: ScalarType::U32,
            policy: StorePolicy::Wrapping,
            rounding: Rounding::NearestEven,
        },
    );
    let mut p = ProgramBuilder::new("swar", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    emitted.artifact.text().unwrap().to_owned()
}

#[test]
fn swar_four_byte_sum_lowers_to_dp4a() {
    let text = build_swar_byte_sum_ptx(true, false, true);
    assert_eq!(
        text.matches("dp4a.u32.u32").count(),
        1,
        "expected dp4a.u32.u32 for truncated SWAR byte sum:\n{text}"
    );
}

#[test]
fn swar_four_byte_sum_without_u32_truncation_does_not_emit_dp4a() {
    let text = build_swar_byte_sum_ptx(false, false, true);
    assert_eq!(
        text.matches("dp4a.u32.u32").count(),
        0,
        "64-bit product shifted without u32 truncation must not lower to dp4a:\n{text}"
    );
}

#[test]
fn swar_four_byte_sum_invalidated_on_root_reassignment() {
    let text = build_swar_byte_sum_ptx(true, true, true);
    assert_eq!(
        text.matches("dp4a.u32.u32").count(),
        0,
        "reassigned root must invalidate SWAR facts:\n{text}"
    );
}

#[test]
fn swar_four_byte_sum_unbounded_u64_does_not_emit_dp4a() {
    let text = build_swar_byte_sum_ptx(true, false, false);
    assert_eq!(
        text.matches("dp4a.u32.u32").count(),
        0,
        "unbounded u64 root must not lower to dp4a:\n{text}"
    );
}

fn build_swar_byte_sum_add_ptx(add_const: Option<i128>, reassign_before_add: bool) -> String {
    use radix_kir::build::expr;
    use radix_kir::ir::{Rounding, Stmt, StorePolicy};
    use radix_kir::{Type, VarId};
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("swar_byte_sum_add");
    let input = k.buffer("input", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let p = VarId(10);
    let even = VarId(11);
    let shr8 = VarId(12);
    let odd = VarId(13);
    let pair = VarId(14);
    let prod = VarId(15);
    let prod_narrow = VarId(16);
    let sum = VarId(17);
    let bias = VarId(18);
    let fused = VarId(19);

    k.push(Stmt::Var {
        var: p,
        ty: Type::Scalar(ScalarType::U64),
    });
    k.push(Stmt::Var {
        var: prod_narrow,
        ty: Type::Scalar(ScalarType::I64),
    });
    k.push(Stmt::Assign {
        var: p,
        value: expr::convert(input.load(lit_u32(0)), ScalarType::U64),
    });
    k.push(Stmt::Let {
        var: even,
        value: Expr::arith(
            ArithOp::BitAnd,
            Expr::Var(p),
            lit_int(ScalarType::U64, 0x00ff_00ff),
        ),
    });
    k.push(Stmt::Let {
        var: shr8,
        value: Expr::arith(ArithOp::Shr, Expr::Var(p), lit_int(ScalarType::U64, 8)),
    });
    k.push(Stmt::Let {
        var: odd,
        value: Expr::arith(
            ArithOp::BitAnd,
            Expr::Var(shr8),
            lit_int(ScalarType::U64, 0x00ff_00ff),
        ),
    });
    k.push(Stmt::Let {
        var: pair,
        value: Expr::arith(ArithOp::Add, Expr::Var(even), Expr::Var(odd)),
    });
    k.push(Stmt::Let {
        var: prod,
        value: Expr::arith(
            ArithOp::WrapMul,
            Expr::Var(pair),
            lit_int(ScalarType::U64, 65537),
        ),
    });
    k.push(Stmt::Assign {
        var: prod_narrow,
        value: Expr::Convert {
            value: Box::new(Expr::Var(prod)),
            to: ScalarType::U32,
            policy: StorePolicy::Wrapping,
            rounding: Rounding::NearestEven,
        },
    });
    k.push(Stmt::Let {
        var: sum,
        value: Expr::arith(
            ArithOp::Shr,
            Expr::Var(prod_narrow),
            lit_int(ScalarType::I64, 16),
        ),
    });
    if reassign_before_add {
        k.push(Stmt::Assign {
            var: p,
            value: lit_int(ScalarType::U64, 0),
        });
    }
    let acc_expr = match add_const {
        Some(c) => lit_int(ScalarType::U64, c),
        None => {
            k.push(Stmt::Let {
                var: bias,
                value: Expr::arith(
                    ArithOp::BitAnd,
                    expr::convert(input.load(lit_u32(1)), ScalarType::U64),
                    lit_int(ScalarType::U64, 0xffff),
                ),
            });
            Expr::Var(bias)
        }
    };
    k.push(Stmt::Let {
        var: fused,
        value: Expr::arith(
            ArithOp::Add,
            acc_expr,
            expr::convert(Expr::Var(sum), ScalarType::U64),
        ),
    });
    k.store(out.at(lit_u32(0)), Expr::Var(fused));
    let mut p = ProgramBuilder::new("swar_add", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    emitted.artifact.text().unwrap().to_owned()
}

#[test]
fn swar_byte_sum_add_fuses_constant_into_dp4a_accumulator() {
    let text = build_swar_byte_sum_add_ptx(Some(1_258_291_200), false);
    assert!(
        text.contains("dp4a.u32.u32") && text.contains("16843009, 1258291200;"),
        "expected constant bias fused into dp4a accumulator:\n{text}"
    );
}

#[test]
fn swar_byte_sum_add_fuses_bounded_var_into_dp4a_accumulator() {
    let text = build_swar_byte_sum_add_ptx(None, false);
    let non_zero_dp4a = text
        .lines()
        .filter(|l| l.contains("dp4a.u32.u32") && !l.trim_end().ends_with(", 0;"))
        .count();
    assert_eq!(
        non_zero_dp4a, 1,
        "expected bounded variable bias fused into dp4a accumulator:\n{text}"
    );
}

#[test]
fn swar_byte_sum_add_overflowing_constant_does_not_fuse_into_dp4a() {
    let text = build_swar_byte_sum_add_ptx(Some(i128::from(u32::MAX)), false);
    assert!(
        !text.contains(&format!("16843009, {};", u32::MAX)),
        "u32::MAX + byte_sum can exceed u32::MAX and must not fuse into 32-bit dp4a:\n{text}"
    );
}

#[test]
fn swar_byte_sum_add_invalidated_on_root_reassignment() {
    let text = build_swar_byte_sum_add_ptx(Some(1_258_291_200), true);
    assert!(
        !text.contains("16843009, 1258291200;"),
        "reassigned root must invalidate ByteSum before accumulator fusion:\n{text}"
    );
}

fn build_funnel_shift_ptx(shl_k: i128, shr_c: i128, reassign_hi: bool) -> String {
    use radix_kir::build::expr;
    use radix_kir::ir::Stmt;
    use radix_kir::{Type, VarId};
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("funnel_shift");
    let input = k.buffer("input", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let lo = VarId(10);
    let hi = VarId(11);
    let lhs = VarId(12);
    let rhs = VarId(13);
    let joined = VarId(14);

    k.push(Stmt::Var {
        var: lo,
        ty: Type::Scalar(ScalarType::U64),
    });
    k.push(Stmt::Var {
        var: hi,
        ty: Type::Scalar(ScalarType::U64),
    });
    k.push(Stmt::Assign {
        var: lo,
        value: expr::convert(input.load(lit_u32(0)), ScalarType::U64),
    });
    k.push(Stmt::Assign {
        var: hi,
        value: expr::convert(input.load(lit_u32(1)), ScalarType::U64),
    });
    k.push(Stmt::Let {
        var: lhs,
        value: Expr::arith(
            ArithOp::BitAnd,
            Expr::arith(
                ArithOp::WrapShl,
                Expr::Var(hi),
                lit_int(ScalarType::U64, shl_k),
            ),
            lit_int(ScalarType::U64, 0xffff_ffff),
        ),
    });
    k.push(Stmt::Let {
        var: rhs,
        value: Expr::arith(ArithOp::Shr, Expr::Var(lo), lit_int(ScalarType::U64, shr_c)),
    });
    if reassign_hi {
        k.push(Stmt::Assign {
            var: hi,
            value: lit_int(ScalarType::U64, 0),
        });
    }
    k.push(Stmt::Let {
        var: joined,
        value: Expr::arith(ArithOp::BitOr, Expr::Var(lhs), Expr::Var(rhs)),
    });
    k.store(out.at(lit_u32(0)), Expr::Var(joined));
    let mut p = ProgramBuilder::new("funnel", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    emitted.artifact.text().unwrap().to_owned()
}

#[test]
fn funnel_shift_bitor_lowers_to_shf_r_wrap_b32() {
    let text = build_funnel_shift_ptx(12, 20, false);
    assert_eq!(
        text.matches("shf.r.wrap.b32").count(),
        1,
        "expected shf.r.wrap.b32 for complementary 32-bit funnel shift:\n{text}"
    );
    assert!(text.contains(", 20;"), "{text}");
}

#[test]
fn funnel_shift_bitor_rejects_mismatched_shifts_and_reassigned_root() {
    let mismatched = build_funnel_shift_ptx(12, 19, false);
    assert_eq!(
        mismatched.matches("shf.r.wrap.b32").count(),
        0,
        "non-complementary shifts must not lower to shf.r.wrap.b32:\n{mismatched}"
    );
    let reassigned = build_funnel_shift_ptx(12, 20, true);
    assert_eq!(
        reassigned.matches("shf.r.wrap.b32").count(),
        0,
        "reassigned shift operand must invalidate MaskedShl fact:\n{reassigned}"
    );
}

#[test]
fn consecutive_aligned_wide_loads_share_one_ptx_base_with_offsets() {
    use radix_kir::build::expr;
    use radix_kir::ir::Stmt;
    use radix_kir::types::AccessWidth;
    use radix_kir::{AlignFact, Type, VarId};
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("wide_shared_base");
    let input = k.aligned_buffer("input", ScalarType::F32, Access::Read, AlignFact::Bytes(16));
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let raw = k.scalar("raw", ScalarType::U32);
    let base = VarId(10);
    let idx4 = VarId(11);
    let v0 = VarId(12);
    let v1 = VarId(13);
    k.push(Stmt::Var {
        var: base,
        ty: Type::Scalar(ScalarType::I64),
    });
    k.push(Stmt::Assign {
        var: base,
        value: expr::convert(
            Expr::arith(ArithOp::BitAnd, raw, lit_u32(1020)),
            ScalarType::I64,
        ),
    });
    k.push(Stmt::Let {
        var: idx4,
        value: Expr::arith(ArithOp::Add, Expr::Var(base), lit_int(ScalarType::I64, 4)),
    });
    k.push(Stmt::Let {
        var: v0,
        value: expr::load_wide(
            input.at(Expr::Var(base)),
            AccessWidth::W4,
            AlignFact::Bytes(16),
        ),
    });
    k.push(Stmt::Let {
        var: v1,
        value: expr::load_wide(
            input.at(Expr::Var(idx4)),
            AccessWidth::W4,
            AlignFact::Bytes(16),
        ),
    });
    k.store(
        out.at(lit_u32(0)),
        Expr::arith(
            ArithOp::Add,
            expr::extract(Expr::Var(v0), 0),
            expr::extract(Expr::Var(v1), 3),
        ),
    );
    let mut p = ProgramBuilder::new("wide_shared", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();
    let wide_loads: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("ld.global.v4.f32"))
        .collect();
    assert_eq!(wide_loads.len(), 2, "{text}");
    assert!(
        wide_loads[1].contains("+16];"),
        "second wide load should reuse the first load's base pointer at +16:\n{text}"
    );
}

#[test]
fn spanned_slab_origin_loads_hoist_base_to_prologue_and_share_offsets() {
    use radix_kir::build::expr;
    use radix_kir::ir::Stmt;
    use radix_kir::param::ConstantSlot;
    use radix_kir::types::AccessWidth;
    use radix_kir::{AlignFact, Param, Type, VarId};

    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("spanned_slab_shared_base");
    let w_slab = k.aligned_buffer(
        "w_slab",
        ScalarType::U32,
        Access::Read,
        AlignFact::Bytes(16),
    );
    let x_had = k.aligned_buffer("x_had", ScalarType::F32, Access::Read, AlignFact::Bytes(16));
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let raw = k.scalar("raw", ScalarType::U32);
    k.param(Param::Constants {
        name: "lanes".into(),
        slots: vec![
            ConstantSlot::Window("lanes".into()),
            ConstantSlot::SlabOrigin {
                buffer: "w_slab".into(),
            },
            ConstantSlot::SlabOrigin {
                buffer: "x_had".into(),
            },
            ConstantSlot::SlabOrigin {
                buffer: "out".into(),
            },
        ],
    });
    let slab_sub = |buf: &str, idx: Expr| {
        Expr::arith(
            ArithOp::WrapSub,
            idx,
            expr::convert(
                Expr::Extract {
                    vector: Box::new(Expr::SlabOriginOf(buf.into())),
                    lane: 0,
                },
                ScalarType::I64,
            ),
        )
    };

    let j0 = VarId(10);
    let j1 = VarId(11);
    let kb = VarId(12);
    let kb4 = VarId(13);
    let w0 = VarId(14);
    let w1 = VarId(15);
    let x0 = VarId(16);
    let x1 = VarId(17);
    let unshifted_w0 = VarId(18);
    k.push(Stmt::Let {
        var: j0,
        value: expr::convert(
            Expr::arith(ArithOp::BitAnd, raw.clone(), lit_u32(1020)),
            ScalarType::I64,
        ),
    });
    k.push(Stmt::Let {
        var: j1,
        value: Expr::arith(ArithOp::Add, Expr::Var(j0), lit_int(ScalarType::I64, 32)),
    });
    k.push(Stmt::Let {
        var: kb,
        value: expr::convert(
            Expr::arith(ArithOp::BitAnd, raw, lit_u32(1020)),
            ScalarType::I64,
        ),
    });
    k.push(Stmt::Let {
        var: kb4,
        value: Expr::arith(ArithOp::Add, Expr::Var(kb), lit_int(ScalarType::I64, 4)),
    });
    // Both slab-shifted loads of w_slab share one prologue-shifted base with +128.
    k.push(Stmt::Let {
        var: w0,
        value: expr::load(w_slab.at(slab_sub("w_slab", Expr::Var(j0)))),
    });
    k.push(Stmt::Let {
        var: w1,
        value: expr::load(w_slab.at(slab_sub("w_slab", Expr::Var(j1)))),
    });
    // Mixing an unshifted load of the same buffer/index var must not collide in load_bases.
    k.push(Stmt::Let {
        var: unshifted_w0,
        value: expr::load(w_slab.at(Expr::Var(j0))),
    });
    // Both slab-shifted W4 loads of x_had share one prologue-shifted base with +16.
    k.push(Stmt::Let {
        var: x0,
        value: expr::load_wide(
            x_had.at(slab_sub("x_had", Expr::Var(kb))),
            AccessWidth::W4,
            AlignFact::Bytes(16),
        ),
    });
    k.push(Stmt::Let {
        var: x1,
        value: expr::load_wide(
            x_had.at(slab_sub("x_had", Expr::Var(kb4))),
            AccessWidth::W4,
            AlignFact::Bytes(16),
        ),
    });
    let sum_u = Expr::arith(
        ArithOp::WrapAdd,
        Expr::arith(ArithOp::WrapAdd, Expr::Var(w0), Expr::Var(w1)),
        Expr::Var(unshifted_w0),
    );
    let sum_f = Expr::arith(
        ArithOp::Add,
        expr::convert(sum_u, ScalarType::F32),
        Expr::arith(
            ArithOp::Add,
            expr::extract(Expr::Var(x0), 0),
            expr::extract(Expr::Var(x1), 3),
        ),
    );
    k.store(out.at(slab_sub("out", Expr::Var(j0))), sum_f);
    let _ = Type::Scalar(ScalarType::F32);

    let mut p = ProgramBuilder::new("spanned_slab_shared", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let emitted = PtxPrinter.print(&p.build(), &target).unwrap();
    let text = emitted.artifact.text().unwrap();

    assert!(
        !text.contains("sub.s64") && !text.contains("mad.lo.s64"),
        "spanned slab loads/stores should use prologue effective base + mad.wide.u32:\n{text}"
    );
    let u32_loads: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("ld.global.u32") && !l.contains("%rd8"))
        .collect();
    assert_eq!(u32_loads.len(), 3, "{text}");
    assert!(
        u32_loads[1].contains("+128];"),
        "second w_slab load should share shifted base at +128:\n{text}"
    );
    assert_ne!(
        u32_loads[0].split('[').nth(1),
        u32_loads[2].split('[').nth(1),
        "unshifted load must not alias slab-shifted load base:\n{text}"
    );
    let wide_loads: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("ld.global.v4.f32"))
        .collect();
    assert_eq!(wide_loads.len(), 2, "{text}");
    assert!(
        wide_loads[1].contains("+16];"),
        "second spanned wide load should reuse shifted base at +16:\n{text}"
    );
}
