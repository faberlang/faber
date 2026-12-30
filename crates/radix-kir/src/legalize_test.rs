use super::*;
use crate::build::expr::{convert_with, fma, lit_f64};

#[test]
fn fma_inference_preserves_precision_and_broadcast_width() {
    let mut state = State::new(
        &[],
        &vec![],
        &[],
        &[],
        &[],
        crate::range::Facts::standalone(),
    );
    let scalar = Type::Scalar(S::F64);
    let vector = Type::Vector {
        elem: S::F64,
        width: VectorWidth::W4,
    };
    state.vars.insert(VarId(0), scalar.clone());
    state.vars.insert(VarId(1), vector.clone());
    let scalar_fma = fma(
        Expr::Var(VarId(0)),
        Expr::Var(VarId(0)),
        Expr::Var(VarId(0)),
    );
    let vector_fma = fma(
        Expr::Var(VarId(1)),
        Expr::Var(VarId(1)),
        Expr::Var(VarId(1)),
    );
    let broadcast = fma(
        Expr::Var(VarId(0)),
        Expr::Var(VarId(1)),
        Expr::Var(VarId(1)),
    );
    assert_eq!(state.infer(&scalar_fma), Some(scalar));
    assert_eq!(state.infer(&vector_fma), Some(vector.clone()));
    assert_eq!(state.infer(&broadcast), Some(vector));
    let missing = fma(
        Expr::Var(VarId(2)),
        Expr::Var(VarId(1)),
        Expr::Var(VarId(1)),
    );
    assert_eq!(state.infer(&missing), None);
}

#[test]
fn fma_f64_trapping_conversion_reports_the_actual_source() {
    let mut state = State::new(
        &[],
        &vec![],
        &[],
        &[],
        &[],
        crate::range::Facts::standalone(),
    );
    let value = fma(lit_f64(2.0), lit_f64(3.0), lit_f64(1.0));
    let conversion = convert_with(value, S::I32, StorePolicy::Trapping, Rounding::TowardZero);
    assert_eq!(
        state.expr(conversion).unwrap_err(),
        LegalizeError::TrappingConversion {
            from: S::F64,
            to: S::I32
        }
    );
}

#[test]
fn arithmetic_elides_only_proven_overflow_checks() {
    use crate::build::expr::lit_int;
    let mut state = State::new(
        &[],
        &vec![],
        &[],
        &[],
        &[],
        crate::range::Facts::standalone(),
    );
    for op in [ArithOp::Add, ArithOp::Sub, ArithOp::Mul] {
        let (pre, result) = state
            .arithmetic(op, lit_int(S::I64, 7), lit_int(S::I64, 2), false)
            .unwrap();
        assert!(pre.is_empty());
        assert!(matches!(result, Expr::Arith(..)));
    }
    let (pre, _) = state
        .arithmetic(
            ArithOp::Add,
            lit_int(S::I64, i64::MAX.into()),
            lit_int(S::I64, 1),
            false,
        )
        .unwrap();
    assert_eq!(
        pre.iter()
            .filter(|s| matches!(
                s,
                Stmt::If {
                    cond: Expr::Overflows {
                        op: WordOp::Add,
                        carrier: S::I64,
                        ..
                    },
                    ..
                }
            ))
            .count(),
        1
    );
    state.vars.insert(VarId(0), Type::Scalar(S::I64));
    let (pre, _) = state
        .arithmetic(ArithOp::Mul, Expr::Var(VarId(0)), lit_int(S::I64, 2), false)
        .unwrap();
    assert!(pre.iter().any(|s| matches!(
        s,
        Stmt::If {
            cond: Expr::Overflows {
                op: WordOp::Mul,
                ..
            },
            ..
        }
    )));
    let (pre, _) = state
        .arithmetic(ArithOp::Sub, lit_int(S::U64, 0), lit_int(S::U64, 1), false)
        .unwrap();
    assert!(pre.iter().any(|s| matches!(
        s,
        Stmt::If {
            cond: Expr::Overflows {
                op: WordOp::Sub,
                carrier: S::U64,
                ..
            },
            ..
        }
    )));
}

#[test]
fn legalize_elides_guarded_loop_and_flow_checks_but_keeps_unguarded() {
    use crate::KernelTier;
    use crate::build::{KernelBuilder, ProgramBuilder, expr};
    use crate::param::Access;
    use crate::program::{Launch, Program};
    use crate::size::Size;
    use crate::target::Target;

    let has_overflow_check = |program: &Program| -> bool {
        let mut found = false;
        for stage in &program.stages {
            if let Some(kernel) = stage.kernel() {
                crate::walk::for_each_stmt(&kernel.body, &mut |stmt| {
                    if matches!(
                        stmt,
                        Stmt::If {
                            cond: Expr::Overflows { .. },
                            ..
                        }
                    ) {
                        found = true;
                    }
                });
            }
        }
        found
    };

    let target = Target::metal();

    // Guarded loop counter: k in 0..2560, computing k * 960 and k + 1.
    let mut k = KernelBuilder::new("counted");
    let out = k.buffer("out", S::I64, Access::Write);
    let counter = k.var(S::I64, expr::lit_int(S::I64, 0));
    let counter_var = Expr::Var(counter.id());
    k.push(Stmt::Loop {
        body: vec![Stmt::If {
            cond: Expr::compare(
                CompareOp::Lt,
                counter_var.clone(),
                expr::lit_int(S::I64, 2560),
            ),
            then_block: vec![
                Stmt::Store {
                    target: out.at(expr::lit_u32(0)),
                    value: Expr::arith(
                        ArithOp::Mul,
                        counter_var.clone(),
                        expr::lit_int(S::I64, 960),
                    ),
                    width: crate::types::AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: crate::AlignFact::Element,
                },
                Stmt::Assign {
                    var: counter.id(),
                    value: Expr::arith(ArithOp::Add, counter_var, expr::lit_int(S::I64, 1)),
                },
            ],
            else_block: vec![Stmt::Break],
        }],
    });
    let mut pb = ProgramBuilder::new("counted", &target, KernelTier::Default);
    pb.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let legal = legalize(&pb.build(), &target).expect("legalizes guarded loop");
    assert!(
        !has_overflow_check(legal.program()),
        "guarded loop counter arithmetic should not emit overflow checks"
    );

    // Both halves of a compound guard must reach arithmetic legalization.
    let mut compound = KernelBuilder::new("compound_guard");
    let input = compound.buffer("inp", S::I64, Access::Read);
    let output = compound.buffer("out", S::I64, Access::Write);
    let x = compound.bind(input.load(expr::lit_u32(0)));
    let cond = Expr::arith(
        ArithOp::And,
        Expr::compare(CompareOp::Ge, x.clone(), expr::lit_int(S::I64, 0)),
        Expr::compare(CompareOp::Le, x.clone(), expr::lit_int(S::I64, 255)),
    );
    compound.push(Stmt::If {
        cond,
        then_block: vec![Stmt::Store {
            target: output.at(expr::lit_u32(0)),
            value: Expr::arith(ArithOp::Mul, x, expr::lit_int(S::I64, 16)),
            width: crate::types::AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: crate::AlignFact::Element,
        }],
        else_block: vec![],
    });
    let mut program = ProgramBuilder::new("compound_guard", &target, KernelTier::Default);
    program.stage(
        compound.finish(),
        Launch::linear(Size::lit(64), Size::lit(1)),
    );
    let legal = legalize(&program.build(), &target).expect("legalizes compound guard");
    assert!(
        !has_overflow_check(legal.program()),
        "compound guard should bound multiplication"
    );

    // A checked expression in the guard is materialized to fresh temporaries;
    // the original expression must still be bounded in the guarded arm.
    let mut computed = KernelBuilder::new("computed_guard");
    let x = computed.scalar("x", S::I64);
    let output = computed.buffer("out", S::I64, Access::Write);
    let g = Expr::arith(ArithOp::Add, x, expr::lit_int(S::I64, 1));
    computed.push(Stmt::If {
        cond: Expr::arith(
            ArithOp::And,
            Expr::compare(CompareOp::Ge, g.clone(), expr::lit_int(S::I64, 0)),
            Expr::compare(CompareOp::Le, g.clone(), expr::lit_int(S::I64, 255)),
        ),
        then_block: vec![Stmt::Store {
            target: output.at(expr::lit_u32(0)),
            value: Expr::arith(ArithOp::Mul, g, expr::lit_int(S::I64, 16)),
            width: crate::types::AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: crate::AlignFact::Element,
        }],
        else_block: vec![],
    });
    let mut program = ProgramBuilder::new("computed_guard", &target, KernelTier::Default);
    program.stage(
        computed.finish(),
        Launch::linear(Size::lit(64), Size::lit(1)),
    );
    let legal = legalize(&program.build(), &target).unwrap();
    let body = &legal.program().stages[0].kernel().unwrap().body;
    let guarded = body
        .iter()
        .rev()
        .find_map(|s| match s {
            Stmt::If { then_block, .. }
                if then_block.iter().any(|s| matches!(s, Stmt::Store { .. })) =>
            {
                Some(then_block)
            }
            _ => None,
        })
        .unwrap();
    assert!(
        !guarded.iter().any(|s| matches!(
            s,
            Stmt::If {
                cond: Expr::Overflows { .. },
                ..
            }
        )),
        "{guarded:#?}"
    );

    // A faulting range guard dominates the following i64 addition.
    let mut guarded = KernelBuilder::new("range_guard");
    let input = guarded.buffer("inp", S::I64, Access::Read);
    let output = guarded.buffer("out", S::I64, Access::Write);
    let y = guarded.bind(input.load(expr::lit_u32(0)));
    for (op, limit) in [(CompareOp::Lt, 0), (CompareOp::Gt, 64)] {
        guarded.push(Stmt::If {
            cond: Expr::compare(op, y.clone(), expr::lit_int(S::I64, limit)),
            then_block: vec![arithmetic_fault()],
            else_block: vec![],
        });
    }
    guarded.store(
        output.at(expr::lit_u32(0)),
        Expr::arith(ArithOp::Add, y.clone(), y),
    );
    let mut guarded_program = ProgramBuilder::new("range_guard", &target, KernelTier::Default);
    guarded_program.stage(
        guarded.finish(),
        Launch::linear(Size::lit(64), Size::lit(1)),
    );
    let guarded_legal = legalize(&guarded_program.build(), &target).expect("legalizes guarded add");
    assert!(!has_overflow_check(guarded_legal.program()));
    let mut has_add = false;
    crate::walk::for_each_stmt(
        &guarded_legal.program().stages[0].kernel().unwrap().body,
        &mut |stmt| {
            if matches!(
                stmt,
                Stmt::Store {
                    value: Expr::Arith(ArithOp::Add, ..),
                    ..
                }
            ) {
                has_add = true;
            }
        },
    );
    assert!(has_add);
    check_legal(guarded_legal.program()).expect("guarded program remains legal");

    // Non-dominating guard: an overflow check outside the guard must stay.
    let mut k2 = KernelBuilder::new("unguarded");
    let inp = k2.buffer("inp", S::I64, Access::Read);
    let out2 = k2.buffer("out", S::I64, Access::Write);
    let x = k2.bind(inp.load(expr::lit_u32(0)));
    // Non-dominating guard in a sibling branch must not elide the later add.
    k2.push(Stmt::If {
        cond: Expr::compare(CompareOp::Lt, x.clone(), expr::lit_int(S::I64, 10)),
        then_block: vec![Stmt::Store {
            target: out2.at(expr::lit_u32(0)),
            value: x.clone(),
            width: crate::types::AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: crate::AlignFact::Element,
        }],
        else_block: vec![],
    });
    k2.store(
        out2.at(expr::lit_u32(1)),
        Expr::arith(ArithOp::Add, x, expr::lit_int(S::I64, 1)),
    );
    let mut pb2 = ProgramBuilder::new("unguarded", &target, KernelTier::Default);
    pb2.stage(k2.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let legal2 = legalize(&pb2.build(), &target).expect("legalizes unguarded op");
    assert!(
        has_overflow_check(legal2.program()),
        "arithmetic after a non-dominating guard must retain its overflow check"
    );
}

#[test]
fn legalize_division_fault_only_when_min_and_minus_one_are_possible() {
    use crate::KernelTier;
    use crate::build::{KernelBuilder, ProgramBuilder, expr};
    use crate::param::Access;
    use crate::program::Launch;
    use crate::size::Size;
    use crate::target::Target;

    for (guarded, divisor, expected) in [(false, 4, false), (false, -1, true), (true, -1, false)] {
        let target = Target::metal();
        let mut k = KernelBuilder::new("division");
        let input = k.buffer("input", S::I64, Access::Read);
        let output = k.buffer("output", S::I64, Access::Write);
        let x = k.bind(input.load(expr::lit_u32(0)));
        if guarded {
            k.push(Stmt::If {
                cond: Expr::compare(CompareOp::Lt, x.clone(), expr::lit_int(S::I64, 0)),
                then_block: vec![arithmetic_fault()],
                else_block: vec![],
            });
        }
        k.store(
            output.at(expr::lit_u32(0)),
            Expr::arith(ArithOp::Div, x, expr::lit_int(S::I64, divisor)),
        );
        let mut pb = ProgramBuilder::new("division", &target, KernelTier::Default);
        pb.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
        let legal = legalize(&pb.build(), &target).unwrap();
        let mut found = false;
        crate::walk::for_each_stmt(
            &legal.program().stages[0].kernel().unwrap().body,
            &mut |stmt| {
                if matches!(
                    stmt,
                    Stmt::If {
                        cond: Expr::Arith(ArithOp::And, ..),
                        ..
                    }
                ) {
                    found = true;
                }
            },
        );
        assert_eq!(found, expected, "guarded={guarded}, divisor={divisor}");
        check_legal(legal.program()).unwrap();
    }
}

#[test]
fn legalize_lowers_scaled_residual_epilogue_operands_with_var_scale() {
    use crate::FragEpilogue;
    use crate::KernelTier;
    use crate::build::{KernelBuilder, ProgramBuilder, expr};
    use crate::fragment::{FragShape, FragmentSpec};
    use crate::ir::Rounding;
    use crate::param::Access;
    use crate::program::Launch;
    use crate::size::Size;
    use crate::target::Target;

    let target = Target::metal();
    let spec = FragmentSpec {
        elem: S::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    let mut k = KernelBuilder::new("epilogue_scale");
    let out = k.buffer("out", S::F32, Access::Write);
    let residual = k.buffer("residual", S::F32, Access::ReadWrite);
    let scale = k.var(S::F32, expr::lit_f32(0.5));
    let idx = k.scalar("idx", S::I64);
    let acc = k.frag_fill(spec, expr::lit_f32(0.0));
    k.frag_store_epilogue(
        acc,
        out.at(expr::lit_u32(0)),
        expr::lit_u32(8),
        FragEpilogue::ScaledResidual {
            residual: residual.at(Expr::Convert {
                value: Box::new(idx),
                to: S::U32,
                policy: StorePolicy::Saturating,
                rounding: Rounding::NearestEven,
            }),
            scale: scale.get(),
        },
    );
    let mut pb = ProgramBuilder::new("epilogue_scale", &target, KernelTier::Default);
    pb.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let legal = legalize(&pb.build(), &target).expect("legalizes scaled-residual epilogue");
    let body = &legal.program().stages[0].kernel().unwrap().body;
    let store = body
        .iter()
        .find_map(|stmt| match stmt {
            Stmt::FragStore {
                epilogue: Some(FragEpilogue::ScaledResidual { residual, scale }),
                ..
            } => Some((residual, scale)),
            _ => None,
        })
        .expect("scaled-residual FragStore");
    assert!(
        matches!(store.1, Expr::Var(_)),
        "Var scale must survive legalization: {store:?}"
    );
    assert!(
        matches!(
            store.0.index(),
            Expr::Convert {
                to: S::U32,
                policy: StorePolicy::Plain,
                ..
            }
        ),
        "residual place index must be lowered (saturating → plain): {:#?}",
        store.0
    );
    check_legal(legal.program()).expect("legal program");
}

#[test]
fn legalize_fold_proves_select_coordinate_u64_product_without_overflow_checks() {
    use crate::build::{KernelBuilder, ProgramBuilder, expr};
    use crate::param::Access;
    use crate::program::Launch;
    use crate::size::Size;
    use crate::target::Target;
    use crate::{FoldOp, FoldOrder, FoldScope, KernelTier};

    let target = Target::metal();
    let mut k = KernelBuilder::new("virtual_select_product");
    let out = k.buffer("out", S::U64, Access::Write);
    let total = k.fold(
        FoldOp::Sum,
        S::U64,
        FoldScope::Workgroup,
        FoldOrder::defined(32),
        Size::lit(32),
        |j| {
            let ordinal = expr::convert(j, S::U64);
            let edge = expr::select(
                expr::eq(
                    expr::div(ordinal.clone(), expr::lit_u64(3)),
                    expr::lit_u64(0),
                ),
                expr::lit_u64(2),
                expr::select(
                    expr::eq(
                        expr::div(ordinal.clone(), expr::lit_u64(3)),
                        expr::lit_u64(1),
                    ),
                    expr::lit_u64(4),
                    expr::lit_u64(8),
                ),
            );
            let channels = expr::select(
                expr::eq(
                    expr::rem(ordinal.clone(), expr::lit_u64(3)),
                    expr::lit_u64(0),
                ),
                expr::lit_u64(1),
                expr::select(
                    expr::eq(expr::rem(ordinal, expr::lit_u64(3)), expr::lit_u64(1)),
                    expr::lit_u64(3),
                    expr::lit_u64(4),
                ),
            );
            expr::mul(expr::mul(edge.clone(), edge), channels)
        },
    );
    k.if_then(expr::eq(expr::thread_x(), expr::lit_u32(0)), |k| {
        k.store(out.at(expr::lit_u32(0)), total);
    });
    let mut pb = ProgramBuilder::new("virtual_select_product", &target, KernelTier::Default);
    pb.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let legal = legalize(&pb.build(), &target)
        .expect("select-bounded u64 product in fold element must legalize without overflow checks");
    check_legal(legal.program()).expect("legalized fold program must validate");
}
