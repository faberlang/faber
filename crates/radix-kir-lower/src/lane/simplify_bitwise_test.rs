use super::simplify;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::{ArithOp, CompareOp, Expr, FaultRecord, Stmt};
use radix_kir::param::Access;
use radix_kir::{FAULT_FATAL_ARITHMETIC, KernelTier, Launch, ScalarType, Size, Target};

#[test]
fn bitwise_ranges_prune_u32_faults_before_metal_emission() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("bits");
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let x = k.bind(expr::convert(a.load(expr::lit_u32(0)), ScalarType::I64));
    let y = k.bind(expr::convert(b.load(expr::lit_u32(0)), ScalarType::I64));
    let mask = expr::lit_int(ScalarType::I64, 0x8fff8fff);
    let salt = expr::lit_int(ScalarType::I64, 0x3b603b60);
    let values = [
        Expr::arith(ArithOp::BitOr, x.clone(), y.clone()),
        Expr::arith(ArithOp::BitXor, x.clone(), y.clone()),
        Expr::arith(ArithOp::Shr, x.clone(), y.clone()),
        Expr::arith(ArithOp::BitXor, Expr::arith(ArithOp::BitAnd, x, mask), salt),
    ];
    for (i, value) in values.into_iter().enumerate() {
        let value = k.bind(value);
        let int = |v| expr::lit_int(ScalarType::I64, v);
        let check = Expr::arith(
            ArithOp::Or,
            Expr::compare(CompareOp::Lt, value.clone(), int(0)),
            Expr::compare(CompareOp::Gt, value.clone(), int(u32::MAX.into())),
        );
        k.push(Stmt::If {
            cond: check,
            then_block: vec![Stmt::Fault(FaultRecord {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
            else_block: vec![],
        });
        k.store(
            out.at(expr::lit_u32(i as u32)),
            expr::convert(value, ScalarType::U32),
        );
    }
    let mut kernel = k.finish();
    kernel.body = simplify(kernel.body, &kernel.params, None);
    let mut p = ProgramBuilder::new("bits", &target, KernelTier::Default);
    p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
    let program = p.build();
    radix_kir::validate(&program, &target).unwrap();
    let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
    assert!(
        body.contains("BitOr") && body.contains("BitXor") && body.contains("Shr"),
        "{body}"
    );
    assert!(!body.contains("Fault("), "{body}");
}

#[test]
fn signed_bitwise_results_keep_u32_fault_guards() {
    let mut k = KernelBuilder::new("signed_bits");
    let x = k.scalar("x", ScalarType::I64);
    let y = k.scalar("y", ScalarType::I64);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    for (i, op) in [ArithOp::BitOr, ArithOp::BitXor, ArithOp::Shr]
        .into_iter()
        .enumerate()
    {
        let value = k.bind(Expr::arith(op, x.clone(), y.clone()));
        let int = |v| expr::lit_int(ScalarType::I64, v);
        let check = Expr::arith(
            ArithOp::Or,
            Expr::compare(CompareOp::Lt, value.clone(), int(0)),
            Expr::compare(CompareOp::Gt, value.clone(), int(u32::MAX.into())),
        );
        k.push(Stmt::If {
            cond: check,
            then_block: vec![Stmt::Fault(FaultRecord {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
            else_block: vec![],
        });
        k.store(
            out.at(expr::lit_u32(i as u32)),
            expr::convert(value, ScalarType::U32),
        );
    }
    let kernel = k.finish();
    let body = simplify(kernel.body, &kernel.params, None);
    assert_eq!(
        body.iter()
            .filter(|stmt| matches!(stmt, Stmt::If { .. }))
            .count(),
        3,
        "{body:#?}"
    );
}

#[test]
fn masked_recovery_select_is_elided_only_when_proven() {
    let mut k = KernelBuilder::new("masked_recovery");
    let x = k.scalar("x", ScalarType::I64);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let int = |v| expr::lit_int(ScalarType::I64, v);
    for (i, value) in [Expr::arith(ArithOp::BitAnd, x.clone(), int(15)), x]
        .into_iter()
        .enumerate()
    {
        let outside = Expr::arith(
            ArithOp::Or,
            Expr::compare(CompareOp::Lt, value.clone(), int(i32::MIN.into())),
            Expr::compare(CompareOp::Gt, value.clone(), int(i32::MAX.into())),
        );
        k.store(
            out.at(expr::lit_u32(i as u32)),
            expr::select(outside, int(0), value),
        );
    }
    let kernel = k.finish();
    let body = simplify(kernel.body, &kernel.params, None);
    let stores: Vec<_> = body
        .iter()
        .filter_map(|s| match s {
            Stmt::Store { value, .. } => Some(value),
            _ => None,
        })
        .collect();
    assert_eq!(stores.len(), 2);
    assert!(
        matches!(stores[0], Expr::Arith(ArithOp::BitAnd, ..)),
        "{body:#?}"
    );
    assert!(matches!(stores[1], Expr::Select { .. }), "{body:#?}");
}

#[test]
fn masked_recovery_reaches_metal_and_ptx_without_bounds_select() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        for masked in [true, false] {
            let mut k = KernelBuilder::new("recovery");
            let input = k.buffer("input", ScalarType::I64, Access::Read);
            let out = k.buffer("out", ScalarType::I32, Access::Write);
            let x = k.bind(input.load(expr::lit_u32(0)));
            let value = if masked {
                Expr::arith(ArithOp::BitAnd, x, expr::lit_int(ScalarType::I64, 15))
            } else {
                x
            };
            let int = |v| expr::lit_int(ScalarType::I64, v);
            let outside = Expr::arith(
                ArithOp::Or,
                Expr::compare(CompareOp::Lt, value.clone(), int(i32::MIN.into())),
                Expr::compare(CompareOp::Gt, value.clone(), int(i32::MAX.into())),
            );
            let chosen = expr::select(outside, int(0), value);
            k.store(
                out.at(expr::lit_u32(0)),
                expr::convert(chosen, ScalarType::I32),
            );
            let mut kernel = k.finish();
            kernel.body = simplify(kernel.body, &kernel.params, None);
            assert_eq!(
                format!("{:?}", kernel.body).contains("Select {"),
                !masked,
                "{:#?}",
                kernel.body
            );
            let mut p = ProgramBuilder::new("recovery", &target, KernelTier::Unsafe);
            p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
            let p = p.build();
            radix_kir::validate(&p, &target).unwrap();
        }
    }
}

#[test]
fn computed_compound_guard_reaches_both_backends() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        for bounded in [true, false] {
            let mut k = KernelBuilder::new("guarded");
            let input = k.buffer("input", ScalarType::I64, Access::Read);
            let out = k.buffer("out", ScalarType::I64, Access::Write);
            let int = |v| expr::lit_int(ScalarType::I64, v);
            let g = k.bind(input.load(expr::lit_u32(0)));
            let cond = if bounded {
                Expr::arith(
                    ArithOp::And,
                    Expr::compare(CompareOp::Ge, g.clone(), int(0)),
                    Expr::compare(CompareOp::Le, g.clone(), int(255)),
                )
            } else {
                Expr::compare(CompareOp::Ge, g.clone(), int(0))
            };
            k.push(Stmt::If {
                cond,
                then_block: vec![Stmt::Store {
                    target: out.at(expr::lit_u32(0)),
                    value: Expr::arith(ArithOp::Mul, g, int(16)),
                    width: radix_kir::types::AccessWidth::W1,
                    policy: radix_kir::ir::StorePolicy::Trapping,
                    align: radix_kir::AlignFact::Element,
                }],
                else_block: vec![],
            });
            let mut p = ProgramBuilder::new("guarded", &target, KernelTier::Unsafe);
            p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
            let p = p.build();
            radix_kir::validate(&p, &target).unwrap();
            let dump = radix_kir::dump::dump(&p);
            assert_eq!(dump.contains("<="), bounded, "{dump}");
        }
    }
}

#[test]
fn u32_recovery_checks_only_survive_without_mask_proof() {
    use radix_kir_oracle::{Buffer, Memory, Value};
    for masked in [true, false] {
        let target = Target::nvptx_sm80();
        let mut k = KernelBuilder::new("u32_recovery");
        let input = k.scalar("input", ScalarType::I64);
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let value = if masked {
            Expr::arith(ArithOp::BitAnd, input, expr::lit_int(ScalarType::I64, 15))
        } else {
            input
        };
        let int = |v| expr::lit_int(ScalarType::I64, v);
        let outside = Expr::arith(
            ArithOp::Or,
            Expr::compare(CompareOp::Lt, value.clone(), int(0)),
            Expr::compare(CompareOp::Gt, value.clone(), int(u32::MAX.into())),
        );
        k.store(
            out.at(expr::lit_u32(0)),
            expr::convert(expr::select(outside, int(0), value), ScalarType::U32),
        );
        let mut kernel = k.finish();
        kernel.body = simplify(kernel.body, &kernel.params, None);
        assert_eq!(
            format!("{:?}", kernel.body).contains("Select {"),
            !masked,
            "{:#?}",
            kernel.body
        );
        let mut p = ProgramBuilder::new("u32_recovery", &target, KernelTier::Unsafe);
        p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
        let program = p.build();
        radix_kir::validate(&program, &target).unwrap();
        for input in [-1, 7, i128::from(u32::MAX), i128::from(u32::MAX) + 1] {
            let mut memory = Memory::new()
                .with_scalar("input", Value::Int(input))
                .with_buffer("out", Buffer::zeroed(ScalarType::U32, 1));
            let execution = radix_kir_oracle::run(&program, &mut memory).unwrap();
            assert!(execution.fault.is_none());
            let expected = if masked {
                input & 15
            } else if (0..=i128::from(u32::MAX)).contains(&input) {
                input
            } else {
                0
            };
            assert_eq!(
                memory.buffer("out").unwrap().read(0).unwrap(),
                Value::Int(expected)
            );
        }
    }
}

#[test]
fn loop_index_overflow_guard_requires_a_bound() {
    use radix_kir_oracle::{Buffer, Memory, Value};
    for bounded in [true, false] {
        let target = Target::nvptx_sm80();
        let mut k = KernelBuilder::new("index_guard");
        let raw = expr::convert(k.scalar("raw", ScalarType::I32), ScalarType::I64);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let base = if bounded {
            Expr::arith(ArithOp::BitAnd, raw, expr::lit_int(ScalarType::I64, 127))
        } else {
            raw
        };
        k.for_range(
            expr::lit_int(ScalarType::I64, 0),
            expr::lit_int(ScalarType::I64, 4),
            Size::lit(1),
            |k, i| {
                let sum = Expr::arith(ArithOp::Add, base, i);
                let int = |v| expr::lit_int(ScalarType::I64, v);
                let outside = Expr::arith(
                    ArithOp::Or,
                    Expr::compare(CompareOp::Lt, sum.clone(), int(i32::MIN.into())),
                    Expr::compare(CompareOp::Gt, sum.clone(), int(i32::MAX.into())),
                );
                k.if_then(outside, |k| {
                    k.fault(radix_kir::FAULT_FATAL_ARITHMETIC, None)
                });
                k.store(out.at(expr::lit_u32(0)), sum);
            },
        );
        let mut kernel = k.finish();
        kernel.body = simplify(kernel.body, &kernel.params, None);
        assert_eq!(
            format!("{:?}", kernel.body).contains("Fault("),
            !bounded,
            "{:#?}",
            kernel.body
        );
        let mut p = ProgramBuilder::new("index_guard", &target, KernelTier::Unsafe);
        p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
        let program = p.build();
        radix_kir::validate(&program, &target).unwrap();
        for raw in [0, i32::MAX as i128] {
            let mut memory = Memory::new()
                .with_scalar("raw", Value::Int(raw))
                .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1));
            let execution = radix_kir_oracle::run(&program, &mut memory).unwrap();
            assert_eq!(
                execution.fault.is_some(),
                !bounded && raw == i32::MAX as i128
            );
        }
    }
}
