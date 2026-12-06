use super::simplify;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::{ArithOp, CompareOp, Expr, FaultRecord, Stmt};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{FAULT_FATAL_ARITHMETIC, KernelTier, Launch, ScalarType, Size, Target};
use radix_kir_msl::kir::MetalPrinter;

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
    let printed = MetalPrinter.print(&p.build(), &target).unwrap();
    let source = printed.artifact.text().unwrap();
    assert!(
        source.contains(" | ") && source.contains(" ^ ") && source.contains(" >> "),
        "{source}"
    );
    assert!(!source.contains("kir_fault_write("), "{source}");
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
    use radix_kir_ptx::PtxPrinter;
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
            let mut p = ProgramBuilder::new("recovery", &target, KernelTier::Unsafe);
            p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
            let p = p.build();
            let text = if target == Target::metal() {
                MetalPrinter
                    .print(&p, &target)
                    .unwrap()
                    .artifact
                    .text()
                    .unwrap()
                    .to_owned()
            } else {
                PtxPrinter::nvptx()
                    .print(&p, &target)
                    .unwrap()
                    .artifact
                    .text()
                    .unwrap()
                    .to_owned()
            };
            let check = if target == Target::metal() {
                "2147483647"
            } else {
                "setp.gt.s64"
            };
            assert_eq!(text.contains(check), !masked, "{text}");
        }
    }
}

#[test]
fn computed_compound_guard_reaches_both_backends() {
    use radix_kir_ptx::PtxPrinter;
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
            let text = if target == Target::metal() {
                MetalPrinter
                    .print(&p, &target)
                    .unwrap()
                    .artifact
                    .text()
                    .unwrap()
                    .to_owned()
            } else {
                PtxPrinter::nvptx()
                    .print(&p, &target)
                    .unwrap()
                    .artifact
                    .text()
                    .unwrap()
                    .to_owned()
            };
            if target == Target::nvptx_sm80() {
                assert_eq!(text.contains("mul.hi.s64"), !bounded, "{text}");
            } else {
                assert_eq!(text.contains("if (kir_mul_overflows("), !bounded, "{text}");
            }
        }
    }
}

#[test]
fn ptx_keeps_check_after_guarded_variable_changes() {
    use radix_kir_ptx::PtxPrinter;
    let target = Target::nvptx_sm80();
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
                width: radix_kir::types::AccessWidth::W1,
                policy: radix_kir::ir::StorePolicy::Trapping,
                align: radix_kir::AlignFact::Element,
            },
        ],
        else_block: vec![],
    });
    let mut p = ProgramBuilder::new("mutated_guard", &target, KernelTier::Unsafe);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .unwrap()
        .artifact
        .text()
        .unwrap()
        .to_owned();
    assert!(text.contains("mul.hi.s64"), "{text}");
}
