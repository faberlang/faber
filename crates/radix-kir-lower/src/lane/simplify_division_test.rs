//! Division fault pruning and semantics through lane simplification and legalization.

use super::*;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::CompareOp;
use radix_kir::{Access, KernelTier, Launch, Size, Target};
use radix_kir_oracle::{Buffer, FaultKind, Memory, Value};

fn division_program(ty: ScalarType, op: ArithOp, guarded: bool) -> radix_kir::Program {
    let target = Target::metal();
    let mut k = KernelBuilder::new("division_bounds");
    let x = k.scalar("x", ty);
    let y = k.scalar("y", ty);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    if guarded {
        let below = Expr::compare(CompareOp::Lt, y.clone(), expr::lit_int(ty, 1));
        let above = Expr::compare(CompareOp::Gt, y.clone(), expr::lit_int(ty, 4096));
        k.if_then(Expr::arith(ArithOp::Or, below, above), |k| {
            k.fault(11, None)
        });
    }
    k.if_then(
        Expr::compare(CompareOp::Eq, y.clone(), expr::lit_int(ty, 0)),
        |k| k.fault(22, None),
    );
    k.store(out.at(expr::lit_u32(0)), Expr::arith(op, x, y));
    let mut kernel = k.finish();
    kernel.body = simplify(kernel.body, &kernel.params, None);
    let mut p = ProgramBuilder::new("division_bounds", &target, KernelTier::Default);
    p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

#[test]
fn signed_division_asserts_prune_only_dead_zero_faults() {
    for ty in [ScalarType::I32, ScalarType::I64] {
        for op in [ArithOp::Div, ArithOp::Rem] {
            for guarded in [false, true] {
                let program = division_program(ty, op, guarded);
                let body = &program.stages[0].kernel().unwrap().body;
                fn collect_codes(body: &[Stmt], codes: &mut Vec<u32>) {
                    for stmt in body {
                        match stmt {
                            Stmt::Fault(record) => codes.push(record.code),
                            Stmt::If {
                                then_block,
                                else_block,
                                ..
                            } => {
                                collect_codes(then_block, codes);
                                collect_codes(else_block, codes);
                            }
                            _ => {}
                        }
                    }
                }
                let mut codes = Vec::new();
                collect_codes(body, &mut codes);
                assert_eq!(
                    codes,
                    if guarded { vec![11] } else { vec![22] },
                    "{ty:?} {op:?} {body:#?}"
                );
                let min = if ty == ScalarType::I32 {
                    i128::from(i32::MIN)
                } else {
                    i128::from(i64::MIN)
                };
                let max = if ty == ScalarType::I32 {
                    i128::from(i32::MAX)
                } else {
                    i128::from(i64::MAX)
                };
                for (x, y) in [
                    (0, 1),
                    (4096, 4),
                    (-7, 3),
                    (7, -3),
                    (0, 0),
                    (1, 4097),
                    (min, -1),
                    (min, 1),
                    (max, 3),
                ] {
                    let mut mem = Memory::new()
                        .with_scalar("x", Value::Int(x))
                        .with_scalar("y", Value::Int(y))
                        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1));
                    let execution =
                        radix_kir_oracle::run_legalized(&program, &Target::metal(), &mut mem)
                            .unwrap();
                    let expected_fault = if guarded && !(1..=4096).contains(&y) {
                        Some(11)
                    } else if y == 0 {
                        Some(22)
                    } else if ty == ScalarType::I64 && op == ArithOp::Div && x == min && y == -1 {
                        Some(radix_kir::FAULT_FATAL_ARITHMETIC)
                    } else {
                        None
                    };
                    if let Some(code) = expected_fault {
                        assert!(
                            matches!(execution.fault.unwrap().kind, FaultKind::Explicit { code: actual, .. } if actual == code)
                        );
                    } else {
                        assert!(execution.fault.is_none());
                        let q = x.div_euclid(y) - i128::from(y < 0 && x.rem_euclid(y) != 0);
                        let expected = if op == ArithOp::Div { q } else { x - q * y };
                        assert_eq!(
                            mem.buffer("out").unwrap().read(0).unwrap(),
                            Value::Int(expected),
                            "{ty:?} {op:?} {x} {y}"
                        );
                    }
                }
            }
        }
    }
}
