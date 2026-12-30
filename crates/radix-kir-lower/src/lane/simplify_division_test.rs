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

fn const_division_program(op: ArithOp, divisor: i128) -> radix_kir::Program {
    let target = Target::metal();
    let mut k = KernelBuilder::new("const_division");
    let x = k.scalar("x", ScalarType::I64);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    k.store(
        out.at(expr::lit_u32(0)),
        Expr::arith(op, x, expr::lit_int(ScalarType::I64, divisor)),
    );
    let mut kernel = k.finish();
    kernel.body = simplify(kernel.body, &kernel.params, None);
    let mut p = ProgramBuilder::new("const_division", &target, KernelTier::Default);
    p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

fn stored_expr(program: &radix_kir::Program) -> &Expr {
    program.stages[0]
        .kernel()
        .unwrap()
        .body
        .iter()
        .find_map(|stmt| match stmt {
            Stmt::Store { value, .. } => Some(value),
            _ => None,
        })
        .expect("kernel stores result")
}

#[test]
fn signed_i64_rem_power_of_two_reduces_to_bitand() {
    for divisor in [1_i64, 2, 1_i64 << 49, 1_i64 << 62] {
        let program = const_division_program(ArithOp::Rem, i128::from(divisor));
        let value = stored_expr(&program);
        if divisor == 1 {
            // Pure scalar `x % 1` folds directly to `0`; see
            // `signed_i64_rem_by_one_preserves_dividend_fault` for faulting
            // dividends, which lower to `BitAnd(dividend, 0)`.
            assert!(
                matches!(
                    value,
                    Expr::Const(Constant::Int {
                        ty: ScalarType::I64,
                        value: 0,
                    })
                ),
                "divisor 1: expected Const(I64, 0), got {value:#?}"
            );
        } else {
            assert!(
                matches!(
                    value,
                    Expr::Arith(
                        ArithOp::BitAnd,
                        lhs,
                        rhs,
                    ) if matches!(lhs.as_ref(), Expr::ScalarOf(name) if name == "x")
                        && matches!(
                            rhs.as_ref(),
                            Expr::Const(Constant::Int {
                                ty: ScalarType::I64,
                                value,
                            }) if *value == i128::from(divisor - 1)
                        )
                ),
                "divisor {divisor}: expected BitAnd(x, {}), got {value:#?}",
                divisor - 1
            );
        }

        let mut dividends = vec![i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX];
        for candidate in [
            i128::from(-divisor) - 1,
            i128::from(-divisor),
            i128::from(-divisor) + 1,
            i128::from(divisor) - 1,
            i128::from(divisor),
            i128::from(divisor) + 1,
        ] {
            if let Ok(x) = i64::try_from(candidate) {
                dividends.push(x);
            }
        }
        for x in dividends {
            let mut mem = Memory::new()
                .with_scalar("x", Value::Int(i128::from(x)))
                .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1));
            let execution = radix_kir_oracle::run(&program, &mut mem).unwrap();
            assert!(
                execution.fault.is_none(),
                "divisor {divisor}, x {x}: {:?}",
                execution.fault
            );
            assert_eq!(
                mem.buffer("out").unwrap().read(0).unwrap(),
                Value::Int(i128::from(x.rem_euclid(divisor))),
                "divisor {divisor}, x {x}"
            );
        }
    }
}

#[test]
fn signed_i64_rem_by_one_preserves_dividend_fault() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("rem_one_fault");
    let src = k.buffer("src", ScalarType::I64, Access::Read);
    let idx = k.scalar("idx", ScalarType::U32);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let loaded = src.load(idx);
    k.store(
        out.at(expr::lit_u32(0)),
        Expr::arith(ArithOp::Rem, loaded, expr::lit_int(ScalarType::I64, 1)),
    );
    let mut kernel = k.finish();
    kernel.body = simplify(kernel.body, &kernel.params, None);
    let mut p = ProgramBuilder::new("rem_one_fault", &target, KernelTier::Default);
    p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
    let program = p.build();
    let value = stored_expr(&program);
    assert!(
        matches!(
            value,
            Expr::Arith(
                ArithOp::BitAnd,
                lhs,
                rhs,
            ) if matches!(lhs.as_ref(), Expr::Load { .. })
                && matches!(
                    rhs.as_ref(),
                    Expr::Const(Constant::Int {
                        ty: ScalarType::I64,
                        value: 0,
                    })
                )
        ),
        "expected BitAnd(load, 0), got {value:#?}"
    );

    let mut ok_mem = Memory::new()
        .with_buffer(
            "src",
            Buffer::from_bytes(ScalarType::I64, (-1_i64).to_le_bytes().to_vec()),
        )
        .with_scalar("idx", Value::Int(0))
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1));
    let ok_exec = radix_kir_oracle::run(&program, &mut ok_mem).unwrap();
    assert!(ok_exec.fault.is_none());
    assert_eq!(
        ok_mem.buffer("out").unwrap().read(0).unwrap(),
        Value::Int(0)
    );

    let mut fault_mem = Memory::new()
        .with_buffer(
            "src",
            Buffer::from_bytes(ScalarType::I64, (-1_i64).to_le_bytes().to_vec()),
        )
        .with_scalar("idx", Value::Int(1))
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 1));
    let fault_exec = radix_kir_oracle::run(&program, &mut fault_mem);
    assert!(
        matches!(
            fault_exec,
            Err(radix_kir_oracle::OracleError::OutOfBounds {
                ref buffer,
                index: 1,
                len: 1,
            }) if buffer == "src"
        ),
        "expected out-of-bounds load error to be preserved, got {fault_exec:?}"
    );
}

#[test]
fn signed_i64_rem_non_power_and_controls_stay_unmasked() {
    for divisor in [
        3_i128,
        (1_i128 << 49) + 1,
        0,
        -2,
        -(1_i128 << 49),
        i128::from(i64::MIN),
    ] {
        let program = const_division_program(ArithOp::Rem, divisor);
        let value = stored_expr(&program);
        assert!(
            matches!(value, Expr::Arith(ArithOp::Rem, _, _)),
            "divisor {divisor}: expected Rem to stay, got {value:#?}"
        );
    }

    let div_program = const_division_program(ArithOp::Div, 1_i128 << 49);
    let div_value = stored_expr(&div_program);
    assert!(
        matches!(div_value, Expr::Arith(ArithOp::Div, _, _)),
        "expected Div to stay, got {div_value:#?}"
    );

    let dynamic_program = division_program(ScalarType::I64, ArithOp::Rem, false);
    let dynamic_value = stored_expr(&dynamic_program);
    assert!(
        matches!(dynamic_value, Expr::Arith(ArithOp::Rem, _, _)),
        "expected dynamic Rem to stay, got {dynamic_value:#?}"
    );
}
