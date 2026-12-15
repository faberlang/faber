use crate::Size;
use crate::build::KernelBuilder;
use crate::build::expr::{add, convert_with, lit_int, neg, or, select, sub, wrap_add};
use crate::ir::{CompareOp, Expr, Stmt, StorePolicy, VarId};
use crate::types::{ScalarType, Type};

fn finish(build: impl FnOnce(&mut KernelBuilder)) -> crate::program::Kernel {
    let mut kernel = KernelBuilder::new("narrow");
    build(&mut kernel);
    let mut kernel = kernel.finish();
    crate::narrow::narrow_proven(&mut kernel);
    kernel
}

fn var_ty(kernel: &crate::program::Kernel, id: VarId) -> Option<ScalarType> {
    fn find(block: &[Stmt], id: VarId) -> Option<ScalarType> {
        for stmt in block {
            match stmt {
                Stmt::Var {
                    var,
                    ty: Type::Scalar(ty),
                } if *var == id => return Some(*ty),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if let Some(ty) = find(then_block, id).or_else(|| find(else_block, id)) {
                        return Some(ty);
                    }
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => {
                    if let Some(ty) = find(body, id) {
                        return Some(ty);
                    }
                }
                _ => {}
            }
        }
        None
    }
    find(&kernel.body, id)
}

fn has_fault(kernel: &crate::program::Kernel) -> bool {
    fn find(block: &[Stmt]) -> bool {
        block.iter().any(|stmt| match stmt {
            Stmt::Fault(_) => true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => find(then_block) || find(else_block),
            Stmt::For { body, .. } | Stmt::Loop { body } => find(body),
            _ => false,
        })
    }
    find(&kernel.body)
}

fn i64(value: i128) -> Expr {
    lit_int(ScalarType::I64, value)
}

#[test]
fn every_proven_definition_narrows_the_local() {
    let kernel = finish(|kernel| {
        let local = kernel.var(ScalarType::I64, i64(1));
        kernel.assign(local, i64(2));
        kernel.assign(local, add(local.get(), i64(3)));
    });
    let Stmt::Var { var, .. } = &kernel.body[0] else {
        panic!("missing local");
    };
    assert_eq!(var_ty(&kernel, *var), Some(ScalarType::U32));
}

#[test]
fn bounds_negatives_and_u32_max_narrow_when_every_value_fits() {
    let kernel = finish(|kernel| {
        let low = kernel.var(ScalarType::I64, i64(i32::MIN as i128));
        let high = kernel.var(ScalarType::I64, i64(i32::MAX as i128));
        let negative = kernel.var(ScalarType::I64, i64(-4));
        let top = kernel.var(ScalarType::I64, i64(u32::MAX as i128));
        let _ = (low, high, negative, top);
    });
    let types: Vec<_> = kernel
        .body
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Var {
                ty: Type::Scalar(ty),
                ..
            } => Some(*ty),
            _ => None,
        })
        .collect();
    assert_eq!(
        types,
        vec![
            ScalarType::I32,
            ScalarType::U32,
            ScalarType::I32,
            ScalarType::U32,
        ]
    );
}

#[test]
fn a_loop_carried_counter_without_a_closed_proof_stays_i64() {
    let kernel = finish(|kernel| {
        let local = kernel.var(ScalarType::I64, i64(0));
        kernel.for_range(i64(0), i64(8), Size::lit(1), |body, _index| {
            body.assign(local, add(local.get(), i64(1)));
        });
    });
    let Stmt::Var { var, .. } = &kernel.body[0] else {
        panic!("missing local");
    };
    assert_eq!(var_ty(&kernel, *var), Some(ScalarType::I64));
}

#[test]
fn a_select_with_an_unproven_arm_stays_i64() {
    let kernel = finish(|kernel| {
        let wide = kernel.scalar("wide", ScalarType::I64);
        let local = kernel.var(ScalarType::I64, i64(1));
        kernel.assign(
            local,
            select(
                Expr::compare(CompareOp::Eq, wide.clone(), i64(0)),
                i64(2),
                wide,
            ),
        );
    });
    let Stmt::Var { var, .. } = &kernel.body[0] else {
        panic!("missing local");
    };
    assert_eq!(var_ty(&kernel, *var), Some(ScalarType::I64));
}

#[test]
fn a_wrapped_value_is_not_treated_as_exact_and_stays_i64() {
    // wrap_add(i64::MAX, 1) is i64::MIN (modulo-word), so subtracting
    // i64::MAX from it is -1, not the exact 1 a plain add would give.
    // Treating the wrap as exact could narrow the local to u32.
    let kernel = finish(|kernel| {
        let _local = kernel.var(
            ScalarType::I64,
            sub(
                wrap_add(i64(i64::MAX as i128), i64(1)),
                i64(i64::MAX as i128),
            ),
        );
    });
    let Stmt::Var { var, .. } = &kernel.body[0] else {
        panic!("missing local");
    };
    assert_eq!(var_ty(&kernel, *var), Some(ScalarType::I64));
}

#[test]
fn a_wrapping_convert_is_not_treated_as_exact_and_stays_i64() {
    // A wrapping convert to i32 reduces modulo 2^32; intersecting the
    // exact source interval with the target range would claim the
    // converted value is the source value whenever the source fits.
    let kernel = finish(|kernel| {
        let local = kernel.var(
            ScalarType::I64,
            convert_with(
                i64(5),
                ScalarType::I32,
                StorePolicy::Wrapping,
                crate::ir::Rounding::NearestEven,
            ),
        );
        kernel.assign(local, sub(local.get(), i64(5)));
    });
    let Stmt::Var { var, .. } = &kernel.body[0] else {
        panic!("missing local");
    };
    assert_eq!(var_ty(&kernel, *var), Some(ScalarType::I64));
}

#[test]
fn negating_a_dynamic_select_of_one_and_two_narrows_to_i32() {
    // Select interval is [1, 2]. Negation is [-2, -1], which fits i32.
    let kernel = finish(|kernel| {
        let flag = kernel.scalar("flag", ScalarType::Bool);
        let _local = kernel.var(ScalarType::I64, neg(select(flag, i64(1), i64(2))));
    });
    let Stmt::Var { var, .. } = &kernel.body[0] else {
        panic!("missing local");
    };
    assert_eq!(var_ty(&kernel, *var), Some(ScalarType::I32));
}

#[test]
fn neg_interval_keeps_mathematical_order() {
    assert_eq!(
        super::neg_interval((Some(-3), Some(5))),
        (Some(-5), Some(3))
    );
    assert_eq!(
        super::neg_interval((Some(7), Some(7))),
        (Some(-7), Some(-7))
    );
    assert_eq!(
        super::neg_interval((Some(i128::MIN), Some(i128::MIN))),
        (None, None)
    );
    assert_eq!(
        super::neg_interval((Some(i128::MIN), Some(0))),
        (None, None)
    );
}

#[test]
fn a_range_guard_implied_by_the_value_disappears() {
    let kernel = finish(|kernel| {
        let local = kernel.var(ScalarType::I64, i64(3));
        kernel.if_then(
            or(
                Expr::compare(CompareOp::Lt, local.get(), i64(i32::MIN as i128)),
                Expr::compare(CompareOp::Gt, local.get(), i64(i32::MAX as i128)),
            ),
            |then| then.fault(1, None),
        );
    });
    assert!(!has_fault(&kernel));
    let Stmt::Var { var, .. } = &kernel.body[0] else {
        panic!("missing local");
    };
    assert_eq!(var_ty(&kernel, *var), Some(ScalarType::U32));
}
