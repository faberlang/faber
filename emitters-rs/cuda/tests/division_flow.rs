//! Flow-sensitive signed division output.

use super::*;
use radix_kir::build::expr;

#[test]
fn asserted_signed_division_uses_unsigned_only_where_dominated() {
    for ty in [ScalarType::I32, ScalarType::I64] {
        let mut k = KernelBuilder::new("asserted_division");
        let x = k.scalar("x", ty);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let below = expr::lt(x.clone(), expr::lit_int(ty, 1));
        let above = radix_kir::Expr::compare(
            radix_kir::ir::CompareOp::Gt,
            x.clone(),
            expr::lit_int(ty, 4096),
        );
        let outside = radix_kir::Expr::arith(radix_kir::ir::ArithOp::Or, below, above);
        k.if_then(outside, |b| b.fault(radix_kir::FAULT_FATAL_BOUNDS, None));
        k.store(
            out.at(lit_int(ScalarType::U32, 0)),
            div(x.clone(), lit_int(ty, 4)),
        );
        k.store(out.at(lit_int(ScalarType::U32, 1)), rem(x, lit_int(ty, 4)));
        let text = print(k).unwrap();
        lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
        assert!(
            text.contains(if ty == ScalarType::I32 {
                "shr.u32"
            } else {
                "shr.u64"
            }),
            "{text}"
        );
        assert!(!text.contains("div.s"), "{text}");
    }
}

#[test]
fn division_facts_do_not_escape_mutation_or_control_flow() {
    for scenario in 0..4 {
        let ty = ScalarType::I64;
        let mut k = KernelBuilder::new("flow_division");
        let x = k.scalar("x", ty);
        let y = k.scalar("y", ty);
        let out = k.buffer("out", ty, Access::Write);
        let local = k.var(ty, x.clone());
        let zero = expr::lit_int(ty, 0);
        let four = expr::lit_int(ty, 4);
        let guard = expr::lt(local.get(), zero.clone());
        if scenario == 1 {
            k.if_then(expr::lt(y.clone(), zero.clone()), |b| {
                b.if_then(guard.clone(), |b| {
                    b.fault(radix_kir::FAULT_FATAL_BOUNDS, None)
                });
            });
        } else {
            k.if_then(guard, |b| b.fault(radix_kir::FAULT_FATAL_BOUNDS, None));
        }
        if scenario == 0 {
            k.assign(local, y.clone());
        }
        if scenario == 2 {
            k.for_range(zero.clone(), four.clone(), Size::lit(1), |b, _| {
                b.store(
                    out.at(expr::lit_u32(0)),
                    expr::div(local.get(), four.clone()),
                );
                b.assign(local, y.clone());
            });
        } else if scenario == 3 {
            k.if_else(
                expr::lt(y.clone(), zero.clone()),
                |b| {
                    b.assign(local, y.clone());
                },
                |b| {
                    b.store(
                        out.at(expr::lit_u32(0)),
                        expr::div(local.get(), four.clone()),
                    );
                },
            );
        } else {
            k.store(
                out.at(expr::lit_u32(0)),
                expr::div(local.get(), four.clone()),
            );
        }
        let source = print(k).unwrap();
        lint(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
        if scenario == 3 {
            assert!(source.contains("shr.u64"), "{source}");
        } else {
            assert!(source.contains("div.s64"), "scenario={scenario}\n{source}");
        }
    }
}

#[test]
fn division_guard_on_a_load_does_not_survive_a_store() {
    let ty = ScalarType::I64;
    let mut k = KernelBuilder::new("load_guard");
    let input = k.buffer("input", ty, Access::ReadWrite);
    let out = k.buffer("out", ty, Access::Write);
    let index = expr::lit_u32(0);
    let load = input.load(index.clone());
    k.if_then(expr::lt(load.clone(), expr::lit_int(ty, 0)), |b| {
        b.fault(radix_kir::FAULT_FATAL_BOUNDS, None)
    });
    k.store(input.at(index.clone()), expr::lit_int(ty, -7));
    k.store(out.at(index), expr::div(load, expr::lit_int(ty, 4)));
    let source = print(k).unwrap();
    lint(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
    assert!(source.contains("div.s64"), "{source}");
}

#[test]
fn asserted_dynamic_signed_divisors_use_unsigned_operations() {
    for ty in [ScalarType::I32, ScalarType::I64] {
        let mut k = KernelBuilder::new("dynamic_division");
        let x = k.scalar("x", ty);
        let y = k.scalar("y", ty);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        k.if_then(expr::lt(x.clone(), expr::lit_int(ty, 0)), |b| {
            b.fault(radix_kir::FAULT_FATAL_BOUNDS, None)
        });
        k.if_then(expr::lt(y.clone(), expr::lit_int(ty, 1)), |b| {
            b.fault(radix_kir::FAULT_FATAL_BOUNDS, None)
        });
        k.store(out.at(expr::lit_u32(0)), expr::div(x.clone(), y.clone()));
        k.store(out.at(expr::lit_u32(1)), expr::rem(x, y));
        let source = print(k).unwrap();
        lint(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
        let bits = if ty == ScalarType::I32 { "32" } else { "64" };
        assert!(source.contains(&format!("div.u{bits}")), "{source}");
        assert!(source.contains(&format!("rem.u{bits}")), "{source}");
        assert!(!source.contains("div.s"), "{source}");
    }
}

#[test]
fn branch_guards_apply_only_in_their_own_arm() {
    for ty in [ScalarType::I32, ScalarType::I64] {
        let mut k = KernelBuilder::new("branch_division");
        let x = k.scalar("x", ty);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let divisor = expr::lit_int(ty, 4);
        k.if_else(
            expr::lt(x.clone(), expr::lit_int(ty, 0)),
            |b| {
                b.store(
                    out.at(expr::lit_u32(0)),
                    expr::div(x.clone(), divisor.clone()),
                );
            },
            |b| {
                b.store(
                    out.at(expr::lit_u32(1)),
                    expr::div(x.clone(), divisor.clone()),
                );
                b.store(
                    out.at(expr::lit_u32(2)),
                    expr::rem(x.clone(), divisor.clone()),
                );
            },
        );
        let source = print(k).unwrap();
        lint(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
        let bits = if ty == ScalarType::I32 { "32" } else { "64" };
        assert!(source.contains(&format!("div.s{bits}")), "{source}");
        assert!(source.contains(&format!("shr.u{bits}")), "{source}");
        assert!(source.contains(&format!("and.b{bits}")), "{source}");
    }
}

#[test]
fn surviving_assert_arm_assignment_invalidates_its_guard() {
    let ty = ScalarType::I64;
    let mut k = KernelBuilder::new("assign_in_assert");
    let x = k.scalar("x", ty);
    let y = k.scalar("y", ty);
    let out = k.buffer("out", ty, Access::Write);
    let local = k.var(ty, x);
    k.if_else(
        expr::lt(local.get(), expr::lit_int(ty, 0)),
        |b| b.fault(radix_kir::FAULT_FATAL_BOUNDS, None),
        |b| b.assign(local, y),
    );
    k.store(
        out.at(expr::lit_u32(0)),
        expr::div(local.get(), expr::lit_int(ty, 4)),
    );
    let source = print(k).unwrap();
    lint(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
    assert!(source.contains("div.s64"), "{source}");
}

#[test]
fn immutable_loaded_value_keeps_its_guard_across_store() {
    let ty = ScalarType::I64;
    let mut k = KernelBuilder::new("loaded_snapshot");
    let input = k.buffer("input", ty, Access::ReadWrite);
    let out = k.buffer("out", ty, Access::Write);
    let index = expr::lit_u32(0);
    let value = k.bind(input.load(index.clone()));
    k.if_then(expr::lt(value.clone(), expr::lit_int(ty, 0)), |b| {
        b.fault(radix_kir::FAULT_FATAL_BOUNDS, None)
    });
    k.store(input.at(index.clone()), expr::lit_int(ty, -7));
    k.store(out.at(index), expr::div(value, expr::lit_int(ty, 4)));
    let source = print(k).unwrap();
    lint(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
    assert!(
        source.contains("shr.u64") && !source.contains("div.s64"),
        "{source}"
    );
}

#[test]
fn bound_predicate_binding_propagates_through_assert() {
    let ty = ScalarType::I64;
    let mut k = KernelBuilder::new("bound_predicate");
    let x = k.scalar("x", ty);
    let out = k.buffer("out", ty, Access::Write);
    let predicate = k.bind(expr::lt(x.clone(), expr::lit_int(ty, 0)));
    k.if_then(predicate, |b| b.fault(radix_kir::FAULT_FATAL_BOUNDS, None));
    k.store(out.at(expr::lit_u32(0)), expr::div(x, expr::lit_int(ty, 4)));
    let source = print(k).unwrap();
    lint(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
    assert!(
        source.contains("shr.u64") && !source.contains("div.s64"),
        "{source}"
    );
}

#[test]
fn saved_predicate_does_not_bound_a_reassigned_operand() {
    let ty = ScalarType::I64;
    let mut k = KernelBuilder::new("stale_predicate");
    let x = k.scalar("x", ty);
    let y = k.scalar("y", ty);
    let out = k.buffer("out", ty, Access::Write);
    let local = k.var(ty, x);
    let predicate = k.bind(expr::lt(local.get(), expr::lit_int(ty, 0)));
    k.assign(local, y);
    k.if_then(predicate, |b| b.fault(radix_kir::FAULT_FATAL_BOUNDS, None));
    k.store(
        out.at(expr::lit_u32(0)),
        expr::div(local.get(), expr::lit_int(ty, 4)),
    );
    let source = print(k).unwrap();
    lint(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
    assert!(source.contains("div.s64"), "{source}");
}
