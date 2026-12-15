//! The shape of the guarded expansions: erf and tanh compute their large
//! branch inside a guard, and f64 rsqrt builds 1/x from bits, not by dividing
//! by the input. f32 atan2 computes in f32, with the ratio as its one division.

use radix_kir_math::Function;
use radix_kir_math::ir::{Op, Ty, V};

#[test]
fn erf_and_tanh_guard_their_large_branch() {
    for function in [Function::Erf, Function::Tanh] {
        let prog = function.expand_f32();
        assert!(
            prog.ops.iter().any(|op| matches!(op, Op::Guard(..))),
            "{} has no Op::Guard",
            function.name()
        );
    }
}

#[test]
fn f64_rsqrt_builds_one_over_x_without_a_division() {
    let prog = Function::Rsqrt.expand_f64().expect("rsqrt has an f64 form");
    let x = V(0); // b.input(0) is the first value of the program.
    assert!(
        !prog
            .ops
            .iter()
            .any(|op| matches!(op, Op::Div(_, divisor) if *divisor == x)),
        "f64 rsqrt divides by its input"
    );
}

#[test]
fn f32_atan2_has_no_f64_values_and_one_division() {
    let prog = Function::Atan2.expand_f32();
    assert!(
        !prog
            .inputs
            .iter()
            .chain(prog.tys.iter())
            .any(|ty| *ty == Ty::F64),
        "f32 atan2 computes in f64"
    );
    let divisions = prog
        .ops
        .iter()
        .filter(|op| matches!(op, Op::Div(..)))
        .count();
    assert!(divisions <= 1, "f32 atan2 divides {divisions} times");
}

#[test]
fn f32_pow_has_no_f64_values() {
    let prog = Function::Pow.expand_f32();
    assert!(
        !prog
            .inputs
            .iter()
            .chain(prog.tys.iter())
            .any(|ty| *ty == Ty::F64),
        "f32 pow computes in f64"
    );
}

#[test]
fn f32_log_and_log2_have_no_division() {
    for function in [Function::Log, Function::Log2] {
        let prog = function.expand_f32();
        assert!(
            !prog.ops.iter().any(|op| matches!(op, Op::Div(..))),
            "{} contains Op::Div",
            function.name()
        );
    }
}
