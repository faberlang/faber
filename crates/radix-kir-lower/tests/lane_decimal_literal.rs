//! A number written beside a `d64` in a comparison is the number it says: MIR
//! leaves the literal unscaled, and the lane lowering reads it at the decimal's
//! scale. The kernels are hand-built MIR; a stored `d64` is its scale-8 mantissa.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::ScalarType;
use radix_mir::{MirBinOp, MirConstant, MirOperand, MirTempId};
use radix_types::NumericWidth::D64;

const ONE: i64 = 100_000_000;

fn compare(literal: MirOperand, literal_first: bool, op: MirBinOp) -> (Types, Body) {
    let mut types = Types::new();
    let (i64_ty, flag, d64) = (types.int(), types.flag(), types.sized(D64));
    let mut body = Body::new();
    let t = body.temp(flag);
    let place = radix_mir::MirPlace::temp(MirTempId(t));
    let cell = cell_operand(INPUT, 0);
    let (lhs, rhs) = if literal_first {
        (literal, cell)
    } else {
        (cell, literal)
    };
    body.binary(place, flag, op, lhs, rhs);
    body.copy(cell_place(), flag, temp(t));
    let _ = (i64_ty, d64);
    (types, body)
}

fn cell_place() -> radix_mir::MirPlace {
    cell(OUTPUT, 0)
}

fn answer(literal: MirOperand, literal_first: bool, op: MirBinOp, stored: i64) -> i64 {
    let (mut types, body) = compare(literal, literal_first, op);
    let (d64, flag) = (types.sized(D64), types.flag());
    let program = lower_kernel(&mut types, d64, flag, body)
        .unwrap_or_else(|error| panic!("the comparison does not lower: {error:?}"));
    let outcome = run_program(&program, ScalarType::I64, &[stored], ScalarType::Bool);
    assert_eq!(outcome.fault, None);
    outcome.out[0]
}

fn int_literal(value: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(value))
}

fn float_literal(value: f64) -> MirOperand {
    MirOperand::Constant(MirConstant::Float(value))
}

#[test]
fn an_integer_literal_is_compared_at_the_decimal_scale() {
    assert_eq!(answer(int_literal(5), false, MirBinOp::Eq, 5 * ONE), 1);
    assert_eq!(answer(int_literal(5), false, MirBinOp::Eq, 5), 0);
    assert_eq!(answer(int_literal(5), true, MirBinOp::Eq, 5 * ONE), 1);
    assert_eq!(answer(int_literal(5), false, MirBinOp::Lt, 5 * ONE - 1), 1);
    assert_eq!(
        answer(int_literal(-3), false, MirBinOp::Gt, -3 * ONE + 1),
        1
    );
}

#[test]
fn a_float_literal_is_rounded_half_even_at_the_decimal_scale() {
    assert_eq!(
        answer(float_literal(5.5), false, MirBinOp::Eq, 550_000_000),
        1
    );
    assert_eq!(
        answer(float_literal(0.25), false, MirBinOp::Eq, 25_000_000),
        1
    );
    // 1/512 is 195312.5 units of the last place and 3/512 is 585937.5: both
    // are exact binary ties, and a tie goes to the even neighbour.
    assert_eq!(
        answer(float_literal(1.0 / 512.0), false, MirBinOp::Eq, 195_312),
        1
    );
    assert_eq!(
        answer(float_literal(3.0 / 512.0), false, MirBinOp::Eq, 585_938),
        1
    );
    assert_eq!(
        answer(float_literal(-1.0 / 512.0), false, MirBinOp::Eq, -195_312),
        1
    );
    // 0.1 is a hair above a tenth, nowhere near a tie.
    assert_eq!(
        answer(float_literal(0.1), false, MirBinOp::Eq, 10_000_000),
        1
    );
}

#[test]
fn an_integer_literal_past_d64_orders_by_its_size_and_does_not_wrap() {
    // 10^14 scaled is past an `i64` mantissa: it is not read as a smaller
    // number, and no stored value equals it or sits above it.
    let big = 100_000_000_000_000;
    let (mut types, body) = compare(int_literal(big), false, MirBinOp::Lt);
    let (d64, flag) = (types.sized(D64), types.flag());
    let program = lower_kernel(&mut types, d64, flag, body)
        .unwrap_or_else(|error| panic!("a wide integer literal does not lower: {error:?}"));
    let text = format!("{program:?}");
    assert!(
        text.contains("FromInt"),
        "the literal is the wide decimal of the integer"
    );
    assert!(!text.contains("Wrap"), "no wrapping of the literal");
}

#[test]
fn a_float_literal_with_no_d64_mantissa_is_refused_by_name() {
    let (mut types, body) = compare(float_literal(1e300), false, MirBinOp::Lt);
    let (d64, flag) = (types.sized(D64), types.flag());
    let error = lower_kernel(&mut types, d64, flag, body).expect_err("1e300 has no d64 mantissa");
    assert!(format!("{error:?}").contains("d64"), "{error:?}");
}
