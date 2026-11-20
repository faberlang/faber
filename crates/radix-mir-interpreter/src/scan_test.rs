//! Exact block-order vectors and integer-equivalence proofs for the runner scan implementation.

use super::{blocked_scan, scan_combine, scan_identity};
use crate::value::Value;
use radix_mir::{MirReduceOp, MirScanTotal};
use radix_types::{NumericWidth, Primitive, Type};

fn terms(values: impl IntoIterator<Item = Value>) -> Vec<(usize, Vec<i128>, Value)> {
    values
        .into_iter()
        .enumerate()
        .map(|(position, value)| (position, Vec::new(), value))
        .collect()
}

#[test]
fn float_scan_rounds_exact_prefixes_for_f64_and_f32() {
    let f64_values = std::iter::once(1.0e16)
        .chain(std::iter::repeat_n(1.0, 2046))
        .chain(std::iter::once(-1.0e16))
        .map(Value::Float)
        .collect::<Vec<_>>();
    let f64_left = f64_values.iter().fold(0.0, |sum, value| {
        let Value::Float(value) = value else {
            unreachable!();
        };
        sum + value
    });
    let f64_scan = blocked_scan(
        MirReduceOp::Sum,
        MirScanTotal::Inclusive,
        terms(f64_values),
        2048,
        scan_identity(
            MirReduceOp::Sum,
            &Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64),
        )
        .as_ref(),
        Some(NumericWidth::F64),
    )
    .expect("f64 blocked scan");
    let Value::Float(f64_last) = f64_scan[2047] else {
        panic!("f64 scan returned a non-float");
    };
    assert_eq!(f64_last.to_bits(), 2046.0_f64.to_bits());
    assert_ne!(f64_last.to_bits(), f64_left.to_bits());
    assert_eq!(f64_left.to_bits(), 0.0_f64.to_bits());

    let f32_values = std::iter::once(100_000_000.0_f32)
        .chain(std::iter::repeat_n(1.0_f32, 2046))
        .chain(std::iter::once(-100_000_000.0_f32))
        .collect::<Vec<_>>();
    let f32_left = f32_values
        .iter()
        .copied()
        .fold(0.0_f32, |sum, value| sum + value);
    let f32_scan = blocked_scan(
        MirReduceOp::Sum,
        MirScanTotal::Inclusive,
        terms(
            f32_values
                .into_iter()
                .map(|value| Value::Float(f64::from(value))),
        ),
        2048,
        scan_identity(
            MirReduceOp::Sum,
            &Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32),
        )
        .as_ref(),
        Some(NumericWidth::F32),
    )
    .expect("f32 blocked scan");
    let Value::Float(f32_last) = f32_scan[2047] else {
        panic!("f32 scan returned a non-float");
    };
    assert_eq!(f32_last.to_bits(), f64::from(2046.0_f32).to_bits());
    assert_ne!(f32_last.to_bits(), f64::from(f32_left).to_bits());
    assert_eq!(f32_left.to_bits(), 0.0_f32.to_bits());
}

#[test]
fn grouped_float_scan_uses_independent_exact_prefix_accumulators() {
    let result = blocked_scan(
        MirReduceOp::Sum,
        MirScanTotal::Inclusive,
        vec![
            (0, vec![0], Value::Float(100_000_000.0)),
            (1, vec![1], Value::Float(4.0)),
            (2, vec![0], Value::Float(1.0)),
            (3, vec![0], Value::Float(-100_000_000.0)),
        ],
        4,
        scan_identity(
            MirReduceOp::Sum,
            &Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32),
        )
        .as_ref(),
        Some(NumericWidth::F32),
    )
    .expect("grouped f32 scan");
    assert_eq!(
        result,
        vec![
            Value::Float(100_000_000.0),
            Value::Float(4.0),
            Value::Float(100_000_000.0),
            Value::Float(1.0),
        ]
    );
}

#[test]
fn integer_scan_matches_the_sequential_left_fold_at_every_position() {
    let values = [7_i64, -4, 12, -3, 0, 91, -17, 6, 2, -8, 44]
        .into_iter()
        .cycle()
        .take(2050)
        .collect::<Vec<_>>();
    let result = blocked_scan(
        MirReduceOp::Sum,
        MirScanTotal::Inclusive,
        terms(values.iter().copied().map(Value::Int)),
        values.len(),
        scan_identity(
            MirReduceOp::Sum,
            &Type::SizedNumeric(Primitive::Numerus, NumericWidth::I64),
        )
        .as_ref(),
        None,
    )
    .expect("integer blocked scan");
    let mut running = 0_i64;
    let expected = values
        .iter()
        .copied()
        .map(|value| {
            running = running.checked_add(value).expect("test sum fits");
            Value::Int(running)
        })
        .collect::<Vec<_>>();
    assert_eq!(result, expected);

    // Count block totals are already integer partials, while source terms remain booleans.
    assert_eq!(
        scan_combine(MirReduceOp::Count, Value::Int(9), Value::Int(4), false),
        Some(Value::Int(13))
    );
}

#[test]
fn d64_scan_keeps_the_exact_integer_carrier_left_fold_across_blocks() {
    let values = [13_i64, -7, 21, -4, 9]
        .into_iter()
        .cycle()
        .take(2050)
        .collect::<Vec<_>>();
    let result = blocked_scan(
        MirReduceOp::Sum,
        MirScanTotal::Inclusive,
        terms(values.iter().copied().map(Value::Int)),
        values.len(),
        scan_identity(
            MirReduceOp::Sum,
            &Type::SizedNumeric(Primitive::Numerus, NumericWidth::D64),
        )
        .as_ref(),
        None,
    )
    .expect("d64 blocked scan");
    let mut running = 0_i64;
    let expected = values
        .iter()
        .copied()
        .map(|value| {
            running = running.checked_add(value).expect("test sum fits");
            Value::Int(running)
        })
        .collect::<Vec<_>>();
    assert_eq!(result, expected);
}

#[test]
fn unsigned_word_scan_uses_unsigned_identity_across_block_boundaries() {
    let values = [3_u64, 5, 11, 17]
        .into_iter()
        .cycle()
        .take(2050)
        .collect::<Vec<_>>();
    let result = blocked_scan(
        MirReduceOp::Sum,
        MirScanTotal::Inclusive,
        terms(values.iter().copied().map(Value::UInt)),
        values.len(),
        scan_identity(MirReduceOp::Sum, &Type::ModularWord(NumericWidth::U64)).as_ref(),
        None,
    )
    .expect("unsigned word scan");
    let mut running = 0_u64;
    let expected = values
        .iter()
        .copied()
        .map(|value| {
            running = running.checked_add(value).expect("test sum fits");
            Value::UInt(running)
        })
        .collect::<Vec<_>>();
    assert_eq!(result, expected);
}

#[test]
fn blocked_offsets_are_independent_for_group_keys() {
    let keyed = vec![
        (0, vec![0], Value::Int(3)),
        (1, vec![1], Value::Int(5)),
        (2, vec![0], Value::Int(7)),
        (3, vec![1], Value::Int(11)),
    ];
    let result = blocked_scan(
        MirReduceOp::Sum,
        MirScanTotal::Inclusive,
        keyed,
        4,
        scan_identity(
            MirReduceOp::Sum,
            &Type::SizedNumeric(Primitive::Numerus, NumericWidth::I64),
        )
        .as_ref(),
        None,
    )
    .expect("grouped blocked scan");
    assert_eq!(
        result,
        [Value::Int(3), Value::Int(5), Value::Int(10), Value::Int(16)]
    );
}
