//! Companion unit tests for KIR oracle fold and scan helpers.

use super::*;
use radix_kir::fold::{FoldOp, SlotOrder};
use radix_kir::scan::ScanOp;

#[test]
fn fold_arg_extremum_int_breaks_ties_toward_the_first_index() {
    assert_eq!(
        fold_arg_extremum_int(FoldOp::ArgMax, &[3, 9, 9, 2]).unwrap(),
        Value::Int(1)
    );
    assert_eq!(
        fold_arg_extremum_int(FoldOp::ArgMin, &[5, -4, -4, 0]).unwrap(),
        Value::Int(1)
    );
    assert_eq!(
        fold_arg_extremum_int(FoldOp::ArgMax, &[-10]).unwrap(),
        Value::Int(0)
    );
}

#[test]
fn scan_join_extremum_prefers_numbers_over_nan_and_keeps_earlier_ties() {
    let nan = Value::F32(f32::NAN);
    let neg_zero = Value::F32(-0.0);
    let pos_zero = Value::F32(0.0);

    assert_eq!(
        scan_join(ScanOp::Max, Some(nan.clone()), Value::F32(2.0)).unwrap(),
        Value::F32(2.0)
    );
    assert_eq!(
        scan_join(ScanOp::Max, Some(Value::F32(2.0)), nan).unwrap(),
        Value::F32(2.0)
    );
    // Equal values keep the accumulator (earlier element).
    let kept = scan_join(ScanOp::Max, Some(neg_zero), pos_zero).unwrap();
    assert!(matches!(kept, Value::F32(x) if x.to_bits() == (-0.0_f32).to_bits()));
}

#[test]
fn ordered_carry_handles_ascending_and_halving_orders() {
    let totals = [
        Value::Int(1),
        Value::Int(2),
        Value::Int(3),
        Value::Int(4),
        Value::Int(5),
    ];
    let identity = Value::Int(0);
    let join = |acc: Option<Value>, next: Value| scan_join(ScanOp::Sum, acc, next);

    let asc = ordered_carry(&totals, SlotOrder::Ascending, Some(&identity), &join).unwrap();
    let tree = ordered_carry(&totals, SlotOrder::Halving, Some(&identity), &join).unwrap();
    assert_eq!(asc, Some(Value::Int(15)));
    assert_eq!(tree, Some(Value::Int(15)));
}
