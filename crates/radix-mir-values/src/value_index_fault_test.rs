//! `Value::as_index`, `scalar_text_index` and `window_bounds` raise a rejected
//! position as the exact payload-free `IndexFault` variant, never as an
//! identity-free internal error.

use super::{RunnerError, Value, scalar_text_index, window_bounds};
use radix_lexer::Span;
use radix_runtime_contract::trap::Trap;

#[test]
fn negative_int_index_carries_the_negative_index_identity() {
    let error = Value::Int(-1).as_index(Span::default()).unwrap_err();
    assert_negative_index_fault(&error);
}

#[test]
fn non_index_carrier_carries_the_negative_index_identity() {
    let error = Value::Bool(true).as_index(Span::default()).unwrap_err();
    assert_negative_index_fault(&error);
}

#[test]
fn scalar_text_index_past_the_end_carries_the_text_index_identity() {
    let error = scalar_text_index("quattuor", 8, Span::default()).unwrap_err();
    assert_eq!(error.arg("fault_family"), Some("IndexFault"));
    assert_eq!(error.arg("fault_variant"), Some("TextIndexOutOfBounds"));
    assert_eq!(
        error.exit_status(),
        70,
        "the program-logic exit class is unchanged"
    );
}

#[test]
fn window_with_a_negative_bound_carries_the_negative_index_identity() {
    // A recognized `(start, end, inclusive)` interval carrier with a negative start.
    let window = Value::Tuple(vec![Value::Int(-1), Value::Int(3), Value::Bool(false)]);
    let error = window_bounds(&window, Span::default()).unwrap_err();
    assert_negative_index_fault(&error);
}

#[test]
fn window_with_a_non_integer_bound_carries_the_negative_index_identity() {
    let window = Value::Tuple(vec![Value::Float(0.0), Value::Int(3), Value::Bool(true)]);
    let error = window_bounds(&window, Span::default()).unwrap_err();
    assert_negative_index_fault(&error);
}

fn assert_negative_index_fault(error: &RunnerError) {
    assert_eq!(error.arg("fault_family"), Some("IndexFault"));
    assert_eq!(error.arg("fault_variant"), Some("NegativeIndex"));
    assert_eq!(
        error.exit_status(),
        Trap::NegativeIndex
            .fault_code()
            .and_then(|code| radix_runtime_contract::trap::fault_code_kind(code))
            .map_or(70, |kind| radix_runtime_contract::trap::exit_status(kind)),
        "the program-logic exit class is unchanged"
    );
}
