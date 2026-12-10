//! `Value::as_index` raises a rejected position as the exact payload-free
//! `IndexFault.NegativeIndex` fault, never as an identity-free internal error.

use super::{RunnerError, Value};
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
