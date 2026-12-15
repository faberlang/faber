//! Monotonic value ID allocation and stable textual naming.

use super::{AIR_BACKWARD_SYMBOL_PATTERN, AirNameAllocator, AirNames, backward_symbol};
use crate::AirValueId;

#[test]
fn value_allocator_is_monotonic() {
    let mut alloc = AirNameAllocator::new();

    assert_eq!(alloc.value(), AirValueId(0));
    assert_eq!(alloc.value(), AirValueId(1));
    assert_eq!(alloc.value(), AirValueId(2));
}

#[test]
fn value_names_are_stable() {
    assert_eq!(AirNames::value(AirValueId(7)), "a7");
}

/// Exit-gate-5 regression (S3-A8 bullet 5): the generated companion identity
/// is the pinned `__faber_grad_v1_{primal}_backward` symbol — diagnostic
/// identity only (names are never placement, N3.1), and the pattern must
/// never drift.
#[test]
fn companion_identity_symbol_is_pinned() {
    assert_eq!(
        AIR_BACKWARD_SYMBOL_PATTERN,
        "__faber_grad_v1_{primal}_backward"
    );
    assert_eq!(backward_symbol("loss"), "__faber_grad_v1_loss_backward");
    assert_eq!(
        backward_symbol("simple_loss"),
        "__faber_grad_v1_simple_loss_backward"
    );
    assert_eq!(backward_symbol(""), "__faber_grad_v1__backward");
}
