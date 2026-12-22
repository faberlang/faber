//! cv1: a `numerus` / `fractus` conversion target takes no type arguments.
//!
//! Lowering once kept only the first type argument of a conversion target, so
//! `n ↦ numerus<u32, Foo>` passed while the declaration was a semantic error.
//! The wrapped numeric spelling is now retired whole (N7d): a declaration and
//! a conversion target reject every wrapped form, extra arguments and holes
//! included, with the same parse diagnostic `numeric_wrapper_retired`. A
//! convert hint is a `via` clause (design note), and stays accepted.

use crate::test_support::assert_rejects_with_id_la;

fn conversion(target: &str) -> String {
    format!("functio f(signatus n) → signatus {{\n    redde n ↦ {target} ⊥ 0\n}}\n")
}

fn declaration(target: &str) -> String {
    format!("functio g() → {target} {{\n    redde 0\n}}\n")
}

#[test]
fn every_extra_argument_wrapper_is_the_retired_wrapper_in_both_positions() {
    for target in [
        "signatus<u32, Foo>",
        "signatus<u32, Foo, Bar>",
        "fractus<f32, Foo>",
        "signatus<u32, u64>",
        "signatus<u32, _>",
        "fractus<f32, f64>",
    ] {
        assert_rejects_with_id_la(
            &declaration(target),
            radix_diagnostics::DiagnosticId::NumericWrapperRetired,
        );
        assert_rejects_with_id_la(
            &conversion(target),
            radix_diagnostics::DiagnosticId::NumericWrapperRetired,
        );
    }
}
