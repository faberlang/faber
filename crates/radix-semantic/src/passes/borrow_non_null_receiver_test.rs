//! audit1-a2: `value!.method()` is an ordinary `MethodCall` whose receiver is
//! the bare non-null assertion, so the borrow pass sees the receiver write.
//!
//! Before the normalisation the call was `Call(NonNull(value, Member(method)))`,
//! which the borrow pass did not visit as a method call: an in-place write
//! through an optional alias of a `de` parameter, or a pop through `!` on an
//! `in` parameter, was invisible to the de-alias gate and WARN008. (A `mut`
//! optional parameter cannot be authored: the marker is a nested access
//! marker, so the WARN008 case uses a pass-through `!` on a plain parameter.)
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use crate::test_support;
use crate::{SemanticErrorKind, WarningKind};

fn unused_mut_params(source: &str) -> usize {
    test_support::analyze_source_la(source)
        .result
        .diagnostics
        .iter()
        .filter(|err| {
            matches!(
                err.kind,
                SemanticErrorKind::Warning(WarningKind::UnusedMutRefParam)
            )
        })
        .count()
}

#[test]
fn in_param_written_through_non_null_is_not_unused_mut() {
    // `!` on a non-optional receiver is a pass-through assertion; the pop is
    // still a write to the `in` parameter, so no WARN008 'change to ref'.
    let source = "functio f(varia lista<signatus> xs) → vacuum {\n xs!detrahe()\n}\nincipit { }";
    assert_eq!(unused_mut_params(source), 0);
}

#[test]
fn in_param_only_read_through_non_null_still_suggests_ref() {
    let source =
        "functio f(varia lista<signatus> xs) → signatus {\n redde xs!longitudo()\n}\nincipit { }";
    assert_eq!(unused_mut_params(source), 1);
}
