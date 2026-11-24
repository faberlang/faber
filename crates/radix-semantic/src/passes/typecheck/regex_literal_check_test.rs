//! Inline regex literal contents are not validated at check time
//! (operator ruling d381ae56, amended 2026-10-14).
//!
//! `regex /pattern/` types as `regex`; its raw body is passed to the target's
//! native engine unchecked, exactly as when a pattern was a plain `textus`.
//! Only the delimiters are the lexer's concern. The failable `↦ regex`
//! conversion for dynamic patterns is unchanged. Assertions are structured
//! (acceptance), never message text.

use crate::test_support::assert_accepts_la;

#[test]
fn engine_specific_patterns_pass_check_unchecked() {
    // Lookahead and a backreference: legal in some target engines, rejected
    // by the Rust engine; the checker does not inspect the body.
    assert_accepts_la(r"incipit { sit regex a ← regex /(?=a)b/ }");
    assert_accepts_la(r"incipit { sit regex b ← regex /(a)\1/ }");
}

// `_ /pat/` is an inferred-constructor hole: it takes its type from the
// expected type and is named when no expected type exists (BUG-01). The
// explicit `regex /pat/` form stays self-typed.
