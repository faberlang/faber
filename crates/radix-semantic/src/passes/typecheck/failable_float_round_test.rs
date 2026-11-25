//! Issue #2453: `Fractus` rounding methods (`pavimentum`/`rotunda`/`tectum`/`trunca`
//! and English `floor`/`round`/`ceiling`/`truncate`) are failable (`⇥ textus`),
//! while the glyph twins (`⌊x⌋`, `⌈x⌉`, `⌊x⌉`) remain infallible in the type system.

use crate::test_support;

const REQUIRES_HANDLER: &str = "failable_call_requires_handler";

#[test]
fn fractus_rounding_methods_require_handler_when_unhandled_la() {
    for method in ["pavimentum", "rotunda", "tectum", "trunca"] {
        test_support::assert_rejects_with_issue_la(
            &format!("functio r(fractus x) → numerus {{ redde x.{method}() }}"),
            REQUIRES_HANDLER,
        );
    }
}

#[test]
fn fractus_rounding_methods_accept_handler_and_error_channel_la() {
    for method in ["pavimentum", "rotunda", "tectum", "trunca"] {
        test_support::assert_accepts_la(&format!(
            "functio prop(fractus x) → numerus ⇥ textus {{ redde x.{method}() }}"
        ));
        test_support::assert_accepts_la(&format!(
            "functio cap(fractus x) → numerus {{ fac {{ redde x.{method}() }} cape err {{ redde 0 }} }}"
        ));
    }
}

#[test]
fn fractus_rounding_glyphs_require_no_handler() {
    for expr in ["⌊x⌋", "⌈x⌉", "⌊x⌉"] {
        test_support::assert_accepts_la(&format!(
            "functio r(fractus x) → numerus {{ redde {expr} }}"
        ));
    }
}
