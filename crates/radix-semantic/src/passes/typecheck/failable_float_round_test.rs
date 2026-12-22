//! prior work: `Fractus` rounding methods (`floor`/`round`/`ceiling`/`truncate`)
//! are infallible twins of the rounding glyphs (`⌊x⌋`, `⌈x⌉`, `⌊x⌉`) and require no handler.

use crate::test_support;

#[test]
fn fractus_rounding_methods_require_no_handler_la() {
    for method in ["floor", "round", "ceiling", "truncate"] {
        test_support::assert_accepts_la(&format!(
            "functio r(fractus x) → signatus {{ redde x.{method}() }}"
        ));
    }
}

#[test]
fn fractus_rounding_methods_accept_handler_and_error_channel_la() {
    for method in ["floor", "round", "ceiling", "truncate"] {
        test_support::assert_accepts_la(&format!(
            "functio prop(fractus x) → signatus ⇥ textus {{ redde x.{method}() }}"
        ));
        test_support::assert_accepts_la(&format!(
            "functio cap(fractus x) → signatus {{ fac {{ redde x.{method}() }} cape err {{ redde 0 }} }}"
        ));
    }
}

#[test]
fn fractus_rounding_glyphs_require_no_handler() {
    for expr in ["⌊x⌋", "⌈x⌉", "⌊x⌉"] {
        test_support::assert_accepts_la(&format!(
            "functio r(fractus x) → signatus {{ redde {expr} }}"
        ));
    }
}
