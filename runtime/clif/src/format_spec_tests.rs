//! Host for the `¶` runtime tests.
//!
//! The tests live in `format_spec_test.rs` beside their module, but their
//! declaration moved out of `format_spec.rs` into this host, which binds the
//! module's names for them, so `format_spec.rs` itself stays free of test-only
//! `mod` declarations: the radix-types cross-runtime parity test includes that
//! file by path (the crate-direction law forbids the reverse cargo edge) and
//! would otherwise drag these host-only bindings along.

use crate::format_spec::{
    FormatAlign, FormatSpec, LayoutSpec, parse_format_spec, render_decimal, render_float,
    render_integer, render_magnus, render_text,
};
use crate::magnus::Magnus;

#[path = "format_spec_test.rs"]
mod format_spec_test;
