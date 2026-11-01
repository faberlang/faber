//! Shared helpers for the compiler's diagnostic catalogs.
//!
//! The spec tables themselves are not defined here: the leaf
//! `radix-diagnostics` crate owns the foundation specs, `catalog_syntax`
//! owns the lexer/parser rows, and `catalog_semantic` owns the
//! analysis-phase rows. This module contributes only the small lookup and
//! quoting utilities those catalogs share when they render a message from a
//! [`DiagnosticArg`] slice.
//!
//! Everything here is a pure function over borrowed slices: no I/O, no
//! mutation, no diagnostics of its own. An absent argument name is `None`,
//! which callers treat as "this slot contributes nothing to the message"
//! rather than as an error.

#![allow(dead_code)]

use radix_diagnostics::DiagnosticArg;
pub use radix_diagnostics::{DiagnosticSpec, locale_suggestion_spec};

/// Return the value of one named diagnostic argument.
///
/// Argument names are the stable template slot names a diagnostic spec
/// declares; the first row carrying the requested name wins. `None` means
/// no row names that argument, which is the caller's signal to render the
/// template without that slot.
#[must_use]
pub fn arg_value<'a>(args: &'a [DiagnosticArg], name: &str) -> Option<&'a str> {
    Some(args.iter().find(|arg| arg.name == name)?.value.as_str())
}

/// Return one argument's value wrapped in single quotes.
///
/// Quoting is presentation only: the result is meant for a rendered
/// message, never for identity comparison. `None` propagates the absent
/// argument from [`arg_value`].
#[must_use]
pub fn quote_arg(args: &[DiagnosticArg], name: &str) -> Option<String> {
    arg_value(args, name).map(|value| format!("'{value}'"))
}
