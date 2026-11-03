//! Structured unsupported-construct errors for C source emission.
//!
//! Accepts a caller-supplied construct description and returns an owned `CodegenError` with
//! `issue`, `construct`, and `target` arguments. This module neither validates HIR nor renders
//! diagnostics: emitters propagate the error, and `radix-module` wraps it in a diagnostic instead
//! of returning generated C. Shared pre-emission gates can produce other issue slugs.
//! Construction has no I/O, source-span lookup, process effects, or emitter-state mutation.

use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;

/// Issue slug used by this leaf's unsupported-construct errors.
///
/// This identifies the rejection family; `construct` distinguishes individual refusals.
/// Errors propagated from shared gates need not use this slug.
pub(crate) const UNSUPPORTED_ISSUE: &str = "c_target_unsupported";
/// Issue slug for a cycle among run-time initialized constants.
pub(crate) const CONSTANT_CYCLE_ISSUE: &str = "c_constant_initialization_cycle";

/// Build the named refusal for a cycle in run-time constant initialization.
#[must_use]
pub(crate) fn constant_cycle(cycle: &str) -> CodegenError {
    let construct = format!("cyclic constant initialization: {cycle}");
    CodegenError {
        message: format!("unsupported on target c: {construct}"),
        args: vec![
            DiagnosticArg::new("issue", CONSTANT_CYCLE_ISSUE),
            DiagnosticArg::new("construct", construct),
            DiagnosticArg::new("cycle", cycle),
            DiagnosticArg::new("target", "c"),
        ],
    }
}

/// Build a C-target rejection with a human-readable description and named diagnostic facts.
///
/// `construct` should identify the unsupported form or missing prerequisite without relying on
/// localized message text. It is copied into both the message and the `construct` argument;
/// an empty description is accepted but gives the caller no useful reason. The returned argument
/// order is `issue`, `construct`, `target`, with target fixed to `c`.
///
/// This helper only constructs an error: the caller must propagate it and discard partial output.
/// It does not prove that accepted constructs are safe, attach a span, or report a diagnostic.
#[must_use]
pub(crate) fn unsupported(construct: &str) -> CodegenError {
    CodegenError {
        message: format!("unsupported on target c: {construct}"),
        args: vec![
            DiagnosticArg::new("issue", UNSUPPORTED_ISSUE),
            DiagnosticArg::new("construct", construct),
            DiagnosticArg::new("target", "c"),
        ],
    }
}
