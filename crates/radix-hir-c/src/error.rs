//! Structured emission failures for unsupported C constructs and constant-initialization cycles.
//!
//! Leaf emitters supply a construct description to `unsupported`; constant dependency ordering
//! in `items.rs` supplies a preformatted cycle to `constant_cycle`. Both return owned
//! `CodegenError` values with `issue`, `construct`, and `target` arguments; cycle errors also carry
//! `cycle`. Issue slugs and named facts identify the failure independently of the English message.
//!
//! This module neither validates HIR nor renders diagnostics. Emitters propagate the error and
//! abandon partial output; `radix-module`'s driver wraps it in a `CODEGEN001` diagnostic instead
//! of returning generated C. Shared pre-emission gates can produce other issue slugs. Construction
//! has no I/O, source-span lookup, process effects, or emitter-state mutation; it only allocates
//! the returned strings and argument vector. No source or target code is executed here.

use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirExpression, HirExpressionKind};

/// Issue slug for a reduction carrying binder-conversion fields.
///
/// Distinct from the shared unsupported-construct family so consumers can
/// select this refusal and so the carried-field gate stays one identity across
/// dispatch and every specialization entry.
pub(crate) const REDUCTION_PRELUDE_ISSUE: &str = "c_reduction_prelude_unsupported";

/// The named refusal for a reduction carrying binder-conversion fields: an
/// ordered prelude or a raw source-element binding.
///
/// The reduction dispatch calls this before choosing a specialization, and
/// every independently reachable specialization entry calls it again, so no
/// entry can silently drop the carried fields when another guard is removed.
/// A reduction carrying neither returns `None` and emission proceeds.
#[must_use]
pub(crate) fn reduction_binder_conversion_refusal_if_carried(
    expr: &HirExpression,
) -> Option<CodegenError> {
    let HirExpressionKind::Reduction {
        lockstep,
        prelude,
        raw_binding,
        ..
    } = &expr.kind
    else {
        return None;
    };
    (!prelude.is_empty()
        || raw_binding.is_some()
        || lockstep.iter().any(|extra| extra.raw_binding.is_some()))
    .then_some(reduction_binder_conversion_refusal())
}

/// The named refusal itself, for call sites that have already matched the
/// carried fields.
#[must_use]
pub(crate) fn reduction_binder_conversion_refusal() -> CodegenError {
    CodegenError::not_yet(
        "reduction binder conversion is not lowered for the C target",
        vec![DiagnosticArg::new("issue", REDUCTION_PRELUDE_ISSUE)],
    )
}

/// Neither C grid callbacks nor the host expression emitter implement this fold.
pub(crate) fn ordered_reduction() -> CodegenError {
    let construct = "ordered thread reduction";
    CodegenError::not_yet(
        format!("unsupported on target c: {construct}"),
        vec![
            DiagnosticArg::new("issue", "ordered_thread_reduction"),
            DiagnosticArg::new("construct", construct),
            DiagnosticArg::new("target", "c"),
        ],
    )
}

/// Issue slug used by this leaf's unsupported-construct errors.
///
/// This identifies the rejection family; `construct` distinguishes individual refusals.
/// Errors propagated from shared gates need not use this slug.
pub(crate) const UNSUPPORTED_ISSUE: &str = "c_target_unsupported";
/// Issue slug for a cycle among constants considered by initialization dependency ordering.
///
/// Distinct from the unsupported-construct family so consumers can select the cycle diagnostic
/// and inspect its `cycle` argument without parsing the human-readable `construct` description.
pub(crate) const CONSTANT_CYCLE_ISSUE: &str = "c_constant_initialization_cycle";

/// Build the named refusal for a cycle in constant initialization dependencies.
///
/// `cycle` is already formatted for display. The ordering walk in `items.rs` joins declaration
/// labels with ` -> ` and repeats the first label at the end to show the closing edge. This helper
/// does not discover or validate the cycle; empty text is accepted and no IDs are resolved here.
///
/// The returned argument order is `issue`, `construct`, `cycle`, `target`, with target fixed to
/// `c`. The cycle text is copied verbatim into `cycle` and prefixed in the message and construct.
/// As with `unsupported`, the caller must propagate the error rather than publish partial output.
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

/// Build a C-target error with a human-readable description and named diagnostic facts.
///
/// This is for errors that are not feature refusals: broken invariants, internal consistency
/// checks, malformed input and type mismatches. A feature refusal uses `impossible` or
/// `not_yet`, which build the same value.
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

/// A feature this crate will never support (language rule, target or ABI limit, or operator
/// ruling).
///
/// Builds exactly the value `unsupported` builds. Each call site states which rule applies.
#[must_use]
pub(crate) fn impossible(construct: &str) -> CodegenError {
    unsupported(construct)
}

/// A valid feature this crate has not implemented yet.
///
/// Builds the value `unsupported` builds, then marks its issue through
/// [`radix_codegen_shared::not_yet_issue`] so the corpus summary classifies the
/// refusal as a gap rather than a permanent limit.
#[must_use]
pub(crate) fn not_yet(construct: &str) -> CodegenError {
    let mut error = unsupported(construct);
    radix_codegen_shared::mark_not_yet(&mut error);
    error
}
