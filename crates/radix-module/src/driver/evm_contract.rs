//! Contract-target admission for analyzed modules carrying a `@ contract` environment.
//!
//! Semantic analysis owns marker validation and the supported field-free contract profile.
//! This file assumes coherent analyzed HIR, its type arena, and its interner, then prevents output
//! consumers from ignoring a selected contract environment. Selection finds the first
//! compiler-owned marker, not proof of valid placement or payload; semantic validation must
//! precede it. Source re-emission and HIR artifact storage may preserve the marker without
//! executing it.
//!
//! Mismatches return structured codegen errors or boxed diagnostics, never a fallback target.
//! No files are written, processes launched, or diagnostics printed here.

use super::{AnalyzedModule, SpannedCodegenError, Target};
use crate::diagnostics::DiagnosticArg;

/// Enforce a contract environment at a consumer that executes or emits code.
/// Generic source analysis and inspection do not call this gate. `analysis` must have passed
/// semantic contract validation. Without a selected contract, every target is accepted; a
/// selected contract accepts `HirFaber` and `HirFhir` only (preserving rather than executing
/// the environment; EVM emission is provided by an external emitter plugin). This does not
/// test availability or mutate the analysis.
///
/// # Errors
/// Returns a boxed codegen-phase error with code `PKG001`, issue `contract_target_mismatch`,
/// and `required = evm` / `target` arguments when the consumer cannot honor the environment.
/// The selected item's span is retained, but file/line/snippet context is absent: callers must
/// attach the originating module's display filename before reporting a cross-file error.
///
/// # Panics
/// Panics if selection encounters an annotation-family symbol outside the analysis interner.
pub fn require_contract_execution_target(
    analysis: &AnalyzedModule,
    target: Target,
) -> Result<(), Box<crate::Diagnostic>> {
    reject_wrong_target(analysis, target).map_err(mismatch_diagnostic)
}

/// Enforce the absence of a contract environment at an artifact builder that
/// cannot honor any contract target: the package Wasm, LLVM and Rust graph
/// builders sit below target dispatch and own no target choice of their own,
/// so a selected contract is always a mismatch. `consumer` is the builder's
/// target spelling, carried by the diagnostic. An analysis without a selected contract succeeds;
/// callers must already have run semantic marker/profile validation. No output or I/O occurs.
///
/// # Errors
/// Returns a boxed `PKG001` codegen error with issue `contract_target_mismatch`, `required = evm`,
/// and `target = consumer` when a contract is selected. The class span is retained without a
/// filename or source-line context. `consumer` is diagnostic text, not parsed or validated as a
/// target; even an empty string is carried as supplied.
///
/// # Panics
/// Panics if selection encounters an annotation-family symbol outside the analysis interner.
pub fn forbid_contract_environment(analysis: &AnalyzedModule, consumer: &str) -> Result<(), Box<crate::Diagnostic>> {
    reject_contract_environment(analysis, consumer).map_err(mismatch_diagnostic)
}

/// Attach the public package diagnostic identity while preserving an available class span.
/// Source filename and line context are not attached here.
fn mismatch_diagnostic(error: SpannedCodegenError) -> Box<crate::Diagnostic> {
    let mut diagnostic = crate::Diagnostic::codegen_error(&error.message)
        .with_bridged_id(crate::diagnostics::DiagnosticId::ContractTargetMismatch)
        .with_args(error.args);
    if let Some(span) = error.span {
        diagnostic = diagnostic.with_span(span);
    }
    Box::new(diagnostic)
}

/// Admit contract-preserving output families before rejecting other consumers.
///
/// Succeeds when there is no selected marker; rejection carries the selected item's HIR span.
pub(super) fn reject_wrong_target(analysis: &AnalyzedModule, target: Target) -> Result<(), SpannedCodegenError> {
    if target == Target::HirFaber || target == Target::HirFhir {
        return Ok(());
    }
    reject_contract_environment(analysis, target.as_str())
}

/// Reject the first selected contract at its class span, without revalidating the marker payload.
fn reject_contract_environment(analysis: &AnalyzedModule, consumer: &str) -> Result<(), SpannedCodegenError> {
    let Some(item) = radix_semantic::evm_contract::selected(&analysis.hir, &analysis.interner) else {
        return Ok(());
    };
    Err(SpannedCodegenError {
        message: "an EVM contract requires the EVM execution target".to_owned(),
        args: vec![
            DiagnosticArg::new("issue", "contract_target_mismatch"),
            DiagnosticArg::new("required", "evm"),
            DiagnosticArg::new("target", consumer),
        ],
        span: Some(item.span),
    })
}

#[cfg(test)]
#[path = "evm_contract_test.rs"]
mod tests;
