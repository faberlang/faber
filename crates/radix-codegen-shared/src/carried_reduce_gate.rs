//! Carried-state reduction (`reduce <head> with <init> as <carry> { ... }`)
//! target admission gate.
//!
//! `Target::HirFhir` (analyzed HIR artifact) and `Target::HirFaber` (Faber
//! re-emitter, Part 3 `prior work`) admit carried reductions, and MIR targets
//! (`Target::Mir*`) proceed to `radix-mir-lower`. Rust, Python, TypeScript, Go, Swift and C qualify
//! supported carried forms in their emitters; other source-language targets refuse by name.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program, walk_stmt};
use radix_hir::{HirExpression, HirExpressionKind, HirModule, HirStatement, HirStatementKind};
use radix_target::Target;

const ISSUE: &str = "reducta_carry_target_unsupported";

/// Return whether `target` bypasses the HIR source-emitter refusal.
///
/// `Target::HirFhir` serializes analyzed HIR directly, `Target::HirFaber`
/// re-emits the authored carried form, and MIR targets proceed to
/// `radix-mir-lower`, and Rust, Python, TypeScript, Go, Swift and C check individual forms in their emitters.
/// Other source-language targets refuse here.
fn target_bypasses_source_refusal(target: Target) -> bool {
    !target.is_source_language()
        || matches!(
            target,
            Target::HirRust
                | Target::HirPython
                | Target::HirTypeScript
                | Target::HirGo
                | Target::HirC
        )
        || target.supports_swift_range_reduction_lockstep()
}

/// Build the named refusal for a carried-state reduction on an unsupported source target.
#[must_use]
pub fn carried_reduce_target_unsupported(target: Target) -> CodegenError {
    carried_reduce_target_unsupported_named(target.as_str())
}

/// Build the named refusal for a carried-state reduction using an explicit target label.
#[must_use]
pub fn carried_reduce_target_unsupported_named(target: &str) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "carried-state reduction is not supported on the {target} target: \
             this target has no carried-state reduction emitter"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("target", target.to_owned()),
        ],
    )
}

/// Build the named refusal for an internal fused shaped comparison on an unsupported source target.
#[must_use]
pub fn shaped_compare_target_unsupported_named(target: &str) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "fused shaped comparison is not supported on the {target} target: \
             this target has no shaped comparison emitter"
        ),
        vec![
            DiagnosticArg::new("issue", "shaped_compare_target_unsupported"),
            DiagnosticArg::new("target", target.to_owned()),
        ],
    )
}

/// Refuse an authored shaped conversion on an executable source target.
#[must_use]
pub fn shaped_conversion_target_unsupported_named(target: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("shaped conversion execution is not supported on the {target} target"),
        vec![
            DiagnosticArg::new("issue", "shaped_conversion_target_unsupported"),
            DiagnosticArg::new("target", target.to_owned()),
        ],
    )
}

/// Refuse a coordinate-targeted `break`/`continue` on a target without lowering support.
#[must_use]
pub fn targeted_control_target_unsupported_named(target: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("targeted loop control is not supported on the {target} target"),
        vec![
            DiagnosticArg::new("issue", "targeted_control_target_unsupported"),
            DiagnosticArg::new("target", target.to_owned()),
        ],
    )
}

/// Reject carried-state reduction nodes on source emitters that do not support them.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `reducta_carry_target_unsupported` (wrapped
/// as `reducta_carry_target_unsupported_not_yet` by `CodegenError::not_yet`) and the
/// target's canonical CLI spelling when a `CarriedReduce`, `ReduceNext`, or `ReduceStop` node
/// is present on an unsupported target.
pub fn reject_carried_reduce(hir: &HirModule, target: Target) -> Result<(), CodegenError> {
    if target_bypasses_source_refusal(target) {
        return Ok(());
    }
    reject_carried_reduce_named(hir, target.as_str())
}

/// Reject carried-state reduction nodes unconditionally using a caller-supplied target label.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `reducta_carry_target_unsupported_not_yet` when
/// any `CarriedReduce`, `ReduceNext`, or `ReduceStop` node appears in `hir`.
pub fn reject_carried_reduce_named(hir: &HirModule, target: &str) -> Result<(), CodegenError> {
    struct Gate {
        found: bool,
    }
    impl HirVisitor for Gate {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.found {
                return;
            }
            if matches!(
                stmt.kind,
                HirStatementKind::ReduceNext(_) | HirStatementKind::ReduceStop
            ) {
                self.found = true;
                return;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(expr.kind, HirExpressionKind::CarriedReduce { .. }) {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut gate = Gate { found: false };
    walk_program(&mut gate, hir);
    if gate.found {
        return Err(carried_reduce_target_unsupported_named(target));
    }
    Ok(())
}

#[cfg(test)]
#[path = "carried_reduce_gate_test.rs"]
mod tests;
