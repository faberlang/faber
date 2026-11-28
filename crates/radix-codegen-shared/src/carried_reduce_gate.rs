//! Carried-state reduction (`reduce <head> with <init> as <carry> { ... }`)
//! target admission gate.
//!
//! Part 2 of #408 admits `Target::HirFhir` (analyzed HIR artifact) and leaves
//! MIR targets (`Target::Mir*`) to refuse in `radix-mir-lower` with
//! `reducta_carry_not_lowered`. Every HIR source emitter — including
//! `Target::HirFaber` until Part 3 (`#2124`) lands — refuses carried reductions
//! by name (`reducta_carry_target_unsupported`).

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program, walk_stmt};
use radix_hir::{HirExpression, HirExpressionKind, HirModule, HirStatement, HirStatementKind};
use radix_target::Target;

const ISSUE: &str = "reducta_carry_target_unsupported";

/// Return whether `target` bypasses the HIR source-emitter refusal.
///
/// `Target::HirFhir` serializes analyzed HIR directly; MIR targets proceed to
/// `radix-mir-lower`, which owns `reducta_carry_not_lowered`. Source-language
/// targets and `Target::HirFaber` (until Part 3) refuse here.
fn target_bypasses_source_refusal(target: Target) -> bool {
    !target.is_source_language() && target != Target::HirFaber
}

/// Build the named refusal for a carried-state reduction on an unsupported source target.
#[must_use]
pub fn carried_reduce_target_unsupported(target: Target) -> CodegenError {
    carried_reduce_target_unsupported_named(&format!("{target:?}"))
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

/// Reject carried-state reduction nodes on source emitters that do not support them.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `reducta_carry_target_unsupported` (wrapped
/// as `reducta_carry_target_unsupported_not_yet` by `CodegenError::not_yet`) and the
/// target's debug spelling when a `CarriedReduce`, `ReduceNext`, or `ReduceStop` node
/// is present on an unsupported target.
pub fn reject_carried_reduce(hir: &HirModule, target: Target) -> Result<(), CodegenError> {
    if target_bypasses_source_refusal(target) {
        return Ok(());
    }
    reject_carried_reduce_named(hir, &format!("{target:?}"))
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
