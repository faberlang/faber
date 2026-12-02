//! Reduction binder-conversion (`reducta ... sit x ↦ T`) target admission gate.
//!
//! Source targets that execute a reduction binder-conversion prelude before the
//! filter and body admit the HIR representation. Targets without that lowering
//! refuse it by name here instead of emitting the raw element under the authored
//! binder's name. Rust, Go, C, Fortran, and Pascal own their behavior in their
//! emitters; non-source targets serialize or lower the representation directly.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_target::Target;

const ISSUE: &str = "reduction_binder_conversion_target_unsupported";

/// Return whether `target` bypasses the shared source-emitter refusal.
fn target_bypasses_source_refusal(target: Target) -> bool {
    !target.is_source_language() || target.handles_reduction_binder_conversion()
}

/// Build the named refusal for a reduction binder conversion on an unsupported source target.
#[must_use]
pub fn reduction_binder_conversion_target_unsupported(target: Target) -> CodegenError {
    reduction_binder_conversion_target_unsupported_named(&format!("{target:?}"))
}

/// Build the named refusal using an explicit target label.
#[must_use]
pub fn reduction_binder_conversion_target_unsupported_named(target: &str) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "reduction binder conversion is not supported on the {target} target: \
             this target has no reduction binder-conversion prelude emitter"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("target", target.to_owned()),
        ],
    )
}

/// Reject reduction binder-conversion preludes on source emitters that ignore them.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue
/// `reduction_binder_conversion_target_unsupported` (wrapped as
/// `reduction_binder_conversion_target_unsupported_not_yet` by
/// `CodegenError::not_yet`) when a reduction carries a prelude, a raw element
/// binding, or a lockstep raw element binding on an unsupported target.
pub fn reject_reduction_binder_conversion(
    hir: &HirModule,
    target: Target,
) -> Result<(), CodegenError> {
    if target_bypasses_source_refusal(target) {
        return Ok(());
    }
    reject_reduction_binder_conversion_named(hir, &format!("{target:?}"))
}

/// Reject reduction binder-conversion preludes unconditionally using a caller-supplied target label.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue
/// `reduction_binder_conversion_target_unsupported_not_yet` when any reduction
/// in `hir` carries a prelude, raw element binding, or lockstep raw element binding.
pub fn reject_reduction_binder_conversion_named(
    hir: &HirModule,
    target: &str,
) -> Result<(), CodegenError> {
    struct Gate {
        found: bool,
    }
    impl HirVisitor for Gate {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if let HirExpressionKind::Reduction {
                prelude,
                raw_binding,
                lockstep,
                ..
            } = &expr.kind
                && (!prelude.is_empty()
                    || raw_binding.is_some()
                    || lockstep.iter().any(|step| step.raw_binding.is_some()))
            {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut gate = Gate { found: false };
    walk_program(&mut gate, hir);
    if gate.found {
        return Err(reduction_binder_conversion_target_unsupported_named(target));
    }
    Ok(())
}

#[cfg(test)]
#[path = "reduction_binder_conversion_gate_test.rs"]
mod tests;
