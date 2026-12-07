//! Unbounded range loop (`for ∞` / `for range start ‥ ±∞`) target admission gate.
//!
//! FHIR, Faber, Rust, C, Go, Python, TypeScript, and the MIR targets natively
//! support unbounded host range loops; [`Target::supports_unbounded_range_loop`]
//! holds that admission policy. Swift also admits implied-zero, stepless loops
//! whose binder is unused. Other shapes on remaining emitters fail closed.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_target::Target;

const ISSUE: &str = "unbounded_range_loop_target_unsupported";

fn binding_used(
    binding: radix_hir::DefId,
    body: &radix_hir::HirBlock,
    guard: Option<&radix_hir::HirLoopGuard>,
    filter: Option<&HirExpression>,
) -> bool {
    struct Uses {
        binding: radix_hir::DefId,
        found: bool,
    }
    impl HirVisitor for Uses {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Path(id) if *id == self.binding) {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut uses = Uses {
        binding,
        found: false,
    };
    radix_hir::visit::walk_block(&mut uses, body);
    if let Some(guard) = guard {
        uses.visit_expr(&guard.cond);
    }
    if let Some(filter) = filter {
        uses.visit_expr(filter);
    }
    uses.found
}

#[cfg(test)]
#[path = "unbounded_range_gate_test.rs"]
mod tests;

/// Reject unsupported unbounded `±∞` range loops on HIR source emitters.
/// Swift admits the counterless implied-zero form separately.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `unbounded_range_loop_target_unsupported_not_yet`
/// and the target's debug spelling when an unbounded `Intervallum` loop appears on
/// an unsupported source target.
pub fn reject_unbounded_range_loop(hir: &HirModule, target: Target) -> Result<(), CodegenError> {
    if target.supports_unbounded_range_loop() {
        return Ok(());
    }
    struct Gate {
        target: Target,
        found: bool,
    }
    impl HirVisitor for Gate {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if let HirExpressionKind::For {
                iter,
                binding,
                body,
                guard,
                filter,
                filum,
                coordinates,
                ..
            } = &expr.kind
                && radix_hir::is_unbounded_intervallum(iter)
            {
                // Swift can erase the counter only when the implied-zero walk
                // has no authored step and its binding is unused, including in
                // loop guards. Other shapes keep the existing named refusal.
                let simple = self.target.is_swift()
                    && filum.is_none()
                    && coordinates.is_empty()
                    && matches!(
                        &iter.kind,
                        HirExpressionKind::Range {
                            implied_start: true,
                            step: None,
                            ..
                        }
                    )
                    && !binding_used(*binding, body, guard.as_ref(), filter.as_deref());
                if !simple {
                    self.found = true;
                    return;
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut gate = Gate {
        target,
        found: false,
    };
    walk_program(&mut gate, hir);
    if !gate.found {
        return Ok(());
    }
    let label = format!("{target:?}");
    Err(CodegenError::not_yet(
        format!(
            "unbounded range loop is not supported on the {label} target: \
             this target has no unbounded range loop emitter"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("target", label),
        ],
    ))
}
