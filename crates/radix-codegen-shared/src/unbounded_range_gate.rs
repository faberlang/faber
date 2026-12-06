//! Unbounded range loop (`for ∞` / `for range start ‥ ±∞`) target admission gate.
//!
//! FHIR, Faber, Rust, C, Go, Python, TypeScript, and the MIR targets natively
//! support unbounded host range loops; [`Target::supports_unbounded_range_loop`]
//! holds that admission policy. Remaining HIR source emitters fail closed by
//! name until their emitters add native lowering.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_target::Target;

const ISSUE: &str = "unbounded_range_loop_target_unsupported";

#[cfg(test)]
#[path = "unbounded_range_gate_test.rs"]
mod tests;

/// Reject unbounded `±∞` range loops on HIR source emitters without native support.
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
        found: bool,
    }
    impl HirVisitor for Gate {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(&expr.kind, HirExpressionKind::For { iter, .. } if radix_hir::is_unbounded_intervallum(iter))
            {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut gate = Gate { found: false };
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
