//! Fail closed when source emission reaches a space or point type.

#[cfg(test)]
#[path = "space_loop_gate_test.rs"]
mod tests;

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_target::Target;
use radix_types::{Type, TypeTable};

/// Reject reachable space and point types on source emitters that do not implement them.
///
/// # Errors
/// Returns a target-specific refusal before source emission.
pub fn reject_space_loop(
    hir: &HirModule,
    types: &TypeTable,
    target: Target,
) -> Result<(), CodegenError> {
    if !matches!(
        target,
        Target::HirRust
            | Target::HirC
            | Target::HirGo
            | Target::HirPython
            | Target::HirSwift
            | Target::HirTypeScript
    ) {
        return Ok(());
    }
    struct PointConstructor(bool);
    impl HirVisitor for PointConstructor {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::PointConstruct { .. }) {
                self.0 = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut constructor = PointConstructor(false);
    walk_program(&mut constructor, hir);
    if constructor.0
        || crate::symbolic_int_gate::types_in_hir(hir, types, |ty| {
            matches!(ty, Type::Space(_) | Type::Point(_)).then_some(())
        })
        .is_some()
    {
        return Err(space_loop_unsupported(target));
    }
    Ok(())
}

/// Return the source-target refusal for space and point values.
pub fn space_loop_unsupported(target: Target) -> CodegenError {
    let label = target.as_str();
    CodegenError::not_yet(
        format!("space or point values are not supported on the {label} target"),
        vec![
            DiagnosticArg::new("issue", "space_loop_target_unsupported"),
            DiagnosticArg::new("target", label),
        ],
    )
}
