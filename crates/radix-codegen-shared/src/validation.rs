//! Recovery-expression rejection at the HIR-to-codegen boundary.
//!
//! Reads a borrowed `HirModule` with the shared HIR visitor; no type arena, interner or analysis
//! side tables are required. The query returns the first visited `Error` expression's source-byte
//! span, and the gate converts its presence into `CodegenError` rather than placeholder output.
//! `radix-module` dispatch and leaf entry points use this before emission.
//!
//! Success proves only the absence of visited recovery expressions, not completed typechecking
//! or target support. The tree is unchanged, diagnostics are returned to the caller, and no I/O
//! or process effects occur. Semantic recovery belongs upstream in `radix-semantic`; the recursive
//! coverage and visit order belong to `radix_hir::visit`.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpressionKind, HirModule};
use radix_lexer::Span;

/// Refuse emission when [`find_error_expr_in_program`] finds a recovery placeholder.
///
/// `Ok(())` establishes only that this traversal found no `HirExpressionKind::Error`.
/// The input need not be typed for this check; callers still own the other codegen prerequisites.
///
/// # Errors
///
/// Returns `CodegenError` if the HIR program contains error recovery expressions
/// that must not reach codegen. The sole named argument is the issue
/// `hir_error_expression_reached_codegen`.
pub fn reject_hir_errors(hir: &HirModule) -> Result<(), CodegenError> {
    if let Some(span) = find_error_expr_in_program(hir) {
        return Err(CodegenError {
            message: format!(
                "cannot generate code from HIR containing error expressions at span {}..{}",
                span.start, span.end
            ),
            args: vec![DiagnosticArg::new(
                "issue",
                "hir_error_expression_reached_codegen",
            )],
        });
    }
    Ok(())
}

/// Return the source-byte span of the first recovery expression in HIR visitor order.
///
/// `None` means no visited expression is `Error`; an empty module therefore returns `None`.
/// Order is structural, not a sort by source position. No source text is needed and the tree is
/// not changed. Once a match is retained, later expressions are not descended into.
#[must_use]
pub fn find_error_expr_in_program(hir: &HirModule) -> Option<Span> {
    struct Finder {
        span: Option<Span>,
    }
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            // Retain the first structural witness; a later recovery node must not replace it.
            if self.span.is_some() {
                return;
            }
            if matches!(expr.kind, HirExpressionKind::Error) {
                self.span = Some(expr.span);
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut f = Finder { span: None };
    radix_hir::visit::walk_program(&mut f, hir);
    f.span
}
