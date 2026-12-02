//! HIR body traversal for authored `static` (`generis`) verification.

use super::StaticVerifier;
use crate::AccessMarker;
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    HirArgMarker, HirBinOp, HirExpression, HirExpressionKind, HirLocal, HirNonNullKind,
    HirOptionalChainKind, HirStatement, HirStatementKind,
};
use radix_lexer::Span;

impl HirVisitor for StaticVerifier<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(local_ty) = local.ty {
            self.binding_types.insert(local.def_id, local_ty);
        }
        if self.in_static
            && let Some(local_ty) = local.ty
        {
            let init_is_copy_marked = local.init.as_ref().is_some_and(|init| {
                matches!(
                    init.kind,
                    HirExpressionKind::Marked {
                        marker: HirArgMarker::Copy,
                        ..
                    }
                )
            });
            if self.types.peel_access_marker(local_ty).0 == Some(AccessMarker::Copy)
                && !init_is_copy_marked
            {
                let span = local
                    .init
                    .as_ref()
                    .map_or(Span::default(), |init| init.span);
                self.check_allocating_type(local_ty, span);
            }
            if let Some(init) = &local.init {
                self.check_interface_boxing(local_ty, init, init.span);
            }
        }
        walk_local(self, local);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.in_static
            && let HirStatementKind::Return(Some(expr)) = &stmt.kind
            && let Some(ret_ty) = self.current_return_ty
        {
            self.check_interface_boxing(ret_ty, expr, expr.span);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Closure(params, ret_ty, _, body) = &expr.kind {
            for param in params {
                self.binding_types.insert(param.def_id, param.ty);
            }
            let discipline = self
                .authored
                .closures
                .get(&expr.id)
                .copied()
                .unwrap_or_default();
            let conflicts = discipline.static_signature_conflicts();
            self.report_signature_conflicts(discipline, expr.span);
            if self.in_static && discipline.is_capturing && !conflicts.capture {
                self.report(DiagnosticId::StaticCaptureForbidden, expr.span);
            }

            let closure_ret_ty = ret_ty.or_else(|| {
                expr.ty
                    .and_then(|ty| self.func_sig_from_type(ty).map(|sig| sig.ret))
            });
            let prev_static = self.in_static;
            let prev_return_ty = self.current_return_ty;
            self.in_static = discipline.is_static;
            self.current_return_ty = closure_ret_ty;
            if self.in_static
                && let Some(expected_ret) = self.current_return_ty
            {
                if let HirExpressionKind::Block(block) = &body.kind {
                    if let Some(tail) = &block.expr {
                        self.check_interface_boxing(expected_ret, tail, tail.span);
                    }
                } else {
                    self.check_interface_boxing(expected_ret, body, body.span);
                }
            }
            self.visit_expr(body);
            self.in_static = prev_static;
            self.current_return_ty = prev_return_ty;
            return;
        }

        if self.in_static {
            self.check_static_expr(expr);
        }

        walk_expr(self, expr);
    }
}

impl StaticVerifier<'_> {
    fn check_static_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::FormatCall(..)
            | HirExpressionKind::Format { .. }
            | HirExpressionKind::Literal(_)
            | HirExpressionKind::Empty
            | HirExpressionKind::Array(_)
            | HirExpressionKind::Struct(..)
            | HirExpressionKind::Tuple(..)
            | HirExpressionKind::Sort { .. }
            | HirExpressionKind::Conversion { .. }
            | HirExpressionKind::Widen { .. }
            | HirExpressionKind::Unary(_, _) => {
                if let Some(ty) = expr.ty {
                    self.check_allocating_type(ty, expr.span);
                }
            }
            HirExpressionKind::Ascribe { target, .. } => {
                self.check_allocating_type(expr.ty.unwrap_or(*target), expr.span);
            }
            HirExpressionKind::ConversionAssign { target, .. } => {
                if let Some(ty) = expr.ty.or(target.ty) {
                    self.check_allocating_type(ty, expr.span);
                }
            }
            HirExpressionKind::Binary(op, _, _) if !matches!(op, HirBinOp::Coalesce) => {
                if let Some(ty) = expr.ty {
                    self.check_allocating_type(ty, expr.span);
                }
            }
            HirExpressionKind::Marked {
                marker: HirArgMarker::Copy,
                expr: inner,
            } => {
                if let Some(ty) = expr.ty.or(inner.ty) {
                    self.check_allocating_type(ty, expr.span);
                }
            }
            HirExpressionKind::CopyInto { target, value } => {
                if let Some(ty) = target.ty.or(value.ty) {
                    self.check_allocating_type(ty, expr.span);
                }
            }
            HirExpressionKind::Assign(target, value) => {
                if let Some(target_ty) = target.ty {
                    self.check_interface_boxing(target_ty, value, value.span);
                }
            }
            HirExpressionKind::Call(callee, _, args, _)
            | HirExpressionKind::OptionalChain(callee, HirOptionalChainKind::Call(args))
            | HirExpressionKind::NonNull(callee, HirNonNullKind::Call(args)) => {
                self.check_call_target(callee, args, expr.span);
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.check_method_call_target(receiver, *method, args, expr.span);
            }
            _ => {}
        }
    }
}
