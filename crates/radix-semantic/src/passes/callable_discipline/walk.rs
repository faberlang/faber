//! HIR body traversal for authored `static` (`generis`) verification.

use super::StaticVerifier;
use super::alloc::{
    StaticExprAction, classify_static_expr, func_sig_from_type, unmarked_copy_local_type,
};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirLocal, HirStatement, HirStatementKind,
};
use radix_lexer::Span;

impl HirVisitor for StaticVerifier<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        let prev_static = self.in_static;
        self.in_static |= block.discipline.r#static;
        walk_block(self, block);
        self.in_static = prev_static;
    }

    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(local_ty) = local.ty {
            self.binding_types.insert(local.def_id, local_ty);
        }
        if self.in_static {
            if let Some(copy_ty) = unmarked_copy_local_type(local, self.types) {
                let span = local
                    .init
                    .as_ref()
                    .map_or(Span::default(), |init| init.span);
                self.check_allocating_type(copy_ty, span);
            }
            if let Some(local_ty) = local.ty
                && let Some(init) = &local.init
            {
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
                    .and_then(|ty| func_sig_from_type(ty, self.types).map(|sig| sig.ret))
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
        match classify_static_expr(expr, self.types) {
            StaticExprAction::Allocating(ty) => self.check_allocating_type(ty, expr.span),
            StaticExprAction::DirectAllocating(ty) => {
                self.check_direct_allocating_type(ty, expr.span);
            }
            StaticExprAction::AllocatingFamily(family) => {
                self.report_allocation(family, expr.span);
            }
            StaticExprAction::Assign { target, value } => {
                if let Some(target_ty) = target.ty {
                    self.check_interface_boxing(target_ty, value, value.span);
                }
            }
            StaticExprAction::Call { callee, args } => {
                self.check_call_target(callee, args, expr.span);
            }
            StaticExprAction::MethodCall {
                receiver,
                method,
                type_arg_count,
                args,
                result_ty,
            } => {
                self.check_method_call_target(
                    receiver,
                    method,
                    type_arg_count,
                    args,
                    result_ty,
                    expr.span,
                );
            }
            StaticExprAction::None => {}
        }
    }
}
