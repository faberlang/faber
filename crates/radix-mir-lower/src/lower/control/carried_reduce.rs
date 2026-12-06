//! Carried-state reduction lowering: `CarriedReduce`, `ReduceNext`, and `ReduceStop`.
//!
//! Lowers `reduce <head> with <init> as <carry> [let …] { … }` as an inline CFG fold without
//! allocating a closure. The state slot is initialized once before the loop nest and bound to
//! `carry`. `ReduceNext` stores the replacement into the state slot, releases scopes opened inside
//! the innermost nest loop, and continues that loop's `perge_target`. `ReduceStop` releases scopes
//! opened inside the reduction and exits directly to the reduction's exit block, where the state
//! slot holds the last accepted value.

use super::{
    CarriedReduceContext, FunctionBuilder, HirExpression, HirExpressionKind, HirExpressionLoweringVisitor, HirId,
    HirStatementKind, LocalBinding, MirError, MirLocalDecl, MirOperand, MirPlace, MirTerminatorKind, MirType, Span,
};

/// Collect the HIR id(s) of the innermost loop expression(s) inside a `CarriedReduce` nest.
///
/// Ordinary comma nests yield a single loop id. When an outer layer is an unrolled `IteraCampi`,
/// each field step clones the inner loop with a fresh HIR id, so every step's innermost loop id
/// is collected.
fn collect_carried_innermost_loop_ids(expr: &HirExpression, levels: usize, out: &mut Vec<HirId>) {
    if levels == 0 {
        return;
    }
    if levels == 1 {
        if matches!(
            expr.kind,
            HirExpressionKind::For { .. }
                | HirExpressionKind::ForLockstep { .. }
                | HirExpressionKind::ForRange { .. }
                | HirExpressionKind::ForFields { .. }
        ) {
            out.push(expr.id);
        }
        return;
    }
    match &expr.kind {
        HirExpressionKind::For { body, .. }
        | HirExpressionKind::ForLockstep { body, .. }
        | HirExpressionKind::ForRange { body, .. } => {
            if let Some(next) = last_expr_stmt(body) {
                collect_carried_innermost_loop_ids(next, levels - 1, out);
            }
        }
        HirExpressionKind::ForFields { authored_body, steps, .. } => {
            if steps.is_empty() {
                if let Some(next) = last_expr_stmt(authored_body) {
                    collect_carried_innermost_loop_ids(next, levels - 1, out);
                }
            } else {
                for step in steps {
                    if let Some(next) = last_expr_stmt(&step.body) {
                        collect_carried_innermost_loop_ids(next, levels - 1, out);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Find the inner loop expression emitted at the end of an outer nested loop's body block.
fn last_expr_stmt(block: &radix_hir::HirBlock) -> Option<&HirExpression> {
    match &block.statements.last()?.kind {
        HirStatementKind::Expr(inner) => Some(inner),
        _ => None,
    }
}

impl FunctionBuilder<'_> {
    /// Lower a carried-state reduction into an inline CFG fold over its loop nest.
    ///
    /// Allocates one mutable state slot initialized from `init`, binds `carry` to that slot,
    /// pushes a [`CarriedReduceContext`], lowers `nest`, and reads the state slot at the exit
    /// block. Faults propagate through the enclosing handler/error edges without producing a
    /// final state.
    pub(in crate::lower) fn lower_carried_reduce_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::CarriedReduce { .. } = &expr.kind else {
            return None;
        };
        // Device bodies lower the same inline fold: a single-lane kernel branches on device
        // data serially, and lockstep sources read their elements through one linear tensor
        // index, so the fold needs no separate device admission.
        self.lower_carried_reduce_fold(expr)
    }

    /// Build the inline fold after the caller has established backend admission.
    fn lower_carried_reduce_fold(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::CarriedReduce { init, carry, state_ty, levels, nest } = &expr.kind else {
            return None;
        };
        let span = expr.span;
        let Some(state_ty_id) = state_ty.or(expr.ty) else {
            self.errors
                .push(MirError::missing_type(span, "carried reduction state"));
            return None;
        };
        let state_ty = MirType::semantic(self.types.peel_access_marker(state_ty_id).1);
        let mut innermost_loop_ids = Vec::new();
        collect_carried_innermost_loop_ids(nest, *levels, &mut innermost_loop_ids);
        if innermost_loop_ids.is_empty() {
            self.errors
                .push(MirError::validation(span, "carried reduction nest has no innermost loop"));
            return None;
        }

        let state_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: state_local,
            name: Some(carry.1),
            ty: state_ty,
            mutable: true,
            span,
        });
        self.lower_carried_state_store(init, MirPlace::local(state_local), state_ty, span)?;
        if !self.current_is_open() {
            return None;
        }
        self.bindings
            .insert(carry.0, LocalBinding { local: state_local, ty: state_ty });
        self.record_resource_local(carry.0);

        let exit_block = self.fresh_block(span);
        let entry_breakables_len = self.scopes.breakables.len();
        let entry_resource_depth = self.scopes.resource_scopes.len();

        self.scopes.carried_reduces.push(CarriedReduceContext {
            state_local,
            state_ty,
            exit_block,
            entry_breakables_len,
            entry_resource_depth,
            innermost_loop_ids,
            stop_used: false,
            range: None,
        });
        let nest_result = self.lower_expr_value(nest);
        let context = self.scopes.carried_reduces.pop();
        nest_result?;
        let Some(context) = context else {
            self.errors.push(MirError::validation(
                span,
                "carried reduction context was popped before its nest finished",
            ));
            return None;
        };

        if let Some(range) = context.range {
            self.scopes.carried_ranges.push(range);
        }
        let normal_reaches = self.terminate_open_current(MirTerminatorKind::Goto(exit_block), span);
        if normal_reaches || context.stop_used {
            self.switch_to(exit_block);
        } else {
            self.seal_unreachable(exit_block, span);
        }
        Some(MirOperand::Place(MirPlace::local(state_local)))
    }

    /// Lower `ReduceNext(value)`: store the next carried state, release inner scopes down to the
    /// innermost nest loop, and jump to that loop's `perge_target`.
    pub(in crate::lower) fn lower_reduce_next(&mut self, value: &HirExpression, span: Span) {
        let Some(frame) = self.scopes.carried_reduces.last().cloned() else {
            self.errors
                .push(MirError::unsupported(span, "reduce next outside a carried reduction"));
            return;
        };
        let Some(loop_index) = self.scopes.breakables.iter().rposition(|ctx| {
            ctx.hir_id
                .is_some_and(|id| frame.innermost_loop_ids.contains(&id))
        }) else {
            self.errors.push(MirError::validation(
                span,
                "reduce next without an active carried reduction loop",
            ));
            return;
        };
        let loop_ctx = self.scopes.breakables[loop_index];
        let Some(perge_target) = loop_ctx.perge_target else {
            self.errors
                .push(MirError::validation(span, "carried reduction loop has no continue target"));
            return;
        };

        // Store the replacement before releasing body-local scopes so the state slot owns its
        // value before any temporary storage from `value` is released.
        if self
            .lower_carried_state_store(value, MirPlace::local(frame.state_local), frame.state_ty, span)
            .is_none()
        {
            return;
        }
        if !self.current_is_open() {
            return;
        }
        if let Some(block) = self.storage.frontier.current()
            && let Some(range) = self
                .scopes
                .carried_reduces
                .last_mut()
                .and_then(|frame| frame.range.as_mut())
            && range.latch == perge_target
        {
            range.replacements.push(block);
        }
        self.emit_inner_resource_scope_releases(loop_ctx.resource_depth, span);
        self.emit_device_exits_to(loop_index + 1, span);
        self.emit_eligibility_exits_to(loop_index + 1, span);
        self.terminate_current(MirTerminatorKind::Goto(perge_target), span);
    }

    /// Lower `ReduceStop`: release scopes opened inside the active carried reduction and jump to
    /// its exit block, keeping the last accepted state in the state slot.
    pub(in crate::lower) fn lower_reduce_stop(&mut self, span: Span) {
        let Some(frame) = self.scopes.carried_reduces.last_mut() else {
            self.errors
                .push(MirError::unsupported(span, "reduce stop outside a carried reduction"));
            return;
        };
        frame.stop_used = true;
        let exit_block = frame.exit_block;
        let entry_resource_depth = frame.entry_resource_depth;
        let entry_breakables_len = frame.entry_breakables_len;
        // Scopes opened inside the carried nest sit above `entry_breakables_len` (whose outermost
        // nest loop occupies index `entry_breakables_len`, giving depth `entry_breakables_len + 1`).
        self.emit_inner_resource_scope_releases(entry_resource_depth, span);
        self.emit_device_exits_to(entry_breakables_len + 1, span);
        self.emit_eligibility_exits_to(entry_breakables_len + 1, span);
        self.terminate_current(MirTerminatorKind::Goto(exit_block), span);
    }

    /// Store `value` into the carried state slot, applying any shape-store obligation attached to
    /// `value` before assigning.
    fn lower_carried_state_store(
        &mut self,
        value: &HirExpression,
        destination: MirPlace,
        state_ty: MirType,
        span: Span,
    ) -> Option<()> {
        if self.context.shapes.stores.contains_key(&value.id)
            && !matches!(value.kind, HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..))
        {
            let operand = self.lower_expr_value(value)?;
            self.emit_store_shape_check(value.id, operand.clone(), span)?;
            self.assign(destination, operand, state_ty, span);
            return Some(());
        }
        self.lower_expr_to_destination(value, destination, state_ty)
    }
}

#[cfg(test)]
#[path = "carried_reduce_test.rs"]
mod tests;
