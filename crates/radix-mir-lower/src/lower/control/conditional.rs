//! Conditionals: `si` statements, handled conditionals, and conditionals into a
//! destination.

use super::{
    FunctionBuilder, HandlerContext, HirBlock, HirCape, HirExpression, HirExpressionLoweringVisitor, HirVisitor,
    LocalBinding, MirError, MirLocalDecl, MirPlace, MirTerminatorKind, MirType, Span,
};

impl FunctionBuilder<'_> {
    /// Lower a conditional for effects, with an optional then-handler and else block.
    /// Without an else, the false edge reaches the join. Only live arm exits join;
    /// when both arms terminate, the join is sealed. Condition/visitor failures are
    /// recorded in builder state; this helper has no separate success result.
    pub(in crate::lower) fn lower_si_stmt(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCape>,
        else_block: Option<&HirBlock>,
        span: Span,
    ) {
        if let Some(catch) = then_catch {
            self.lower_handled_si_stmt(cond, then_block, catch, else_block, span);
            return;
        }

        let Some(condition) = self.lower_expr_value(cond) else {
            return;
        };

        let then_id = self.fresh_block(then_block.span);
        let (else_id, join_id) = if let Some(block) = else_block {
            let else_id = self.fresh_block(block.span);
            let join_id = self.fresh_block(span);
            (else_id, join_id)
        } else {
            let join_id = self.fresh_block(span);
            (join_id, join_id)
        };

        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
            span,
        );

        self.switch_to(then_id);
        let floors = self.guard_floors.len();
        self.record_guard_floors(cond);
        self.visit_block(then_block);
        self.guard_floors.truncate(floors);
        let then_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        let else_reaches = if let Some(block) = else_block {
            self.switch_to(else_id);
            self.visit_block(block);
            self.terminate_open_current(MirTerminatorKind::Goto(join_id), span)
        } else {
            true
        };

        if then_reaches || else_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
    }

    /// Handle errors from the condition and then arm, but not the else/catch arms.
    /// The false edge closes its device region separately; catch entry releases
    /// then-scope resources before reading the payload. Missing binding types or
    /// condition failures accumulate errors rather than returning a value.
    pub(super) fn lower_handled_si_stmt(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        catch: &HirCape,
        else_block: Option<&HirBlock>,
        span: Span,
    ) {
        let Some(error_ty) = catch.binding_ty.map(MirType::semantic) else {
            self.errors
                .push(MirError::missing_type(catch.span, "cape handler binding"));
            return;
        };

        let then_id = self.fresh_block(then_block.span);
        let (else_id, join_id) = if let Some(block) = else_block {
            let else_id = self.fresh_block(block.span);
            let join_id = self.fresh_block(span);
            (else_id, join_id)
        } else {
            let join_id = self.fresh_block(span);
            (join_id, join_id)
        };
        let handler_id = self.fresh_block(catch.body.span);

        let handler_local = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: handler_local,
            name: Some(catch.binding_name),
            ty: error_ty,
            mutable: false,
            span: catch.span,
        });
        self.bindings
            .insert(catch.binding_def_id, LocalBinding { local: handler_local, ty: error_ty });

        self.capture_depth += 1;
        let resource_depth = self.resource_scope_depth();
        self.handlers.push(HandlerContext {
            error_place: MirPlace::local(handler_local),
            error_ty,
            error_block: handler_id,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth: self.capture_depth,
        });
        self.open_device_block(false, handler_id, MirPlace::local(handler_local), span);
        let Some(condition) = self.lower_expr_value(cond) else {
            self.handlers.pop();
            self.close_device_block(span);
            self.seal_unreachable(handler_id, catch.span);
            self.switch_to(join_id);
            return;
        };

        // The false edge leaves the device region without executing the then arm.
        let else_edge = if self.context.fault_delivery {
            self.fresh_block(span)
        } else {
            else_id
        };
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_edge },
            span,
        );
        if else_edge != else_id {
            self.switch_to(else_edge);
            self.emit_device_marker(radix_mir::MirDeviceBlockOp::Exit { error_edge: false }, Vec::new(), span);
            self.terminate_current(MirTerminatorKind::Goto(else_id), span);
        }

        self.switch_to(then_id);
        self.visit_block(then_block);
        let handler = self.handlers.pop();
        self.close_device_block(span);
        let then_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        self.switch_to(handler_id);
        self.emit_device_handler_exit(catch.span);
        if let Some(handler) = handler.as_ref() {
            // Release then-scope resources before catch payload access.
            self.release_handler_resources(handler, resource_depth, catch.span);
        }
        self.visit_block(&catch.body);
        let handler_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), catch.span);

        let else_reaches = if let Some(block) = else_block {
            self.switch_to(else_id);
            self.visit_block(block);
            self.terminate_open_current(MirTerminatorKind::Goto(join_id), span)
        } else {
            true
        };

        if then_reaches || handler_reaches || else_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
    }

    /// Join conditional values through caller-provided storage of type `ty`.
    /// Tensor/register masks delegate to select lowering rather than scalar branches.
    /// Only surviving arms store; divergence does not initialize the destination.
    ///
    /// # Errors
    /// Missing `else_block` is rejected, never treated as an implicit value.
    /// Condition, select, or arm failures return `None` with partial mutation retained.
    pub(in crate::lower) fn lower_si_to_destination(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        else_block: Option<&HirBlock>,
        destination: MirPlace,
        ty: MirType,
        span: Span,
    ) -> Option<()> {
        let Some(else_block) = else_block else {
            self.errors
                .push(MirError::unsupported(span, "expression-valued si without secus destination"));
            return None;
        };

        if self.is_tensor_select(cond) {
            return self.lower_tensor_select(cond, then_block, else_block, destination, ty, span);
        }
        if self.is_register_select(cond) {
            return self.lower_register_select(cond, (then_block, else_block), destination, ty, span);
        }
        let condition = self.lower_expr_value(cond)?;
        let then_id = self.fresh_block(then_block.span);
        let else_id = self.fresh_block(else_block.span);
        let join_id = self.fresh_block(span);

        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
            span,
        );

        self.switch_to(then_id);
        self.lower_block_to_destination(then_block, destination.clone(), ty, then_block.span)?;
        let then_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        self.switch_to(else_id);
        self.lower_block_to_destination(else_block, destination, ty, else_block.span)?;
        let else_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        if then_reaches || else_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }

        Some(())
    }
}
