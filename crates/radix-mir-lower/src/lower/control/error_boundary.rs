//! Error and trap boundaries: raised errors, handled expressions and blocks, trap
//! expressions, and trapped carriers and error stores.

use super::{
    FunctionBuilder, HandlerContext, HirBlock, HirCatch, HirExpression, HirVisitor, LocalBinding, MirAggregateKind,
    MirConstant, MirError, MirLocalDecl, MirOperand, MirPlace, MirTerminatorKind, MirType, Span, TrapCarrier,
    TrapContext, Type, TypeId, handled_body_is_omnia, terminator_successors,
};

impl FunctionBuilder<'_> {
    /// Accept only union members, the union itself, or a proper subunion of it at a
    /// union handler edge. A subunion is delivered by its own representation and widened
    /// into the handler slot on the error edge, exactly like a direct member.
    pub(in crate::lower) fn handler_accepts_error(
        &mut self,
        handler: &HandlerContext,
        error_ty: MirType,
        span: Span,
    ) -> bool {
        if let Type::Union(members) = self.normalized_type(handler.error_ty.semantic_id()) {
            let is_member = |candidate: TypeId| {
                members
                    .iter()
                    .any(|member| self.types.equals(*member, candidate))
            };
            let compatible = self
                .types
                .equals(handler.error_ty.semantic_id(), error_ty.semantic_id())
                || is_member(error_ty.semantic_id())
                || matches!(self.normalized_type(error_ty.semantic_id()), Type::Union(thrown) if !thrown.is_empty()
                    && thrown.iter().all(|candidate| is_member(*candidate)));
            if !compatible {
                self.errors.push(MirError::unsupported(
                    span,
                    "throw into a union handler requires a union member",
                ));
                return false;
            }
        }
        true
    }

    /// Transfer a thrown value to the innermost capture/handler or `ReturnError`.
    ///
    /// Capture depth decides between a trap and a `cape`; a trap stores a wrapped or
    /// raw payload according to its carrier. Successful lowering seals the current
    /// block and returns `None`, never a value operand.
    ///
    /// # Errors
    /// Missing value types/failed payload lowering propagate `None`; an unhandled
    /// throw without a declared alternate-exit type records an unsupported error.
    pub(in crate::lower) fn lower_iace(&mut self, value: &HirExpression, span: Span) -> Option<MirOperand> {
        if let Some(trap) = self.take_innermost_trap() {
            let error_ty = self.expr_ty(value)?;
            let operand = self.lower_transfer_expr(value)?;
            self.store_trapped_error(&trap, operand, error_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(trap.join_block), span);
            return None;
        }

        if let Some(handler) = self.scopes.handlers.last().cloned() {
            let error_ty = self.expr_ty(value)?;
            if !self.handler_accepts_error(&handler, error_ty, span) {
                return None;
            }
            let value = self.lower_transfer_expr(value)?;
            let place = handler.error_place;
            self.assign(place, value, error_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(handler.error_block), span);
            return None;
        }

        if self.signature.error_ty.is_none() {
            self.errors
                .push(MirError::unsupported(span, "iace without a declared alternate-exit type"));
            return None;
        }

        let value = self.lower_transfer_expr(value)?;
        self.terminate_current(MirTerminatorKind::ReturnError(value), span);
        None
    }

    /// Lower a `vacuum` handled expression and return the unit operand.
    /// The catch executes outside its own handler context, so its errors route outward.
    ///
    /// # Errors
    /// Rejects non-`vacuum` results or missing expression types. Block/handler errors
    /// accumulate in the builder even when this returns `Some(Unit)`.
    pub(in crate::lower) fn lower_handled_expr(
        &mut self,
        body: &HirBlock,
        catch: &HirCatch,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) && !self.is_never(ty) {
            self.errors.push(MirError::not_yet(
                expr.span,
                "expression-valued cape handler before value-join MIR lowering",
            ));
            return None;
        }

        self.lower_handled_block(body, catch, expr.span);
        self.current_is_open()
            .then_some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Install a typed `cape` context around `body`, not around the catch itself.
    /// Release body resources before catch execution; join only surviving paths.
    /// A missing catch binding type records an error before creating the context.
    /// Capture depth is a monotonic visitation order shared with traps, not the
    /// current stack length: it orders mixed handler/trap nesting unambiguously.
    pub(super) fn lower_handled_block(&mut self, body: &HirBlock, catch: &HirCatch, span: Span) {
        let Some(error_ty) = catch.binding_ty.map(MirType::semantic) else {
            self.errors
                .push(MirError::missing_type(catch.span, "cape handler binding"));
            return;
        };

        let handler_id = self.fresh_block(catch.body.span);
        let after_id = self.fresh_block(span);
        let handler_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: handler_local,
            name: Some(catch.binding_name),
            ty: error_ty,
            mutable: false,
            span: catch.span,
        });
        let handler_binding = LocalBinding { local: handler_local, ty: error_ty };
        self.bindings.insert(catch.binding_def_id, handler_binding);

        let resource_depth = self.resource_scope_depth();
        self.scopes
            .push_handler(MirPlace::local(handler_local), error_ty, handler_id);
        let omnia = handled_body_is_omnia(body);
        self.open_device_block(omnia, handler_id, MirPlace::local(handler_local), span);
        self.visit_block(body);
        let handler = self.scopes.pop_handler();
        self.close_device_block(span);
        let body_reaches = self.terminate_open_current(MirTerminatorKind::Goto(after_id), span);

        // A handler is entered by a lexical error edge or, when fault delivery is enabled, by
        // the device-block `Enter` marker that names it. With neither, no runtime path reaches
        // the catch: seal it instead of lowering blocks nothing branches to, which would leave
        // MIR validation reporting that they are not reachable from entry.
        let handler_entered = self.blocks.iter().any(|block| {
            block
                .terminator
                .as_ref()
                .is_some_and(|terminator| terminator_successors(&terminator.kind).contains(&handler_id))
        });
        let handler_reaches = if handler_entered || self.context.frozen.callables.fault_delivery {
            self.switch_to(handler_id);
            self.emit_device_handler_exit(catch.span);
            if let Some(handler) = handler.as_ref() {
                // Release preserved body scopes before the catch reads the error.
                self.release_handler_resources(handler, resource_depth, catch.span);
            }
            self.visit_block(&catch.body);
            self.terminate_open_current(MirTerminatorKind::Goto(after_id), catch.span)
        } else {
            self.seal_unreachable(handler_id, catch.span);
            false
        };

        if body_reaches || handler_reaches {
            self.switch_to(after_id);
        } else {
            self.seal_unreachable(after_id, span);
        }
    }

    /// Lower `capta` into a tagged `trapped<R, T>` result temporary.
    /// Normal fallthrough wraps the body's destination as `returned`; captured error
    /// edges write `thrown` to the same result. A join with no incoming path is sealed;
    /// a returned temp operand is then only a construction result, not a reachable read.
    ///
    /// # Errors
    /// Returns `None` for missing result/success types, carrier metadata, or failed
    /// body lowering; unexpected carrier/context state records a validation error.
    pub(in crate::lower) fn lower_trap_expr(&mut self, body: &HirBlock, expr: &HirExpression) -> Option<MirOperand> {
        let mir_ty = self.expr_ty(expr)?;
        let span = expr.span;
        let carrier = self.trapped_carrier(mir_ty, span)?;
        let (trapped_ty, returned_variant) = match &carrier {
            TrapCarrier::Tagged { ty, returned_variant, thrown_variant: _ } => (*ty, *returned_variant),
            TrapCarrier::RawError => {
                self.errors.push(MirError::validation(
                    span,
                    "trapped_carrier returns the tagged carrier for a capta boundary",
                ));
                return None;
            }
        };

        let destination_temp = self.push_temp(trapped_ty, span);
        let destination = MirPlace::temp(destination_temp);
        let join = self.fresh_block(span);
        let success_ty = self.trapped_success_slot(mir_ty, span)?;
        let success_ty = MirType::semantic(success_ty);
        let success_temp = (!self.is_never(success_ty)).then(|| self.push_temp(success_ty, span));
        let resource_depth = self.resource_scope_depth();

        let trap = self
            .scopes
            .next_trap_context(destination.clone(), join, carrier, resource_depth);
        let (body_result, trap) = self.with_trap(trap, |builder| {
            if let Some(success_temp) = success_temp {
                builder.lower_block_to_destination_in_resource_scope(
                    body,
                    MirPlace::temp(success_temp),
                    success_ty,
                    span,
                )
            } else {
                builder.visit_block(body);
                Some(())
            }
        });
        body_result?;
        let Some(trap) = trap else {
            self.errors.push(MirError::validation(
                span,
                "capture trap context was popped before its body finished",
            ));
            return None;
        };

        let body_reaches = self.current_is_open();
        self.drop_inner_resource_scopes(trap.resource_depth);
        if body_reaches {
            let Some(success_temp) = success_temp else {
                self.errors
                    .push(MirError::validation(span, "bottom trap body completed normally"));
                return None;
            };
            let value = MirOperand::Temp(success_temp);
            let returned_fields = self.variant_payload(returned_variant, vec![value], span);
            let wrapped = self.construct_temp(
                MirAggregateKind::EnumVariant(returned_variant),
                returned_fields,
                trapped_ty,
                span,
            );
            self.assign(destination.clone(), wrapped, trapped_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
        }
        if body_reaches || trap.error_paths {
            self.switch_to(join);
        } else {
            self.seal_unreachable(join, span);
        }
        self.current_is_open()
            .then_some(MirOperand::Temp(destination_temp))
    }

    /// Resolve a `trapped<R, T>` application to its `returned`/`thrown` variant IDs.
    /// Requires the matching interner and enum-name map; malformed applications or
    /// missing metadata record an error and return `None`.
    pub(super) fn trapped_carrier(&mut self, ty: MirType, span: Span) -> Option<TrapCarrier> {
        let ty = ty.semantic_id();
        let Type::Applied(base, _) = self.types.get(ty).clone() else {
            self.errors.push(MirError::unsupported(
                span,
                "capta trap result is not the tagged trapped<R, T> application",
            ));
            return None;
        };
        let Type::Enum(trapped_def) = self.types.get(base).clone() else {
            self.errors.push(MirError::unsupported(
                span,
                "capta trap result base is not the builtin trapped genus",
            ));
            return None;
        };
        let Some(interner) = self.context.interner else {
            self.errors.push(MirError::missing_type(
                span,
                "capta trap carrier resolution requires the interner",
            ));
            return None;
        };
        let variant = |name: &'static str| {
            interner.lookup(name).and_then(|symbol| {
                self.context
                    .frozen
                    .enums
                    .enum_variant_by_name
                    .get(&(trapped_def, symbol))
                    .copied()
            })
        };
        let (Some(returned_variant), Some(thrown_variant)) = (variant("returned"), variant("thrown")) else {
            self.errors.push(MirError::unsupported(
                span,
                "capta trap carrier is missing the builtin trapped variant metadata",
            ));
            return None;
        };
        Some(TrapCarrier::Tagged { ty: MirType::semantic(ty), returned_variant, thrown_variant })
    }

    /// Read the first type argument of a trap application, or diagnose a missing slot.
    pub(super) fn trapped_success_slot(&mut self, ty: MirType, span: Span) -> Option<TypeId> {
        let Type::Applied(_, args) = self.types.get(ty.semantic_id()).clone() else {
            self.errors
                .push(MirError::missing_type(span, "capta trap success slot"));
            return None;
        };
        if let Some(radix_types::AppliedArg::Type(success)) = args.first() {
            Some(*success)
        } else {
            self.errors
                .push(MirError::missing_type(span, "capta trap success slot"));
            None
        }
    }

    /// Assign a captured payload according to `trap`'s tagged or raw-error carrier.
    /// `payload_ty` describes the unwrapped value; tagged traps use their carrier type.
    /// Does not jump to the trap join: the caller must emit that edge after the store.
    /// Operands, destination, and variant metadata must belong to this builder.
    pub(in crate::lower) fn store_trapped_error(
        &mut self,
        trap: &TrapContext,
        payload: MirOperand,
        payload_ty: MirType,
        span: Span,
    ) {
        match &trap.carrier {
            TrapCarrier::Tagged { ty, thrown_variant, returned_variant: _ } => {
                let thrown_fields = self.variant_payload(*thrown_variant, vec![payload], span);
                let wrapped =
                    self.construct_temp(MirAggregateKind::EnumVariant(*thrown_variant), thrown_fields, *ty, span);
                self.assign(trap.destination.clone(), wrapped, *ty, span);
            }
            TrapCarrier::RawError => {
                self.assign(trap.destination.clone(), payload, payload_ty, span);
            }
        }
        // Store first: lowering may have allocated `payload` in one of the scopes
        // released on this edge. The destination must own its value before its
        // source storage is cleared.
        self.emit_inner_resource_scope_releases(trap.resource_depth, span);
    }
}

#[cfg(test)]
#[path = "error_boundary_test.rs"]
mod tests;
