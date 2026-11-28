//! Lower conversion routes already selected by semantic typechecking.
//!
//! `expr.rs` sends `Conversio` expressions here when they carry a `HirConversioRoute`:
//! either an `ordo` member table or a registered conversion function. Intrinsic conversions
//! without a route belong to `runtime.rs`; this module never resolves a conversion pair.
//!
//! Source/result types, variant definitions, member-name symbols, and function error types
//! must refer to the builder's matching type arena, interner, and context maps. Member order
//! is preserved: numeric-to-enum conversion selects the first recorded discriminant. Enum
//! outputs use fieldless variant construction, so semantic analysis must have admitted unit
//! variants and complete enum-to-number/text tables before lowering.
//!
//! The output is an operand plus statements and CFG edges in the current `FunctionBuilder`.
//! Equality chains and recovered calls share a result temp across branches; a join with no
//! incoming result path is sealed unreachable. Missing types and unsupported function
//! metadata append `MirError`s. `None` also propagates failed child lowering; malformed route
//! tables are not revalidated here and can return `None` without an additional diagnostic.
//!
//! A numeric-to-enum miss evaluates its recovery only on failure, or routes a `textus` payload
//! through the innermost capture boundary, the function's error return, or a runtime panic.
//! Registered functions use ordinary call lowering. A temporary handler surrounds both
//! source evaluation and a failable call when recovery is present; it is removed before the
//! recovery is lowered, so failures there route outward. These are emitted effects, not calls
//! executed by the compiler: there is no file or process I/O here. Whole-program validation
//! in `lower.rs` precedes MIR consumers.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;
use radix_hir::{HirConversioRoute, HirOrdoRouteMember, HirOrdoRow};

impl FunctionBuilder<'_> {
    /// Emit the analyzed member-table or function route for one conversion site.
    ///
    /// `expr` supplies the result type and diagnostic span; `source` is evaluated by the
    /// selected route. `recovery == None` leaves failures to the active alternate exit.
    /// A recovery is used for numeric-to-enum misses and failable function calls only;
    /// infallible routes ignore it. Returns a result operand; this alone does not guarantee
    /// an open insertion block. The builder's block frontier may change on success or failure.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing facts or failed child lowering. Missing result/source types
    /// and a missing registered function error type record `MirError`s; incomplete member
    /// tables can fail silently. The route's `failable` flag is trusted, not recomputed here.
    pub(super) fn lower_conversio_route(
        &mut self,
        source: &HirExpression,
        route: &HirConversioRoute,
        recovery: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        match route {
            HirConversioRoute::Ordo { row, members } => {
                self.lower_ordo_conversio(source, *row, members, recovery, expr)
            }
            HirConversioRoute::Function { def_id, failable } => {
                let call = HirConversioRoute::function_call(*def_id, source, expr);
                match (failable, recovery) {
                    (true, Some(recovery)) => self.lower_recovered_conversio_call(*def_id, &call, recovery, expr),
                    // Infallible, or failable propagating through the call's
                    // own alternate exit (trap, handler, or `⇥` channel).
                    _ => self.lower_expr_value(&call),
                }
            }
        }
    }

    /// Build an ordered equality chain that writes one shared result place.
    ///
    /// `ToNumerus` requires every member's value to be present. `FromNumerus` skips absent
    /// values (duplicate discriminants suppressed by analysis); an empty table therefore
    /// always takes recovery or failure. `ToTextus` needs only member names. Exhaustiveness
    /// of the enum-source rows is an upstream invariant, not checked by this chain.
    fn lower_ordo_conversio(
        &mut self,
        source: &HirExpression,
        row: HirOrdoRow,
        members: &[HirOrdoRouteMember],
        recovery: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let source_ty = self.expr_ty(source)?;
        let result_ty = self.expr_ty(expr)?;
        // Reuse the source operand at every probe so calls in the source run only once.
        let value = self.lower_expr_value(source)?;
        let result = MirPlace::temp(self.push_temp(result_ty, span));
        let join_id = self.fresh_block(span);
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let mut reaches_join = false;

        for member in members {
            let (probe, written) = match row {
                HirOrdoRow::ToNumerus => (
                    self.unit_variant_operand(member.variant, source_ty, span),
                    MirOperand::Constant(MirConstant::Int(member.value?)),
                ),
                HirOrdoRow::ToTextus => (
                    self.unit_variant_operand(member.variant, source_ty, span),
                    MirOperand::Constant(MirConstant::String(member.name)),
                ),
                HirOrdoRow::FromNumerus => {
                    let Some(discriminant) = member.value else {
                        continue;
                    };
                    (
                        MirOperand::Constant(MirConstant::Int(discriminant)),
                        self.unit_variant_operand(member.variant, result_ty, span),
                    )
                }
            };
            let condition = self.binary_temp(MirBinOp::Eq, value.clone(), probe, bool_ty, span);
            // Every successful edge writes storage because MIR value IDs cannot cross the
            // branch/join boundary. Declaration order also makes duplicate numbers first-win.
            let then_id = self.fresh_block(span);
            let else_id = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                span,
            );
            self.switch_to(then_id);
            self.assign(result.clone(), written, result_ty, span);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
            self.switch_to(else_id);
        }

        match (row, recovery) {
            (HirOrdoRow::FromNumerus, Some(recovery)) => {
                let fallback = self.lower_expr_value(recovery)?;
                self.assign(result.clone(), fallback, result_ty, span);
                reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
            }
            (HirOrdoRow::FromNumerus, None) => self.fail_ordo_conversio(span),
            // The analyzed table covers the enum domain; a miss is not a recoverable
            // conversion failure in these two directions.
            _ => {
                self.terminate_current(MirTerminatorKind::Unreachable, span);
            }
        }

        if reaches_join {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
        Some(MirOperand::Place(result))
    }

    /// Join a failable registered call and its lazily evaluated recovery in one temp.
    ///
    /// Requires an error type in `context.function_errors`; absence records an unsupported
    /// error and returns `None`. The temporary handler surrounds the source argument as well
    /// as the registered call; it does not capture failures of the recovery itself. `None`
    /// from a terminating call does not prevent the recovery block from being lowered.
    /// Inner resource scopes are released on that error path before evaluating the fallback.
    /// If neither path reaches the join, it is sealed; a returned operand therefore does not
    /// by itself establish a reachable result path.
    fn lower_recovered_conversio_call(
        &mut self,
        function: DefId,
        call: &HirExpression,
        recovery: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let result_ty = self.expr_ty(expr)?;
        let Some(error_ty) = self.context.function_errors.get(&function).copied() else {
            self.errors
                .push(MirError::unsupported(span, "failable conversio function without an error type"));
            return None;
        };
        let result = MirPlace::temp(self.push_temp(result_ty, span));
        let handler_id = self.fresh_block(span);
        let join_id = self.fresh_block(span);
        let handler_local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: handler_local, name: None, ty: error_ty, mutable: false, span });

        let resource_depth = self.resource_scope_depth();
        self.capture_depth += 1;
        self.handlers.push(HandlerContext {
            error_place: MirPlace::local(handler_local),
            error_ty,
            error_block: handler_id,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth: self.capture_depth,
        });
        let value = self.lower_expr_value(call);
        // Recovery belongs to the surrounding capture scope, not to the handler it replaces.
        self.handlers.pop();
        let mut reaches_join = false;
        if let Some(value) = value
            && self.current_is_open()
        {
            self.assign(result.clone(), value, result_ty, span);
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
        }

        self.switch_to(handler_id);
        self.release_inner_resource_scopes(resource_depth, span);
        let fallback = self.lower_expr_value(recovery)?;
        self.assign(result.clone(), fallback, result_ty, span);
        reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        if reaches_join {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
        Some(MirOperand::Place(result))
    }

    /// Materialize a fieldless enum member in a fresh temp of the supplied semantic type.
    ///
    /// The route producer must ensure the variant belongs to this enum and has no payload.
    fn unit_variant_operand(&mut self, variant: DefId, ty: MirType, span: Span) -> MirOperand {
        self.construct_temp(
            MirAggregateKind::EnumVariant(variant),
            MirAggregateFields::Ordered(Vec::new()),
            ty,
            span,
        )
    }

    /// Emit failure routing with the pre-interned no-member diagnostic as a `textus` payload.
    ///
    /// This terminates the current MIR block; a panic is emitted only if no alternate exit
    /// applies. It does not panic in the compiler. The symbol was interned during lowering
    /// setup, so this helper needs no mutable interner or diagnostic rendering.
    fn fail_ordo_conversio(&mut self, span: Span) {
        let message = MirOperand::Constant(MirConstant::String(self.context.diagnostic_ordo_no_member));
        self.fail_with_textus(message, span);
    }

    /// Terminate the current block with a textual failure, or an emitted runtime panic.
    ///
    /// `message` must be a `textus` operand. Capture depth chooses between a trap and a
    /// handler; otherwise a declared function error channel receives `ReturnError`.
    /// The surrounding analysis/validation must make that channel compatible with text:
    /// this helper checks only its presence. With no channel, emits `Panic` followed by
    /// `Unreachable`. No compiler panic or runtime execution occurs here.
    ///
    /// # Errors
    ///
    /// A member payload is refused for a union handler until injection is available.
    /// An absent/sealed insertion block records builder construction errors; invalid operands
    /// remain for MIR validation. The supplied message is not localized or rendered here.
    pub(super) fn fail_with_textus(&mut self, message: MirOperand, span: Span) {
        let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
        if let Some(trap) = self.take_innermost_trap() {
            self.store_trapped_error(&trap, message, textus, span);
            self.terminate_current(MirTerminatorKind::Goto(trap.join_block), span);
            return;
        }
        if let Some(handler) = self.handlers.last().cloned() {
            if !self.handler_accepts_error(&handler, textus, span) {
                return;
            }
            self.assign(handler.error_place, message, textus, span);
            self.terminate_current(MirTerminatorKind::Goto(handler.error_block), span);
            return;
        }
        if self.error_ty.is_some() {
            self.terminate_current(MirTerminatorKind::ReturnError(message), span);
            return;
        }
        let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: numquam },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }
}

#[cfg(test)]
#[path = "conversio_route_test.rs"]
mod conversio_route_tests;
