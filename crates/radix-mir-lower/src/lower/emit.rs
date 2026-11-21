//! Emission primitives: assignments and temporaries, values, and the block frontier
//! (fresh blocks, statements, terminators, sealing).

use super::{
    DefId, FunctionBuilder, HirExpression, MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind,
    MirBlock, MirBlockId, MirError, MirLocalId, MirNamedOperand, MirOperand, MirPlace, MirPlaceBase, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
    MirValueKind, OpenBlock, Primitive, Span,
};

impl FunctionBuilder<'_> {
    /// Create a fresh value definition and append its store; sealed-frontier errors go through
    /// `append_stmt`.
    pub(super) fn assign(&mut self, place: MirPlace, operand: MirOperand, ty: MirType, span: Span) {
        let value = self.new_value(MirValueKind::Operand(operand), ty, span);
        self.append_stmt(MirStatement { kind: MirStatementKind::Assign { place, value }, span });
    }

    /// Return addressable temporary storage, not a block-local value ID, for subsequent
    /// computation.
    pub(super) fn assign_temp(&mut self, kind: MirValueKind, ty: MirType, span: Span) -> MirOperand {
        MirOperand::Temp(self.assign_new_temp(kind, ty, span))
    }

    /// Allocate the typed destination before assigning a fresh value definition into it.
    pub(super) fn assign_new_temp(&mut self, kind: MirValueKind, ty: MirType, span: Span) -> MirTempId {
        let temp = self.push_temp(ty, span);
        let value = self.new_value(kind, ty, span);
        self.append_stmt(MirStatement { kind: MirStatementKind::Assign { place: MirPlace::temp(temp), value }, span });
        temp
    }

    /// Track direct local closure callees, clearing stale metadata on non-closure replacement.
    pub(super) fn record_closure_destination(&mut self, destination: &MirPlace, value: &MirOperand) {
        if !destination.projections.is_empty() {
            return;
        }
        let MirPlaceBase::Local(local) = destination.base else {
            return;
        };
        if let Some(closure) = self.closure_callee_for_operand(value) {
            self.closure_local_callees.insert(local, closure);
        } else {
            self.closure_local_callees.remove(&local);
        }
    }

    /// Allocate storage and emit aggregate construction in field order at the current frontier.
    pub(super) fn construct_temp(
        &mut self,
        kind: MirAggregateKind,
        fields: MirAggregateFields,
        ty: MirType,
        span: Span,
    ) -> MirOperand {
        let temp = self.push_temp(ty, span);
        self.append_stmt(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(temp),
                aggregate: MirAggregate { kind, ty, fields },
            },
            span,
        });
        MirOperand::Temp(temp)
    }

    /// Name constructor arguments using variant payload declaration order.
    ///
    /// `variant` must have context metadata and matching arity; zero arguments with zero fields is
    /// a valid unit payload. On mismatch, records an error and returns ordered recovery fields.
    /// That fallback is not success: the enclosing lowering must reject the accumulated error.
    pub fn variant_payload(&mut self, variant: DefId, args: Vec<MirOperand>, span: Span) -> MirAggregateFields {
        let Some(field_names) = self.context.variant_fields.get(&variant) else {
            self.errors.push(MirError::unsupported(
                span,
                "variant payload field metadata missing at MIR lowering",
            ));
            return MirAggregateFields::Ordered(args.into_iter().map(MirAggregateItem::Operand).collect());
        };
        if field_names.len() != args.len() {
            self.errors.push(MirError::unsupported(
                span,
                format!(
                    "variant payload arity mismatch: expected {} fields {}, got {} argument{}",
                    field_names.len(),
                    field_names
                        .iter()
                        .map(|s| format!("{s:?}"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    args.len(),
                    if args.len() == 1 { "" } else { "s" },
                ),
            ));
            return MirAggregateFields::Ordered(args.into_iter().map(MirAggregateItem::Operand).collect());
        }
        MirAggregateFields::Named(
            field_names
                .iter()
                .copied()
                .zip(args)
                .map(|(name, value)| MirNamedOperand { name, value })
                .collect(),
        )
    }

    /// Allocate a function-wide value counter; validation still limits operand uses to the defining
    /// block.
    pub(super) fn new_value(&mut self, kind: MirValueKind, ty: MirType, span: Span) -> MirValue {
        let id = MirValueId(self.next_value);
        self.next_value += 1;
        MirValue { id, kind, ty, span }
    }

    /// Allocate a dense temporary slot and register resource-bearing types with active cleanup
    /// scopes.
    pub(super) fn push_temp(&mut self, ty: MirType, span: Span) -> MirTempId {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirTempId is u32 by design; lowered temp count is bounded by u32::MAX"
        )]
        let id = MirTempId(self.temps.len() as u32);
        self.temps.push(MirTemp { id, ty, span });
        self.record_resource_temp(id, ty);
        id
    }

    /// Allocate an empty block with a dense function-local ID, without selecting it.
    ///
    /// The source span is also used if finalization supplies an `Unreachable` terminator. Preserve
    /// block-vector positions so the returned ID continues to identify this block. No entry edge is
    /// created: selecting this block with `switch_to` does not make it reachable.
    pub fn fresh_block(&mut self, span: Span) -> MirBlockId {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirBlockId is u32 by design; lowered block count is bounded by u32::MAX"
        )]
        let id = MirBlockId(self.blocks.len() as u32);
        self.blocks
            .push(OpenBlock { id, statements: Vec::new(), terminator: None, span });
        id
    }

    /// Select an allocated open block as the emission frontier.
    ///
    /// Selecting a terminated block clears the frontier without reopening it or reporting an error.
    ///
    /// # Panics
    /// Panics if `block` does not index this builder's current block vector.
    pub fn switch_to(&mut self, block: MirBlockId) {
        if self.block(block).terminator.is_some() {
            self.current = None;
            return;
        }
        self.current = Some(block);
    }

    /// Whether an emission frontier exists and its block has not been terminated.
    pub(super) fn current_is_open(&self) -> bool {
        self.current
            .is_some_and(|id| self.block(id).terminator.is_none())
    }

    /// Never silently append after control flow ends: record a construction error and retain the
    /// sealed CFG.
    pub(super) fn append_stmt(&mut self, stmt: MirStatement) {
        let Some(current) = self.current else {
            self.errors
                .push(MirError::unsupported(stmt.span, "statement after a MIR terminator"));
            return;
        };

        let block = self.block_mut(current);
        if block.terminator.is_some() {
            self.errors
                .push(MirError::unsupported(stmt.span, "statement after a MIR terminator"));
            self.current = None;
            return;
        }
        block.statements.push(stmt);
    }

    /// Seal exactly once and clear the frontier; false means a diagnostic was recorded instead.
    pub(super) fn terminate_current(&mut self, kind: MirTerminatorKind, span: Span) -> bool {
        let Some(current) = self.current else {
            self.errors.push(MirError::unsupported(
                span,
                "terminator emitted after current MIR block was sealed",
            ));
            return false;
        };

        let block = self.block_mut(current);
        if block.terminator.is_some() {
            self.errors
                .push(MirError::unsupported(span, "duplicate MIR block terminator"));
            self.current = None;
            return false;
        }

        let kind = self.with_eligibility_error_cleanup(kind, span);
        self.block_mut(current).terminator = Some(MirTerminator { kind, span });
        self.current = None;
        self.last_terminated = Some(current);
        true
    }

    /// Optional fall-through edge: a sealed frontier is expected and produces no
    /// duplicate-terminator error.
    pub(super) fn terminate_open_current(&mut self, kind: MirTerminatorKind, span: Span) -> bool {
        if !self.current_is_open() {
            return false;
        }
        self.terminate_current(kind, span)
    }

    /// Close an unused join/branch block without replacing an existing terminator or opening a new
    /// frontier.
    pub(super) fn seal_unreachable(&mut self, block: MirBlockId, span: Span) {
        let open = self.block(block).terminator.is_none();
        if open {
            self.block_mut(block).terminator = Some(MirTerminator { kind: MirTerminatorKind::Unreachable, span });
        }
        if self.current == Some(block) {
            self.current = None;
        }
    }

    /// Push a [`TrapContext`] for the duration of `body` and always restore the
    /// trap stack on exit — including early `None` returns — so `?` cannot leak
    /// an active trap into sibling blocks. Verifies the popped frame matches the
    /// pushed `depth`; if a nested scope left the stack unbalanced, truncates back
    /// to the pre-call depth and returns `None` so the caller emits a validation error.
    pub(super) fn with_trap<T>(
        &mut self,
        trap: super::TrapContext,
        body: impl FnOnce(&mut Self) -> T,
    ) -> (T, Option<super::TrapContext>) {
        let expected_depth = trap.depth;
        let base_len = self.traps.len();
        self.traps.push(trap);
        let result = body(self);
        let popped = if self.traps.len() == base_len + 1
            && self
                .traps
                .last()
                .is_some_and(|top| top.depth == expected_depth)
        {
            self.traps.pop()
        } else {
            self.traps.truncate(base_len);
            None
        };
        (result, popped)
    }

    /// Run `body` with `shared_pattern_bindings` set to `enabled` and always
    /// restore the previous value on exit — including early `None` returns.
    pub(super) fn with_shared_pattern_bindings<T>(
        &mut self,
        enabled: bool,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let previous = std::mem::replace(&mut self.shared_pattern_bindings, enabled);
        let result = body(self);
        self.shared_pattern_bindings = previous;
        result
    }

    /// Drain construction blocks, giving unused/open blocks `Unreachable` rather than implicit
    /// fall-through, and clear the CFG frontier so no post-drain call can index drained blocks.
    pub(super) fn finish_blocks(&mut self) -> Vec<MirBlock> {
        self.current = None;
        self.last_terminated = None;
        self.blocks
            .drain(..)
            .map(|block| MirBlock {
                id: block.id,
                statements: block.statements,
                terminator: block
                    .terminator
                    .unwrap_or(MirTerminator { kind: MirTerminatorKind::Unreachable, span: block.span }),
                span: block.span,
            })
            .collect()
    }

    /// Dense construction-only indexing; IDs are positions here, unlike general MIR lookup.
    pub(super) fn block(&self, id: MirBlockId) -> &OpenBlock {
        &self.blocks[id.0 as usize]
    }

    /// Mutable dense lookup; callers must preserve the allocation vector and supply an allocated
    /// ID.
    pub(super) fn block_mut(&mut self, id: MirBlockId) -> &mut OpenBlock {
        &mut self.blocks[id.0 as usize]
    }

    /// Reserve the next dense local ID; callers must append its declaration before allocating
    /// another.
    pub(super) fn next_local_id(&self) -> MirLocalId {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirLocalId is u32 by design; lowered local count is bounded by u32::MAX"
        )]
        MirLocalId(self.locals.len() as u32)
    }

    /// Require an analyzed expression type and record a missing-type error rather than infer it.
    pub(super) fn expr_ty(&mut self, expr: &HirExpression) -> Option<MirType> {
        let Some(ty) = expr.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "expression"));
            return None;
        };
        Some(MirType::semantic(ty))
    }

    /// Use the enum payload type for variant construction; an optional destination wraps the value
    /// at the store.
    pub(crate) fn variant_value_ty(&mut self, expr: &HirExpression) -> Option<MirType> {
        let ty = self.expr_ty(expr)?;
        Some(
            self.types
                .nullable_inner(ty.semantic_id())
                .map_or(ty, MirType::semantic),
        )
    }

    /// Test the canonical vacuum semantic ID; this is not alias normalization.
    pub(super) fn is_vacuum(&self, ty: MirType) -> bool {
        ty.semantic_id() == self.types.primitive(Primitive::Vacuum)
    }
}
