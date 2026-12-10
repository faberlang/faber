//! Range loops: range iteration and products, binders, strides and default steps,
//! carrier edges, and the guarded increment.

use super::{
    BreakableContext, DefId, FunctionBuilder, HirBinOp, HirBlock, HirExpression, HirExpressionKind,
    HirExpressionLoweringVisitor, HirId, HirRangeKind, HirVisitor, LocalBinding, MirBinOp, MirBlockId, MirCollectionOp,
    MirConstant, MirError, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand, MirPlace, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminatorKind, MirType, MirUnOp, MirValueKind, Primitive, RangeGuardParts,
    RangeIteraLowering, RangeIteraOutcome, RangeLockstepExtraKind, RangeProductAxis, Span, Symbol, Type, TypeId,
    coordinate_type, terminator_successors,
};

impl FunctionBuilder<'_> {
    /// Evaluate start/end/step once, then any optional reduction identity, and build a sign-split
    /// numeric range walk. Use the body's binder type if found, otherwise infer the counter
    /// carrier from bounds. Mutable binders copy the counter; continue increments, break exits.
    /// Failed bound/step/identity lowering stops before constructing the loop body.
    pub(super) fn lower_range_itera(&mut self, range: &RangeIteraLowering<'_>) -> Option<RangeIteraOutcome> {
        self.lower_range_itera_with_setup(range, |_| Some(()))
    }

    pub(super) fn lower_range_itera_with_setup(
        &mut self,
        range: &RangeIteraLowering<'_>,
        setup: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<RangeIteraOutcome> {
        if !range.extras.is_empty() && radix_hir::unbounded_range_direction(range.end).is_some() {
            self.errors
                .push(MirError::not_yet(range.span, "lockstep extras on unbounded range"));
            return None;
        }
        if let Some(direction) = radix_hir::unbounded_range_direction(range.end) {
            return self.lower_unbounded_range_itera(range, direction);
        }
        let index_ty = range
            .body
            .zip(range.binding)
            .and_then(|(body, binding)| coordinate_type(body, binding))
            .map_or_else(
                || self.range_index_ty(&[Some(range.start), Some(range.end), range.step]),
                MirType::semantic,
            );
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));

        let index = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: index,
            name: if range.mutable { None } else { range.name },
            ty: index_ty,
            mutable: true,
            span: range.span,
        });
        let binder = match (range.binding, range.name) {
            (Some(binding), Some(name)) => {
                let binder = self.range_binder_local(index, range.mutable, name, index_ty, range.span);
                self.bindings
                    .insert(binding, LocalBinding { local: binder, ty: index_ty });
                Some(binder)
            }
            (None, None) => None,
            _ => {
                self.errors
                    .push(MirError::unsupported(range.span, "range walk with incomplete binder metadata"));
                return None;
            }
        };

        // Callers supplying extras prove every member fits its binder's element
        // type; the hidden ordinal itself runs on the default integer carrier so
        // a walk longer than a narrow element type still counts its members.
        let ordinal = if range.extras.is_empty() {
            None
        } else {
            let ordinal_ty = MirType::semantic(self.types.primitive(Primitive::Int));
            let local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: local,
                name: None,
                ty: ordinal_ty,
                mutable: true,
                span: range.span,
            });
            self.assign(
                MirPlace::local(local),
                MirOperand::Constant(MirConstant::Int(0)),
                ordinal_ty,
                range.span,
            );
            Some(local)
        };
        let mut extra_locals = Vec::with_capacity(range.extras.len());
        for extra in range.extras {
            let member_ty = match &extra.kind {
                RangeLockstepExtraKind::Range { ty, .. } => MirType::semantic(*ty),
                RangeLockstepExtraKind::Tensor { element, .. } => MirType::semantic(*element),
            };
            let local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: local,
                name: Some(extra.name),
                ty: member_ty,
                mutable: true,
                span: range.span,
            });
            self.bindings
                .insert(extra.binding, LocalBinding { local, ty: member_ty });
            extra_locals.push(local);
        }

        let end_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: end_local,
            name: None,
            ty: index_ty,
            mutable: false,
            span: range.span,
        });
        let step_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: step_local,
            name: None,
            ty: index_ty,
            mutable: false,
            span: range.span,
        });

        // The start may terminate (for example through an error-channel exit); never
        // append evaluation of the remaining source or identity to that closed path.
        self.lower_range_bound(range.start, MirPlace::local(index), index_ty)?;
        if !self.current_is_open() {
            return None;
        }
        self.lower_range_bound(range.end, MirPlace::local(end_local), index_ty)?;
        if !self.current_is_open() {
            return None;
        }
        let carried_frame = self.scopes.carried_reduces.last().filter(|frame| {
            range.extras.is_empty()
                && range
                    .hir_id
                    .is_some_and(|hir_id| frame.innermost_loop_ids.as_slice() == [hir_id])
                && self.scopes.breakables.len() == frame.entry_breakables_len
        });
        let carried_head = carried_frame.is_some();
        // The inline loop still compares against the endpoint. A resident step needs a
        // count: a negative implied-start endpoint means an empty walk, not a negative count.
        let carried_bound = if carried_head
            && range.implied_start
            && matches!(range.kind, HirRangeKind::Exclusive)
            && range.step.is_none()
            && range.guard.is_none()
            && range.filter.is_none()
            && !radix_semantic::passes::const_int_value(range.end).is_some_and(|end| end >= 0)
        {
            self.nonnegative_carried_count(end_local, index_ty, range.span)
        } else {
            end_local
        };
        let cond_id = self.fresh_block(range.span);
        // The identity is a one-time continuation of successful source setup,
        // never a loop back-edge target. Ranges without an identity keep their CFG.
        let identity_setup = range
            .identity
            .map(|identity| (self.fresh_block(identity.span), identity));
        let setup_exit = identity_setup.map_or(cond_id, |(id, _)| id);
        let facts = self.range_facts(range.start, range.end, range.step, index_ty, range.implied_start);
        let facts = if range.implied_start {
            facts.with_ascending_only()
        } else {
            facts
        };
        // The increment guard's loop-invariant parts (the stride's sign and
        // the carrier brink) are computed once, before the walk, wherever the
        // guard applies: the stride settling falls into a guard setup block
        // rather than the walk's condition block, and the guard on every
        // back edge only reads the hoisted parts.
        let carrier_edges = if facts.needs_no_guard(range.kind) {
            None
        } else {
            self.range_carrier_edges(index_ty)
        };
        let guard_setup_id = carrier_edges.as_ref().map(|_| self.fresh_block(range.span));
        let companion_setup = (!range.extras.is_empty()).then(|| self.fresh_block(range.span));
        let stride_settling_exit = guard_setup_id.unwrap_or(setup_exit);
        self.lower_range_step(
            index,
            end_local,
            step_local,
            range.step,
            facts,
            companion_setup.unwrap_or(stride_settling_exit),
            bivalens,
            index_ty,
            range.span,
        )?;
        if let Some(companion_setup) = companion_setup {
            self.switch_to(companion_setup);
            setup(self)?;
            if !self.current_is_open() {
                return None;
            }
            self.terminate_current(MirTerminatorKind::Goto(stride_settling_exit), range.span);
        }
        let guard = match (carrier_edges, guard_setup_id) {
            (Some((carrier_min, carrier_max)), Some(setup_id)) => {
                self.switch_to(setup_id);
                Some(self.lower_range_guard_parts(
                    step_local,
                    carrier_min,
                    carrier_max,
                    facts.ascending_walk(),
                    setup_exit,
                    bivalens,
                    index_ty,
                    range.span,
                ))
            }
            _ => None,
        };

        let identity = match identity_setup {
            Some((setup_id, identity)) => {
                self.switch_to(setup_id);
                let value = self.lower_expr_value(identity)?;
                if !self.current_is_open() {
                    return None;
                }
                self.terminate_current(MirTerminatorKind::Goto(cond_id), identity.span);
                Some(value)
            }
            None => None,
        };

        let body_id = self.fresh_block(range.body.map_or(range.span, |body| body.span));
        let increment_id = self.fresh_block(range.span);
        let after_id = self.fresh_block(range.span);
        self.lower_range_admission(
            RangeAdmission {
                cond_id,
                index,
                bound: end_local,
                step: step_local,
                kind: range.kind,
                ascending: facts.ascending_walk(),
                body: body_id,
                exit: after_id,
            },
            bivalens,
            range.span,
        );

        if carried_head && let Some(frame) = self.scopes.carried_reduces.last_mut() {
            frame.range = Some(radix_mir::validate::MirCarriedRange {
                entry: self.signature.parent_function_id,
                state: frame.state_local,
                start: index,
                bound: carried_bound,
                stride: step_local,
                inclusive: matches!(range.kind, HirRangeKind::Inclusive),
                counter: index,
                body: body_id,
                latch: increment_id,
                exit: frame.exit_block,
                replacements: Vec::new(),
                step: None,
            });
        }

        let (lowered_body, _) = self.with_breakable(Some(increment_id), after_id, range.hir_id, |builder| {
            builder.switch_to(body_id);
            builder.with_first_reduction_element(index, |builder| match (binder, range.body) {
                (Some(binder), Some(body)) => {
                    builder.copy_range_binder(binder, index, index_ty, range.span);
                    if let Some(ordinal) = ordinal {
                        for (extra, local) in range.extras.iter().zip(&extra_locals) {
                            let (member, member_ty) = match &extra.kind {
                                RangeLockstepExtraKind::Range { start, stride, ty } => {
                                    // The scaled member is computed on the default
                                    // integer carrier, then narrowed into the extra's
                                    // own element type so a narrow binder keeps its
                                    // type without overflowing the scaled offset.
                                    let ordinal_ty = MirType::semantic(self.types.primitive(Primitive::Int));
                                    let scaled = builder.binary_temp(
                                        MirBinOp::Mul,
                                        MirOperand::Place(MirPlace::local(ordinal)),
                                        MirOperand::Constant(MirConstant::Int(*stride)),
                                        ordinal_ty,
                                        range.span,
                                    );
                                    let member = builder.binary_temp(
                                        MirBinOp::Add,
                                        MirOperand::Constant(MirConstant::Int(*start)),
                                        scaled,
                                        ordinal_ty,
                                        range.span,
                                    );
                                    let member_ty = MirType::semantic(*ty);
                                    let member = if builder.types.equals(*ty, ordinal_ty.semantic_id()) {
                                        member
                                    } else {
                                        builder.convert_operand_to(member, ordinal_ty, *ty, range.span)
                                    };
                                    (member, member_ty)
                                }
                                RangeLockstepExtraKind::Tensor { base, element } => {
                                    let indexes = builder.scan_index_list(
                                        vec![MirOperand::Place(MirPlace::local(ordinal))],
                                        range.span,
                                    )?;
                                    let ty = MirType::semantic(*element);
                                    (
                                        builder.runtime_call_value(
                                            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                                            vec![MirOperand::Place(base.clone()), indexes],
                                            ty,
                                            range.span,
                                        ),
                                        ty,
                                    )
                                }
                            };
                            builder.assign(MirPlace::local(*local), member, member_ty, range.span);
                        }
                    }
                    // A binder-conversion prelude runs once per iteration, after the raw
                    // counter lands in the binder copy and before the filter reads the
                    // converted binder: each statement initializes one local, and the
                    // last local is the authored binder the filter and term see.
                    if let Some(prelude) = range.prelude {
                        for stmt in prelude {
                            builder.visit_stmt(stmt);
                        }
                    }
                    if builder.current_is_open() {
                        builder.lower_guarded_loop_body(body, range.guard_prelude_len, range.guard, range.filter)?;
                    }
                    Some(())
                }
                (None, None) if range.fold_counter => {
                    let value = if builder
                        .scopes
                        .return_target
                        .reduction_fold()
                        .is_some_and(|fold| {
                            matches!(fold.op, radix_hir::HirReductionOp::First | radix_hir::HirReductionOp::Count)
                        }) {
                        MirOperand::Constant(MirConstant::Bool(true))
                    } else {
                        MirOperand::Place(MirPlace::local(index))
                    };
                    builder.fold_reduction_value(value, range.span);
                    Some(())
                }
                _ => {
                    builder
                        .errors
                        .push(MirError::unsupported(range.span, "range walk without a body"));
                    None
                }
            })
        });
        lowered_body?;
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), range.span);

        if self.range_increment_has_predecessor(increment_id) {
            self.switch_to(increment_id);
            if let Some(ordinal) = ordinal {
                let ordinal_ty = MirType::semantic(self.types.primitive(Primitive::Int));
                let next = self.binary_temp(
                    MirBinOp::Add,
                    MirOperand::Place(MirPlace::local(ordinal)),
                    MirOperand::Constant(MirConstant::Int(1)),
                    ordinal_ty,
                    range.span,
                );
                self.assign(MirPlace::local(ordinal), next, ordinal_ty, range.span);
            }
            self.lower_guarded_range_increment(
                index,
                step_local,
                guard.as_ref(),
                cond_id,
                after_id,
                bivalens,
                index_ty,
                range.span,
            );
        } else {
            self.seal_unreachable(increment_id, range.span);
        }

        self.switch_to(after_id);
        Some(RangeIteraOutcome { identity })
    }

    /// Lower an unbounded host range loop (`for ∞ [step k] [let i]` or `for range start ‥ ±∞`).
    ///
    /// Evaluates `start` and any explicit `step` once at entry (trapping nonpositive steps),
    /// then loops without an upper-bound test. `continue` jumps to the increment block; `break`
    /// exits to `after_id`. When no body statement reads the binder, the counter is not
    /// incremented so binderless `for ∞ { … }` never overflows.
    fn lower_unbounded_range_itera(
        &mut self,
        range: &RangeIteraLowering<'_>,
        direction: radix_hir::HirUnboundedRangeDirection,
    ) -> Option<RangeIteraOutcome> {
        let Some(body) = range.body else {
            self.errors
                .push(MirError::unsupported(range.span, "unbounded range walk without a body"));
            return None;
        };
        let index_ty = range
            .binding
            .and_then(|binding| coordinate_type(body, binding))
            .map_or_else(|| self.range_index_ty(&[Some(range.start), range.step]), MirType::semantic);
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));

        let index = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: index,
            name: if range.mutable { None } else { range.name },
            ty: index_ty,
            mutable: true,
            span: range.span,
        });
        let binder = match (range.binding, range.name) {
            (Some(binding), Some(name)) => {
                let binder = self.range_binder_local(index, range.mutable, name, index_ty, range.span);
                self.bindings
                    .insert(binding, LocalBinding { local: binder, ty: index_ty });
                Some(binder)
            }
            (None, None) => None,
            _ => {
                self.errors
                    .push(MirError::unsupported(range.span, "range walk with incomplete binder metadata"));
                return None;
            }
        };

        self.lower_range_bound(range.start, MirPlace::local(index), index_ty)?;
        if !self.current_is_open() {
            return None;
        }

        let step_operand = match range.step {
            Some(step_expr) => {
                let step_local = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: step_local,
                    name: None,
                    ty: index_ty,
                    mutable: false,
                    span: step_expr.span,
                });
                self.lower_range_bound(step_expr, MirPlace::local(step_local), index_ty)?;
                if !self.current_is_open() {
                    return None;
                }
                let proven_positive = radix_semantic::passes::const_int_value(step_expr).is_some_and(|value| value > 0);
                if !proven_positive {
                    let positive = self.binary_temp(
                        MirBinOp::Gt,
                        MirOperand::Place(MirPlace::local(step_local)),
                        MirOperand::Constant(MirConstant::Int(0)),
                        bivalens,
                        step_expr.span,
                    );
                    let ok_id = self.fresh_block(range.span);
                    let trap_id = self.fresh_block(step_expr.span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: positive, then_block: ok_id, else_block: trap_id },
                        step_expr.span,
                    );
                    self.switch_to(trap_id);
                    let message =
                        MirOperand::Constant(MirConstant::String(self.context.diagnostics.range_step_not_positive));
                    let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
                    self.append_stmt(MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Panic,
                                args: vec![message],
                                return_ty: numquam,
                            },
                        },
                        span: step_expr.span,
                    });
                    self.terminate_current(MirTerminatorKind::Unreachable, step_expr.span);
                    self.switch_to(ok_id);
                }
                MirOperand::Place(MirPlace::local(step_local))
            }
            None => MirOperand::Constant(MirConstant::Int(1)),
        };

        let track_counter = range.binding.is_some_and(|binding| {
            block_reads_def(body, binding)
                || range
                    .guard
                    .is_some_and(|g| expr_reads_def(&g.cond, binding))
                || range.filter.is_some_and(|f| expr_reads_def(f, binding))
        });

        let body_id = self.fresh_block(body.span);
        let increment_id = self.fresh_block(range.span);
        let after_id = self.fresh_block(range.span);
        self.terminate_current(MirTerminatorKind::Goto(body_id), range.span);

        self.scopes.breakables.push(BreakableContext {
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: range.hir_id,
        });
        self.switch_to(body_id);
        if track_counter && let Some(binder) = binder {
            self.copy_range_binder(binder, index, index_ty, range.span);
        }
        let body_ok = self.lower_guarded_loop_body(body, range.guard_prelude_len, range.guard, range.filter);
        let loop_rumpe_used = self
            .scopes
            .breakables
            .pop()
            .is_some_and(|ctx| ctx.rumpe_used);
        body_ok?;
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), range.span);

        if self.range_increment_has_predecessor(increment_id) {
            self.switch_to(increment_id);
            if track_counter {
                let op = match direction {
                    radix_hir::HirUnboundedRangeDirection::Ascending => MirBinOp::Add,
                    radix_hir::HirUnboundedRangeDirection::Descending => MirBinOp::Sub,
                };
                let next = self.binary_temp(
                    op,
                    MirOperand::Place(MirPlace::local(index)),
                    step_operand,
                    index_ty,
                    range.span,
                );
                self.assign(MirPlace::local(index), next, index_ty, range.span);
            }
            // MIR requires a path to an exit even for a diverging cycle. The false
            // edge is statically impossible and preserves the unbounded walk.
            let back_edge = if loop_rumpe_used {
                MirTerminatorKind::Goto(body_id)
            } else {
                MirTerminatorKind::Branch {
                    condition: MirOperand::Constant(MirConstant::Bool(true)),
                    then_block: body_id,
                    else_block: after_id,
                }
            };
            self.terminate_current(back_edge, range.span);
        } else {
            self.seal_unreachable(increment_id, range.span);
        }

        if loop_rumpe_used {
            self.switch_to(after_id);
        } else {
            self.seal_unreachable(after_id, range.span);
        }
        Some(RangeIteraOutcome { identity: None })
    }

    /// Lower a nonempty Cartesian range product, first range outermost.
    ///
    /// Evaluate each range's bounds/step once in source order before nesting loops.
    /// Analysis must keep extents outside binder scope. Each axis retains its own
    /// inclusion and signed stride; this is not a zip. Continue increments the
    /// innermost axis; break leaves that axis for its enclosing increment.
    ///
    /// # Errors
    /// Returns `None` for non-`vacuum` results, empty/mismatched range/binder lists,
    /// non-range members, missing types, or failed bound/body lowering; else unit.
    pub(in crate::lower) fn lower_itera_range_expr(
        &mut self,
        ranges: &[HirExpression],
        bindings: &[(DefId, Symbol)],
        mutable: bool,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        if !self.is_vacuum(ty) {
            self.errors
                .push(MirError::not_yet(expr.span, "itera expression with non-vacuum result"));
            return None;
        }
        if ranges.len() != bindings.len() || ranges.is_empty() {
            self.errors.push(MirError::unsupported(
                expr.span,
                "itera range product with unequal range and binder counts",
            ));
            return None;
        }
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let span = expr.span;

        let mut members = Vec::with_capacity(ranges.len());
        for range in ranges {
            let HirExpressionKind::Range { start, end, step, kind, implied_start, .. } = &range.kind else {
                self.errors.push(MirError::not_yet(
                    range.span,
                    "itera range product member before range MIR lowering",
                ));
                return None;
            };
            members.push((start, end, step.as_deref(), *kind, *implied_start));
        }

        // Allocate extent-chain exits before filling the nested walk.
        let axis_count = members.len();
        let nest_entry = self.fresh_block(span);
        let mut extent_entries = Vec::with_capacity(axis_count);
        for _ in 0..axis_count {
            extent_entries.push(self.fresh_block(span));
        }

        let mut axes = Vec::with_capacity(axis_count);
        for (position, ((start, end, step, kind, implied_start), (binding, name))) in
            members.iter().zip(bindings).enumerate()
        {
            let index_ty = coordinate_type(body, *binding)
                .map_or_else(|| self.range_index_ty(&[Some(*start), Some(*end), *step]), MirType::semantic);
            let index = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: index,
                name: (!mutable).then_some(*name),
                ty: index_ty,
                mutable: true,
                span,
            });
            let binder = self.range_binder_local(index, mutable, *name, index_ty, span);
            self.bindings
                .insert(*binding, LocalBinding { local: binder, ty: index_ty });
            // Reset from saved extents on each pass; never re-evaluate bound expressions.
            let start_local = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: start_local, name: None, ty: index_ty, mutable: false, span });
            let bound = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: bound, name: None, ty: index_ty, mutable: false, span });
            let step_local = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: step_local, name: None, ty: index_ty, mutable: false, span });

            if position > 0 {
                self.switch_to(extent_entries[position]);
            }
            self.lower_range_bound(start, MirPlace::local(start_local), index_ty)?;
            if !self.current_is_open() {
                return None;
            }
            self.lower_range_bound(end, MirPlace::local(bound), index_ty)?;
            if !self.current_is_open() {
                return None;
            }
            let exit = if position + 1 < axis_count {
                extent_entries[position + 1]
            } else {
                nest_entry
            };
            // The axis's increment-guard parts are hoisted once with its
            // extents (the stride settles here, before the nested walk),
            // wherever the guard applies; the guard on every back edge only
            // reads them.
            let facts = self.range_facts(start, end, *step, index_ty, *implied_start);
            let facts = if *implied_start {
                facts.with_ascending_only()
            } else {
                facts
            };
            let carrier_edges = if facts.needs_no_guard(*kind) {
                None
            } else {
                self.range_carrier_edges(index_ty)
            };
            let guard_setup_id = carrier_edges.as_ref().map(|_| self.fresh_block(span));
            let stride_settling_exit = guard_setup_id.unwrap_or(exit);
            self.lower_range_step(
                start_local,
                bound,
                step_local,
                *step,
                facts,
                stride_settling_exit,
                bivalens,
                index_ty,
                span,
            )?;
            let guard = match (carrier_edges, guard_setup_id) {
                (Some((carrier_min, carrier_max)), Some(setup_id)) => {
                    self.switch_to(setup_id);
                    Some(self.lower_range_guard_parts(
                        step_local,
                        carrier_min,
                        carrier_max,
                        facts.ascending_walk(),
                        exit,
                        bivalens,
                        index_ty,
                        span,
                    ))
                }
                _ => None,
            };
            axes.push(RangeProductAxis {
                index,
                binder,
                start: start_local,
                bound,
                step: step_local,
                guard,
                kind: *kind,
                ascending: facts.ascending_walk(),
                index_ty,
            });
        }

        let after_id = self.fresh_block(span);
        self.lower_range_product_level(&axes, body, 0, nest_entry, after_id, expr.id, span)?;
        self.switch_to(after_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Build axis `level`, resetting its counter from its saved start on each entry.
    /// Requires `level < axes.len()`. Sign-split comparisons preserve range inclusion;
    /// exhaustion jumps to `continuation` (the outer increment or overall exit).
    #[expect(
        clippy::too_many_arguments,
        reason = "range product recursion carries level state and parent loop id"
    )]
    pub(super) fn lower_range_product_level(
        &mut self,
        axes: &[RangeProductAxis],
        body: &HirBlock,
        level: usize,
        entry: MirBlockId,
        continuation: MirBlockId,
        hir_id: HirId,
        span: Span,
    ) -> Option<()> {
        let range_axis = &axes[level];
        let innermost = level + 1 == axes.len();
        let numerus = range_axis.index_ty;
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));

        let cond_id = self.fresh_block(span);
        let then_target = if innermost {
            self.fresh_block(body.span)
        } else {
            self.fresh_block(span)
        };
        let increment_id = self.fresh_block(span);
        let loop_after_id = self.fresh_block(span);

        self.switch_to(entry);
        self.assign(
            MirPlace::local(range_axis.index),
            MirOperand::Place(MirPlace::local(range_axis.start)),
            numerus,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);

        self.lower_range_admission(
            RangeAdmission {
                cond_id,
                index: range_axis.index,
                bound: range_axis.bound,
                step: range_axis.step,
                kind: range_axis.kind,
                ascending: range_axis.ascending,
                body: then_target,
                exit: loop_after_id,
            },
            bivalens,
            span,
        );

        // Only a single authored range belonging to this carried fold is a
        // training range. In particular, a `from` loop's hidden index is not one.
        if axes.len() == 1
            && let Some(frame) = self.scopes.carried_reduces.last_mut()
            && frame.innermost_loop_ids.as_slice() == [hir_id]
            && self.scopes.breakables.len() == frame.entry_breakables_len
        {
            frame.range = Some(radix_mir::validate::MirCarriedRange {
                entry: self.signature.parent_function_id,
                state: frame.state_local,
                start: range_axis.start,
                bound: range_axis.bound,
                stride: range_axis.step,
                inclusive: matches!(range_axis.kind, HirRangeKind::Inclusive),
                counter: range_axis.index,
                body: then_target,
                latch: increment_id,
                exit: frame.exit_block,
                replacements: Vec::new(),
                step: None,
            });
        }

        self.switch_to(then_target);
        self.copy_range_binder(range_axis.binder, range_axis.index, numerus, span);
        if innermost {
            self.scopes.breakables.push(BreakableContext {
                perge_target: Some(increment_id),
                rumpe_target: loop_after_id,
                rumpe_used: false,
                resource_depth: self.scopes.resource_scopes.len(),
                hir_id: Some(hir_id),
            });
            self.visit_block(body);
            self.scopes.breakables.pop();
            self.terminate_open_current(MirTerminatorKind::Goto(increment_id), span);
        } else {
            let next_entry = self.fresh_block(span);
            self.terminate_current(MirTerminatorKind::Goto(next_entry), span);
            self.lower_range_product_level(axes, body, level + 1, next_entry, increment_id, hir_id, span)?;
        }

        if self.range_increment_has_predecessor(increment_id) {
            self.switch_to(increment_id);
            self.lower_guarded_range_increment(
                range_axis.index,
                range_axis.step,
                range_axis.guard.as_ref(),
                cond_id,
                loop_after_id,
                bivalens,
                numerus,
                span,
            );
        } else {
            self.seal_unreachable(increment_id, span);
        }

        self.switch_to(loop_after_id);
        self.terminate_open_current(MirTerminatorKind::Goto(continuation), span);
        Some(())
    }

    /// An unconditional break or return leaves the increment without an incoming edge.
    /// Do not emit its back edge: that would make an unreachable CFG cycle.
    pub(super) fn range_increment_has_predecessor(&self, increment: MirBlockId) -> bool {
        self.blocks.iter().any(|block| {
            block
                .terminator
                .as_ref()
                .is_some_and(|term| terminator_successors(&term.kind).contains(&increment))
        })
    }

    /// Use the first unbounded integer bound/step type, otherwise default to `numerus`.
    /// Absent/untyped entries are ignored and access markers peeled; this fallback
    /// does not compute a general numeric join or intern new types.
    pub(super) fn range_index_ty(&self, bounds: &[Option<&HirExpression>]) -> MirType {
        bounds
            .iter()
            .flatten()
            .filter_map(|bound| bound.ty)
            .map(|ty| self.types.peel_access_marker(ty).1)
            .find(|&ty| radix_types::numeric_width::is_unbounded_integer_type(self.types, ty))
            .map_or_else(|| MirType::semantic(self.types.primitive(Primitive::Int)), MirType::semantic)
    }

    /// Lower a walk endpoint into the counter carrier.
    ///
    /// Exact host arithmetic widens a computed endpoint past the carrier (`limit - 1` is
    /// `signed[128]`, while the walk's `int` carrier is one machine word), and a wide endpoint
    /// stored straight into that local leaves MIR with an i128 value in an `int` slot. A wide
    /// endpoint takes the checked narrowing a narrow assignment uses, so the carrier keeps the
    /// index type the walk admits and an endpoint that does not fit traps instead of truncating.
    pub(super) fn lower_range_bound(
        &mut self,
        bound: &HirExpression,
        destination: MirPlace,
        index_ty: MirType,
    ) -> Option<()> {
        let Some(source) = bound.ty else {
            return self.lower_expr_to_destination(bound, destination, index_ty);
        };
        if self.wide_range_bound_narrows(source, index_ty) {
            let value = self.lower_expr_value(bound)?;
            let value = self.convert_operand_to(value, MirType::semantic(source), index_ty.semantic_id(), bound.span);
            if !self.current_is_open() {
                return None;
            }
            self.assign(destination, value, index_ty, bound.span);
            return Some(());
        }

        fn constant_tree(expr: &HirExpression) -> bool {
            match &expr.kind {
                HirExpressionKind::Literal(radix_hir::HirLiteral::Int(_) | radix_hir::HirLiteral::BigInt(_)) => true,
                HirExpressionKind::Unary(_, inner) => constant_tree(inner),
                HirExpressionKind::Binary(_, lhs, rhs) => constant_tree(lhs) && constant_tree(rhs),
                _ => false,
            }
        }

        // A constant expression can return to the carrier after an overflowing
        // intermediate. Preserve evaluation order and materialize each typed
        // integer operation before the next one, without evaluating it twice.
        let checked =
            source == index_ty.semantic_id() && source == self.types.primitive(Primitive::Int) && constant_tree(bound);
        if !checked {
            return self.lower_expr_to_destination(bound, destination, index_ty);
        }
        let block = self.storage.frontier.current()?;
        let start = self.block_mut(block).statements.len();
        let value = self.lower_expr_value(bound)?;
        if self.storage.frontier.current() == Some(block) {
            let statements = self.block_mut(block).statements.split_off(start);
            for statement in statements {
                let intermediate = match &statement.kind {
                    MirStatementKind::Assign { place, value }
                        if value.ty == index_ty
                            && matches!(value.kind, MirValueKind::Binary { .. } | MirValueKind::Unary { .. }) =>
                    {
                        match place.base {
                            radix_mir::MirPlaceBase::Temp(temp) if place.projections.is_empty() => {
                                Some((temp, value.span))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                self.append_stmt(statement);
                if let Some((temp, span)) = intermediate {
                    let local = self.next_local_id();
                    self.storage
                        .locals
                        .push(MirLocalDecl { id: local, name: None, ty: index_ty, mutable: true, span });
                    self.assign(MirPlace::local(local), MirOperand::Temp(temp), index_ty, span);
                }
            }
        }
        self.assign(destination, value, index_ty, bound.span);
        Some(())
    }

    /// Whether `source` is a wide integer endpoint and `carrier` a narrow one-word carrier.
    fn wide_range_bound_narrows(&self, source: TypeId, carrier: MirType) -> bool {
        let Type::SizedNumeric(Primitive::Int, width) = self.types.get(self.types.peel_access_marker(source).1) else {
            return false;
        };
        if !width.is_wide_int() {
            return false;
        }
        match self
            .types
            .get(self.types.peel_access_marker(carrier.semantic_id()).1)
        {
            Type::Primitive(Primitive::Int) => true,
            Type::SizedNumeric(Primitive::Int, carrier_width) => {
                !carrier_width.is_wide_int() && !carrier_width.is_unbounded()
            }
            _ => false,
        }
    }

    /// Reuse an immutable counter binder, or allocate a separate mutable body local.
    /// Refreshing the latter each iteration prevents user assignment steering the loop.
    pub(super) fn range_binder_local(
        &mut self,
        counter: MirLocalId,
        mutable: bool,
        name: Symbol,
        ty: MirType,
        span: Span,
    ) -> MirLocalId {
        if !mutable {
            return counter;
        }
        let binder = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: binder, name: Some(name), ty, mutable: true, span });
        binder
    }

    /// Refresh a mutable binder from its hidden counter; identical locals need no copy.
    pub(super) fn copy_range_binder(&mut self, binder: MirLocalId, counter: MirLocalId, ty: MirType, span: Span) {
        if binder != counter {
            self.assign(MirPlace::local(binder), MirOperand::Place(MirPlace::local(counter)), ty, span);
        }
    }

    /// Settle the walk's stride in `step_local`, then continue to `exit`.
    ///
    /// A walk proven to ascend stores its unit stride directly. Otherwise the
    /// default stride takes its sign from the bounds, and a written stride is
    /// checked and oriented by [`Self::lower_range_stride`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_range_step(
        &mut self,
        start: MirLocalId,
        end: MirLocalId,
        step_local: MirLocalId,
        step: Option<&HirExpression>,
        facts: RangeFacts,
        exit: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) -> Option<()> {
        match step {
            Some(step) => {
                self.lower_range_bound(step, MirPlace::local(step_local), index_ty)?;
                if !self.current_is_open() {
                    return None;
                }
                self.lower_range_stride(start, end, step_local, facts, exit, bivalens, index_ty, span);
            }
            None if facts.ascending_walk() => {
                self.assign(
                    MirPlace::local(step_local),
                    MirOperand::Constant(MirConstant::Int(1)),
                    index_ty,
                    span,
                );
                self.terminate_current(MirTerminatorKind::Goto(exit), span);
            }
            None => self.lower_default_range_step(start, end, step_local, exit, bivalens, index_ty, span),
        }
        Some(())
    }

    /// Fill the walk's condition block: admit the counter into `body` or leave
    /// to `exit`.
    ///
    /// A walk proven to ascend tests only `index < bound` (`≼` when inclusive).
    /// Any other walk splits on the settled stride's sign first, with a zero
    /// stride leaving at once.
    pub(super) fn lower_range_admission(&mut self, walk: RangeAdmission, bivalens: MirType, span: Span) {
        let positive_check_id = if walk.ascending {
            walk.cond_id
        } else {
            let positive_check_id = self.fresh_block(span);
            let negative_or_zero_id = self.fresh_block(span);
            let negative_check_id = self.fresh_block(span);

            self.switch_to(walk.cond_id);
            let step_is_positive = self.binary_temp(
                MirBinOp::Gt,
                MirOperand::Place(MirPlace::local(walk.step)),
                MirOperand::Constant(MirConstant::Int(0)),
                bivalens,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: step_is_positive,
                    then_block: positive_check_id,
                    else_block: negative_or_zero_id,
                },
                span,
            );

            self.switch_to(negative_or_zero_id);
            let step_is_negative = self.binary_temp(
                MirBinOp::Lt,
                MirOperand::Place(MirPlace::local(walk.step)),
                MirOperand::Constant(MirConstant::Int(0)),
                bivalens,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: step_is_negative,
                    then_block: negative_check_id,
                    else_block: walk.exit,
                },
                span,
            );

            self.switch_to(negative_check_id);
            let negative_op = match walk.kind {
                HirRangeKind::Exclusive => MirBinOp::Gt,
                HirRangeKind::Inclusive => MirBinOp::GtEq,
            };
            let negative_continues = self.binary_temp(
                negative_op,
                MirOperand::Place(MirPlace::local(walk.index)),
                MirOperand::Place(MirPlace::local(walk.bound)),
                bivalens,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: negative_continues,
                    then_block: walk.body,
                    else_block: walk.exit,
                },
                span,
            );
            positive_check_id
        };

        self.switch_to(positive_check_id);
        let positive_op = match walk.kind {
            HirRangeKind::Exclusive => MirBinOp::Lt,
            HirRangeKind::Inclusive => MirBinOp::LtEq,
        };
        let positive_continues = self.binary_temp(
            positive_op,
            MirOperand::Place(MirPlace::local(walk.index)),
            MirOperand::Place(MirPlace::local(walk.bound)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: positive_continues, then_block: walk.body, else_block: walk.exit },
            span,
        );
    }

    /// Compile-time facts about a range walk, read from its own expressions.
    ///
    /// The walk ascends when both bounds are literals in order, or when the
    /// literal start is at most the least value the end can hold: a `size`
    /// generic is never negative, and an integer type or the counter's carrier
    /// bounds the end from below.
    pub(super) fn range_facts(
        &self,
        start: &HirExpression,
        end: &HirExpression,
        step: Option<&HirExpression>,
        index_ty: MirType,
        implied_start: bool,
    ) -> RangeFacts {
        let step = match step {
            None => StepFact::Default,
            Some(step) => radix_semantic::passes::const_int_value(step).map_or_else(
                || {
                    if self.lane_positive_size_parameter(step) {
                        StepFact::ProvenPositive
                    } else {
                        StepFact::Unknown
                    }
                },
                StepFact::Literal,
            ),
        };
        let ascends = if implied_start {
            Some(true)
        } else {
            match (
                radix_semantic::passes::const_int_value(start),
                radix_semantic::passes::const_int_value(end),
            ) {
                (Some(start), Some(end)) => Some(start <= end),
                (Some(start), None) => [self.range_end_floor(end), self.integer_floor(index_ty.semantic_id())]
                    .into_iter()
                    .flatten()
                    .max()
                    .and_then(|floor| (start <= floor).then_some(true)),
                (None, Some(end)) => self
                    .range_start_ceiling(start)
                    .and_then(|ceiling| (ceiling <= end).then_some(true)),
                (None, None) => self
                    .range_start_ceiling(start)
                    .zip(
                        [self.range_end_floor(end), self.integer_floor(index_ty.semantic_id())]
                            .into_iter()
                            .flatten()
                            .max(),
                    )
                    .and_then(|(ceiling, floor)| (ceiling <= floor).then_some(true)),
            }
        };
        RangeFacts { step, ascends, ascending_only: false, specialize_direction: self.device.role.is_some() }
    }

    /// Whether this expression names a size parameter, or an immutable alias
    /// of one, whose positivity follows from the currently active lane domain.
    fn lane_positive_size_parameter(&self, expr: &HirExpression) -> bool {
        let mut source = expr;
        loop {
            match &source.kind {
                HirExpressionKind::Path(def_id) => {
                    let parameter = if self.signature.size_params.contains_key(def_id) {
                        Some(*def_id)
                    } else {
                        self.signature.size_parameter_aliases.get(def_id).copied()
                    };
                    return parameter
                        .is_some_and(|parameter| self.device.lane_positive_size_params.contains(&parameter));
                }
                HirExpressionKind::Widen { operand, .. } | HirExpressionKind::Conversion { source: operand, .. } => {
                    source = operand;
                }
                _ => return false,
            }
        }
    }

    /// The greatest value a range start can hold, when an enclosing shaped-loop
    /// coordinate bound constrains it.
    fn range_start_ceiling(&self, start: &HirExpression) -> Option<i128> {
        let mut source = start;
        loop {
            match &source.kind {
                HirExpressionKind::Path(def_id) => {
                    return self
                        .aux
                        .guard_ceilings
                        .iter()
                        .filter(|(guarded, _)| guarded == def_id)
                        .map(|(_, ceiling)| *ceiling)
                        .min();
                }
                HirExpressionKind::Widen { operand, .. } => {
                    source = operand;
                }
                _ => return None,
            }
        }
    }

    /// The least value a range end can hold, when its expression bounds it.
    fn range_end_floor(&self, end: &HirExpression) -> Option<i128> {
        let mut floors = Vec::new();
        if let HirExpressionKind::Path(def_id) = &end.kind {
            if self.signature.size_params.contains_key(def_id) {
                floors.push(0);
            }
            floors.extend(
                self.aux
                    .guard_floors
                    .iter()
                    .filter(|(guarded, _)| guarded == def_id)
                    .map(|(_, floor)| *floor),
            );
        }
        floors.extend(end.ty.and_then(|ty| self.integer_floor(ty)));
        floors.into_iter().max()
    }

    /// Record the floors an `si` condition proves for immutable bindings, for
    /// the then-block that lowers next: `x ≽ c`, `x ≻ c`, `c ≼ x` and `c ≺ x`
    /// with `c` an integer literal, joined by `and`.
    pub(in crate::lower) fn record_guard_floors(&mut self, cond: &HirExpression) {
        let HirExpressionKind::Binary(op, lhs, rhs) = &cond.kind else {
            return;
        };
        let literal = radix_semantic::passes::const_int_value;
        let (bound, floor) = match op {
            HirBinOp::And => {
                self.record_guard_floors(lhs);
                self.record_guard_floors(rhs);
                return;
            }
            HirBinOp::GtEq => (lhs, literal(rhs)),
            HirBinOp::Gt => (lhs, literal(rhs).and_then(|c| c.checked_add(1))),
            HirBinOp::LtEq => (rhs, literal(lhs)),
            HirBinOp::Lt => (rhs, literal(lhs).and_then(|c| c.checked_add(1))),
            _ => return,
        };
        if let (HirExpressionKind::Path(def_id), Some(floor)) = (&bound.kind, floor)
            && bound.ty.is_some_and(|ty| self.is_integer_type(ty))
            && self.binding_is_immutable(*def_id)
        {
            self.aux.guard_floors.push((*def_id, floor));
        }
    }

    /// Whether a type is an integer (`numerus` of any width).
    fn is_integer_type(&self, ty: radix_types::TypeId) -> bool {
        let (_, carrier) = self.types.peel_access_marker(ty);
        matches!(
            self.types.get(carrier),
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
        )
    }

    /// Give an immutable `let` the floor of its initializer, so a guard on a
    /// binding still bounds a range over a copy of it (`if n ≽ 1 { let i32 m ←
    /// n; for range 0 ‥ m … }`). A literal is its own floor; any other
    /// initializer must have the binding's own type, since a store into a
    /// narrower type may not keep the value.
    pub(in crate::lower) fn record_copy_floor(&mut self, local: &radix_hir::HirLocal) {
        let Some(init) = &local.init else {
            return;
        };
        if local.mutable || !self.binding_is_immutable(local.def_id) {
            return;
        }
        let floor = if let Some(value) = radix_semantic::passes::const_int_value(init) {
            Some(value)
        } else {
            let same_type = match (local.ty.or(init.ty), init.ty) {
                (Some(binding), Some(value)) => self.types.equals(binding, value),
                _ => false,
            };
            same_type.then(|| self.range_end_floor(init)).flatten()
        };
        if let Some(floor) = floor {
            self.aux.guard_floors.push((local.def_id, floor));
        }
    }

    /// Whether a binding is an immutable local, so a fact proven about it
    /// holds for as long as it is in scope.
    fn binding_is_immutable(&self, def_id: DefId) -> bool {
        if self.closures.shared_bindings.contains(&def_id) {
            return false;
        }
        self.bindings.get(&def_id).is_some_and(|binding| {
            self.storage
                .locals
                .iter()
                .find(|local| local.id == binding.local)
                .is_some_and(|local| !local.mutable)
        })
    }

    /// The least value of a sized integer type.
    fn integer_floor(&self, ty: radix_types::TypeId) -> Option<i128> {
        let (_, carrier) = self.types.peel_access_marker(ty);
        match self.types.get(carrier) {
            Type::SizedNumeric(Primitive::Int, width) => width.integer_range().map(|(min, _)| min),
            _ => None,
        }
    }

    /// Validate a positive explicit stride, negating it once for descending bounds.
    /// Emit a runtime panic for zero/negative strides. All locals use `index_ty`;
    /// normal paths jump to the preallocated `exit` block, not a new loop body.
    ///
    /// `facts` drops the parts already proven at compile time: a positive literal
    /// step needs no positivity check (and so no panic path, which a device lane
    /// kernel cannot carry), and literal bounds fix the direction.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_range_stride(
        &mut self,
        start: MirLocalId,
        end: MirLocalId,
        step: MirLocalId,
        facts: RangeFacts,
        exit: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        if !facts.positive_step() {
            let positive = self.binary_temp(
                MirBinOp::Gt,
                MirOperand::Place(MirPlace::local(step)),
                MirOperand::Constant(MirConstant::Int(0)),
                bivalens,
                span,
            );
            let direction_id = self.fresh_block(span);
            let trap_id = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: positive, then_block: direction_id, else_block: trap_id },
                span,
            );

            self.switch_to(trap_id);
            let message = MirOperand::Constant(MirConstant::String(self.context.diagnostics.range_step_not_positive));
            let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: numquam },
                },
                span,
            });
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            self.switch_to(direction_id);
        }

        let descend_id = match facts.ascends {
            Some(true) => {
                self.terminate_current(MirTerminatorKind::Goto(exit), span);
                return;
            }
            Some(false) => {
                let descend_id = self.fresh_block(span);
                self.terminate_current(MirTerminatorKind::Goto(descend_id), span);
                descend_id
            }
            None => {
                let ascends = self.binary_temp(
                    MirBinOp::LtEq,
                    MirOperand::Place(MirPlace::local(start)),
                    MirOperand::Place(MirPlace::local(end)),
                    bivalens,
                    span,
                );
                let descend_id = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: ascends, then_block: exit, else_block: descend_id },
                    span,
                );
                descend_id
            }
        };

        self.switch_to(descend_id);
        let negated = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::Neg, operand: MirOperand::Place(MirPlace::local(step)) },
            index_ty,
            span,
        );
        self.assign(MirPlace::local(step), negated, index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(exit), span);
    }

    /// Assign +1 for ascending/equal bounds or -1 for descending bounds.
    /// Both paths initialize `step` before jumping to the supplied condition block.
    pub(super) fn lower_default_range_step(
        &mut self,
        index: MirLocalId,
        end: MirLocalId,
        step: MirLocalId,
        cond_id: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        let positive_step_id = self.fresh_block(span);
        let negative_step_id = self.fresh_block(span);
        let ascends = self.binary_temp(
            MirBinOp::LtEq,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(end)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: ascends,
                then_block: positive_step_id,
                else_block: negative_step_id,
            },
            span,
        );

        self.switch_to(positive_step_id);
        self.assign(MirPlace::local(step), MirOperand::Constant(MirConstant::Int(1)), index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);

        self.switch_to(negative_step_id);
        self.assign(
            MirPlace::local(step),
            MirOperand::Constant(MirConstant::Int(-1)),
            index_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);
    }

    /// Inclusive edges of a range counter's integer carrier, or `None` for no guard.
    ///
    /// Sized integer carriers use their own width, including unsigned `u64`: signed
    /// edges become `Int` constants and unsigned edges become `UInt`. Noninteger
    /// widths or failed constant conversions return `None`. Bare `numerus` uses
    /// the `i64` edges only when `context.range_guard_i64_edges` is enabled; other
    /// carriers, including unbounded integers, have no edge constants here.
    pub(super) fn range_carrier_edges(&self, ty: MirType) -> Option<(MirConstant, MirConstant)> {
        let (_, carrier) = self.types.peel_access_marker(ty.semantic_id());
        match self.types.get(carrier) {
            Type::SizedNumeric(Primitive::Int, width) => {
                let (min, max) = width.integer_range()?;
                if width.is_unsigned_int() {
                    Some((
                        MirConstant::UInt(u64::try_from(min).ok()?),
                        MirConstant::UInt(u64::try_from(max).ok()?),
                    ))
                } else {
                    Some((
                        MirConstant::Int(i64::try_from(min).ok()?),
                        MirConstant::Int(i64::try_from(max).ok()?),
                    ))
                }
            }
            Type::Primitive(Primitive::Int) if self.context.uses_range_guard_i64_edges() => {
                Some((MirConstant::Int(i64::MIN), MirConstant::Int(i64::MAX)))
            }
            _ => None,
        }
    }

    /// Advance a range counter, guarding carrier overflow when `guard` is present.
    ///
    /// The current counter has already passed admission against a bound in the same
    /// integer carrier. With a settled nonzero stride, the guard compares it with
    /// the hoisted brink: `max - step` for a positive stride, `min - step` otherwise.
    /// Crossing the brink means the candidate lies past the carrier and therefore
    /// past the bound, so exit without executing or storing the overflowing add.
    /// This avoids a spurious arithmetic trap after the last admitted iteration.
    ///
    /// `guard` must come from `lower_range_guard_parts` for this counter type and
    /// settled stride. Its sign operand must be available across back edges, not
    /// a block-local value ID. `None` emits an ordinary add with no carrier check;
    /// subsequent arithmetic behavior belongs to the MIR consumer. In particular,
    /// `u64` is guarded when `range_carrier_edges` supplies its unsigned constants.
    ///
    /// Requires allocated counter/step locals and condition/exit blocks in this
    /// function. Terminates the frontier with paths to `cond_id` or `exit_id`;
    /// callers select the loop exit separately.
    pub(super) fn lower_guarded_range_increment(
        &mut self,
        index: MirLocalId,
        step: MirLocalId,
        guard: Option<&RangeGuardParts>,
        cond_id: MirBlockId,
        exit_id: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        let Some(guard) = guard else {
            // No guard was requested for this carrier. Keep the plain add rather than
            // pretending the admission test also proves headroom for the next stride.
            let next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Place(MirPlace::local(step)),
                index_ty,
                span,
            );
            self.assign(MirPlace::local(index), next, index_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(cond_id), span);
            return;
        };
        let Some(sign) = &guard.sign else {
            // A walk proven to ascend only nears the carrier's top edge.
            let advance_id = self.fresh_block(span);
            let past_brink = self.binary_temp(
                MirBinOp::Gt,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Place(MirPlace::local(guard.brink)),
                bivalens,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: past_brink, then_block: exit_id, else_block: advance_id },
                span,
            );
            self.switch_to(advance_id);
            let next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Place(MirPlace::local(step)),
                index_ty,
                span,
            );
            self.assign(MirPlace::local(index), next, index_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(cond_id), span);
            return;
        };
        let ascending_id = self.fresh_block(span);
        let descending_id = self.fresh_block(span);
        let advance_id = self.fresh_block(span);

        // The stride's sign is loop-invariant and was computed once before
        // the walk; every back edge only reads it.
        self.terminate_current(
            MirTerminatorKind::Branch { condition: sign.clone(), then_block: ascending_id, else_block: descending_id },
            span,
        );

        self.switch_to(ascending_id);
        // The brink (the carrier edge this sign advances toward, minus the
        // stride) was computed once before the walk; the per-edge test only
        // reads it.
        let fits_ascending = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(guard.brink)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: fits_ascending, then_block: exit_id, else_block: advance_id },
            span,
        );

        self.switch_to(descending_id);
        let fits_descending = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(guard.brink)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: fits_descending, then_block: exit_id, else_block: advance_id },
            span,
        );

        self.switch_to(advance_id);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(step)),
            index_ty,
            span,
        );
        self.assign(MirPlace::local(index), next, index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(cond_id), span);
    }

    /// Hoist the settled stride's sign and carrier brink before the first admission.
    ///
    /// Caller supplies an open frontier, a nonzero stride local of `index_ty`, edges
    /// from `range_carrier_edges`, and an allocated continuation block. Select `max`
    /// for a positive stride or `min` otherwise before computing `edge - stride`:
    /// this keeps subtraction in the integer carrier, unlike subtracting a positive
    /// stride from `min` or a negative stride from `max`. The sign is a temp operand
    /// and the brink a local so both survive the setup blocks and every back edge.
    /// Ends with a goto to `continuation`; `lower_guarded_range_increment` later
    /// reads the returned parts without changing them. A walk proven to ascend
    /// (`ascending`) has a positive stride, so its brink is `max - stride` and
    /// no sign is tested.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_range_guard_parts(
        &mut self,
        step: MirLocalId,
        carrier_min: MirConstant,
        carrier_max: MirConstant,
        ascending: bool,
        continuation: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) -> RangeGuardParts {
        let brink = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: brink, name: None, ty: index_ty, mutable: true, span });
        if ascending {
            self.assign(MirPlace::local(brink), MirOperand::Constant(carrier_max), index_ty, span);
            let reduced = self.binary_temp(
                MirBinOp::Sub,
                MirOperand::Place(MirPlace::local(brink)),
                MirOperand::Place(MirPlace::local(step)),
                index_ty,
                span,
            );
            self.assign(MirPlace::local(brink), reduced, index_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(continuation), span);
            return RangeGuardParts { sign: None, brink };
        }
        let sign = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(step)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            span,
        );
        let descending_init_id = self.fresh_block(span);
        let reduce_id = self.fresh_block(span);
        self.assign(MirPlace::local(brink), MirOperand::Constant(carrier_max), index_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: sign.clone(),
                then_block: reduce_id,
                else_block: descending_init_id,
            },
            span,
        );
        self.switch_to(descending_init_id);
        self.assign(MirPlace::local(brink), MirOperand::Constant(carrier_min), index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(reduce_id), span);
        self.switch_to(reduce_id);
        let reduced = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Place(MirPlace::local(brink)),
            MirOperand::Place(MirPlace::local(step)),
            index_ty,
            span,
        );
        self.assign(MirPlace::local(brink), reduced, index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(continuation), span);
        RangeGuardParts { sign: Some(sign), brink }
    }
}

/// The walk's stride as far as compile time knows it.
#[derive(Clone, Copy)]
pub(super) enum StepFact {
    /// No written stride: unit, with its sign taken from the bounds.
    Default,
    /// A written literal stride.
    Literal(i128),
    /// A size-extent stride proven positive by an active lane domain.
    ProvenPositive,
    /// A written stride known only at run time.
    Unknown,
}

/// Compile-time facts about a range walk (see `FunctionBuilder::range_facts`):
/// its stride, and its direction when the bounds prove it.
#[derive(Clone, Copy)]
pub(super) struct RangeFacts {
    pub(super) step: StepFact,
    pub(super) ascends: Option<bool>,
    /// The syntax guarantees a positive, ascending walk, while an authored step
    /// still requires its unconditional run-time positivity check.
    pub(super) ascending_only: bool,
    /// Direction-only fast paths target device functions; applying them to ordinary
    /// scalar host loops changes their backend CFG shape.
    pub(super) specialize_direction: bool,
}

impl RangeFacts {
    /// A written stride is a positive literal or an extent proven positive in
    /// the active lane domain, so it needs no run-time check or panic path.
    pub(super) fn positive_step(self) -> bool {
        matches!(self.step, StepFact::Literal(step) if step > 0) || matches!(self.step, StepFact::ProvenPositive)
    }

    /// The walk ascends with a positive stride, so it needs no sign test and
    /// no descending arm.
    pub(super) fn ascending_walk(self) -> bool {
        self.specialize_direction
            && self.ascends == Some(true)
            && (self.ascending_only || matches!(self.step, StepFact::Default) || self.positive_step())
    }

    /// Mark an implied-zero range as ascending-only without suppressing step validation.
    pub(super) fn with_ascending_only(mut self) -> Self {
        self.ascends = Some(true);
        self.ascending_only = true;
        self.specialize_direction = true;
        self
    }

    /// An exclusive ascending unit walk cannot overflow its carrier: the
    /// admitted counter is below the bound, which fits the carrier, so the
    /// next counter fits too.
    pub(super) fn needs_no_guard(self, kind: HirRangeKind) -> bool {
        self.ascending_walk()
            && matches!(kind, HirRangeKind::Exclusive)
            && matches!(self.step, StepFact::Default | StepFact::Literal(1))
    }
}

/// One walk's condition block and its two successors, for
/// `FunctionBuilder::lower_range_admission`.
#[derive(Clone, Copy)]
pub(super) struct RangeAdmission {
    pub(super) cond_id: MirBlockId,
    pub(super) index: MirLocalId,
    pub(super) bound: MirLocalId,
    pub(super) step: MirLocalId,
    pub(super) kind: HirRangeKind,
    pub(super) ascending: bool,
    pub(super) body: MirBlockId,
    pub(super) exit: MirBlockId,
}

/// Whether `block` references `target` in any expression path.
fn block_reads_def(block: &HirBlock, target: DefId) -> bool {
    struct Finder {
        target: DefId,
        found: bool,
    }
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(expr.kind, HirExpressionKind::Path(def_id) if def_id == self.target) {
                self.found = true;
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder { target, found: false };
    radix_hir::visit::walk_block(&mut finder, block);
    finder.found
}

/// Whether `expr` references `target` in any expression path.
fn expr_reads_def(expr: &HirExpression, target: DefId) -> bool {
    struct Finder {
        target: DefId,
        found: bool,
    }
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(expr.kind, HirExpressionKind::Path(def_id) if def_id == self.target) {
                self.found = true;
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder { target, found: false };
    radix_hir::visit::walk_expr(&mut finder, expr);
    finder.found
}
