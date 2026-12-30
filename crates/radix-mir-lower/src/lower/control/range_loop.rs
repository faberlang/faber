//! Range loops: range iteration and products, binders, strides and default steps,
//! carrier edges, and the guarded increment.

use super::{
    BreakableContext, DefId, FunctionBuilder, HirBinOp, HirBlock, HirExpression, HirExpressionKind,
    HirExpressionLoweringVisitor, HirId, HirRangeKind, HirVisitor, LocalBinding, MirBinOp, MirBlockId, MirCollectionOp,
    MirConstant, MirError, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand, MirPlace, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminatorKind, MirType, MirValueKind, Primitive, RangeGuardParts, RangeIteraLowering,
    RangeIteraOutcome, RangeLockstepExtraKind, RangeProductAxis, Span, Symbol, Type, TypeId, coordinate_type,
    terminator_successors,
};

impl FunctionBuilder<'_> {
    /// Evaluate start/end/step once, then any optional reduction identity, and build a sign-split
    /// numeric range walk. Use the body's binder type if found, otherwise infer the counter
    /// carrier from bounds. Mutable binders copy the counter; continue increments, break exits.
    /// Failed bound/step/identity lowering stops before constructing the loop body.
    pub(super) fn lower_range_itera(&mut self, range: &RangeIteraLowering<'_>) -> Option<RangeIteraOutcome> {
        self.lower_range_itera_with_setup(range, |_, _, _, _, _| Some(()), None, None)
    }

    pub(super) fn lower_range_itera_with_setup(
        &mut self,
        range: &RangeIteraLowering<'_>,
        setup: impl FnOnce(&mut Self, MirLocalId, MirLocalId, MirLocalId, MirType) -> Option<()>,
        primary_extra: Option<usize>,
        ordinal_binding: Option<MirLocalId>,
    ) -> Option<RangeIteraOutcome> {
        if !range.extras.is_empty() && radix_hir::unbounded_range_direction(range.end).is_some() {
            self.errors
                .push(MirError::not_yet(range.span, "lockstep extras on unbounded range"));
            return None;
        }
        if let Some(direction) = radix_hir::unbounded_range_direction(range.end) {
            return self.lower_unbounded_range_itera(range, direction);
        }
        let binder_ty = range
            .body
            .zip(range.binding)
            .and_then(|(body, binding)| coordinate_type(body, binding))
            .map_or_else(
                || self.range_index_ty(&[Some(range.start), Some(range.end), range.step]),
                MirType::semantic,
            );
        // Joined ranges need a signed full-width cursor, even for unsigned binders.
        let index_ty = if range.extras.is_empty() {
            binder_ty
        } else {
            MirType::semantic(self.types.primitive(Primitive::Int))
        };
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));

        // Joined countdowns still need a wide-aware lockstep representation.
        if range.descending
            && !range.extras.is_empty()
            && range
                .step
                .and_then(|step| step.ty)
                .is_some_and(|ty| self.wide_range_bound_narrows(ty, index_ty))
        {
            self.errors
                .push(MirError::not_yet(range.span, "wide countdown stride"));
            return None;
        }

        // Keep a wide countdown magnitude in its authored carrier until the
        // remaining distance proves that narrowing it is safe.
        let countdown = range.descending;
        let step_ty = if countdown && range.extras.is_empty() {
            range
                .step
                .and_then(|step| step.ty)
                .filter(|&ty| self.wide_range_bound_narrows(ty, index_ty))
                .map_or(index_ty, MirType::semantic)
        } else {
            index_ty
        };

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
                let binder = if binder_ty == index_ty {
                    self.range_binder_local(index, range.mutable, name, index_ty, range.span)
                } else {
                    let local = self.next_local_id();
                    self.storage.locals.push(MirLocalDecl {
                        id: local,
                        name: Some(name),
                        ty: binder_ty,
                        mutable: true,
                        span: range.span,
                    });
                    local
                };
                self.bindings
                    .insert(binding, LocalBinding { local: binder, ty: binder_ty });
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
            let local = if let Some(local) = ordinal_binding {
                local
            } else {
                let local = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: local,
                    name: None,
                    ty: ordinal_ty,
                    mutable: true,
                    span: range.span,
                });
                local
            };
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

        let start_local = if countdown {
            let local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: local,
                name: None,
                ty: index_ty,
                mutable: false,
                span: range.span,
            });
            Some(local)
        } else {
            None
        };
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
            ty: step_ty,
            mutable: false,
            span: range.span,
        });

        // The start may terminate (for example through an error-channel exit); never
        // append evaluation of the remaining source or identity to that closed path.
        self.lower_range_bound(range.start, MirPlace::local(index), index_ty)?;
        if !self.current_is_open() {
            return None;
        }
        if let Some(start_local) = start_local {
            self.assign(
                MirPlace::local(start_local),
                MirOperand::Place(MirPlace::local(index)),
                index_ty,
                range.span,
            );
        }
        self.lower_range_bound(range.end, MirPlace::local(end_local), index_ty)?;
        if !self.current_is_open() {
            return None;
        }
        let carried_frame = self.scopes.carried_reduces.last().filter(|frame| {
            range.extras.is_empty()
                && !range.descending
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
        // Direct two-bound heads, like implied ascending heads, never reverse
        // direction when their written bounds are inverted.
        let facts = self
            .range_facts(range.start, range.end, range.step, index_ty, range.implied_start)
            .with_ascending_only();
        // The increment guard's loop-invariant parts (the stride's sign and
        // the carrier brink) are computed once, before the walk, wherever the
        // guard applies: the stride settling falls into a guard setup block
        // rather than the walk's condition block, and the guard on every
        // back edge only reads the hoisted parts.
        let carrier_edges = if countdown || facts.needs_no_guard(range.kind) {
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
            step_ty,
            range.span,
        )?;
        if let Some(companion_setup) = companion_setup {
            self.switch_to(companion_setup);
            setup(self, index, end_local, step_local, index_ty)?;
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
        if let Some(start_local) = start_local {
            self.lower_countdown_admission(
                cond_id,
                start_local,
                end_local,
                index,
                range.kind,
                body_id,
                after_id,
                bivalens,
                index_ty,
                range.span,
            );
        } else {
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
        }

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

        let (lowered_body, _) =
            self.with_breakable(Some(increment_id), after_id, range.hir_id, range.target_id, |builder| {
                builder.switch_to(body_id);
                let first_element = primary_extra.map_or(binder.unwrap_or(index), |n| extra_locals[n]);
                builder.with_first_reduction_element(first_element, |builder| {
                    if let Some(binder) = binder {
                        if binder_ty == index_ty {
                            builder.copy_range_binder(binder, index, index_ty, range.span);
                        } else {
                            let value = builder.convert_operand_to(
                                MirOperand::Place(MirPlace::local(index)),
                                index_ty,
                                binder_ty.semantic_id(),
                                range.span,
                            );
                            builder.assign(MirPlace::local(binder), value, binder_ty, range.span);
                        }
                    }
                    if let Some(ordinal) = ordinal {
                        for (extra, local) in range.extras.iter().zip(&extra_locals) {
                            let (member, member_ty) = match &extra.kind {
                                RangeLockstepExtraKind::Range { start, end, stride, kind, descending, ty, .. } => {
                                    // Advance only when another member is actually needed: the
                                    // last member may already lie at the carrier edge.
                                    let number = MirType::semantic(self.types.primitive(Primitive::Int));
                                    let advance = builder.binary_temp(
                                        MirBinOp::Gt,
                                        MirOperand::Place(MirPlace::local(ordinal)),
                                        MirOperand::Constant(MirConstant::Int(0)),
                                        bivalens,
                                        range.span,
                                    );
                                    let next = builder.fresh_block(range.span);
                                    let first = builder.fresh_block(range.span);
                                    let ready = builder.fresh_block(range.span);
                                    builder.terminate_current(
                                        MirTerminatorKind::Branch {
                                            condition: advance,
                                            then_block: next,
                                            else_block: first,
                                        },
                                        range.span,
                                    );
                                    builder.switch_to(first);
                                    if *descending {
                                        let seeded = if matches!(kind, HirRangeKind::Exclusive) {
                                            builder.binary_temp(
                                                MirBinOp::Sub,
                                                MirOperand::Place(MirPlace::local(*end)),
                                                MirOperand::Constant(MirConstant::Int(1)),
                                                number,
                                                range.span,
                                            )
                                        } else {
                                            MirOperand::Place(MirPlace::local(*end))
                                        };
                                        builder.assign(MirPlace::local(*start), seeded, number, range.span);
                                    }
                                    builder.terminate_current(MirTerminatorKind::Goto(ready), range.span);
                                    builder.switch_to(next);
                                    let value = builder.binary_temp(
                                        if *descending { MirBinOp::Sub } else { MirBinOp::Add },
                                        MirOperand::Place(MirPlace::local(*start)),
                                        MirOperand::Place(MirPlace::local(*stride)),
                                        number,
                                        range.span,
                                    );
                                    builder.assign(MirPlace::local(*start), value, number, range.span);
                                    builder.terminate_current(MirTerminatorKind::Goto(ready), range.span);
                                    builder.switch_to(ready);
                                    let member = MirOperand::Place(MirPlace::local(*start));
                                    let member = if builder.types.equals(*ty, number.semantic_id()) {
                                        member
                                    } else {
                                        builder.convert_operand_to(member, number, *ty, range.span)
                                    };
                                    (member, MirType::semantic(*ty))
                                }
                                RangeLockstepExtraKind::Tensor { base, element, flat } => {
                                    let ty = MirType::semantic(*element);
                                    if *flat {
                                        let mut place = base.clone();
                                        place
                                            .projections
                                            .push(super::MirProjection::Index(MirOperand::Place(MirPlace::local(
                                                ordinal,
                                            ))));
                                        (MirOperand::Place(place), ty)
                                    } else {
                                        let indexes = builder.scan_index_list(
                                            vec![MirOperand::Place(MirPlace::local(ordinal))],
                                            range.span,
                                        )?;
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
                                }
                            };
                            builder.assign(MirPlace::local(*local), member, member_ty, range.span);
                        }
                    }
                    match (binder, range.body) {
                        (Some(_), Some(body)) => {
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
                                builder.lower_guarded_loop_body(
                                    body,
                                    range.guard_prelude_len,
                                    range.guard,
                                    range.filter,
                                )?;
                            }
                            Some(())
                        }
                        (None, None) if range.fold_counter => {
                            let value = if builder
                                .scopes
                                .return_target
                                .reduction_fold()
                                .is_some_and(|fold| {
                                    matches!(
                                        fold.op,
                                        radix_hir::HirReductionOp::First | radix_hir::HirReductionOp::Count
                                    )
                                }) {
                                MirOperand::Constant(MirConstant::Bool(true))
                            } else {
                                MirOperand::Place(MirPlace::local(first_element))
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
            if let Some(start_local) = start_local {
                self.lower_countdown_advance(
                    start_local,
                    index,
                    step_local,
                    step_ty,
                    body_id,
                    after_id,
                    bivalens,
                    index_ty,
                    range.span,
                );
            } else {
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
            }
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
            lane_exit: None,
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: range.hir_id,
            target_id: range.target_id,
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

    /// Recognize the synthetic nest produced for a comma-separated range head.
    /// Authored nested blocks and extents depending on an earlier binder stay nested.
    pub(in crate::lower) fn lower_comma_range_product(&mut self, expr: &HirExpression) -> Option<Option<MirOperand>> {
        let mut current = expr;
        let mut ranges = Vec::new();
        let mut bindings = Vec::new();
        let mut clause_ids = Vec::new();
        let mut mutable_head = None;
        let mut prefix_body = None;
        loop {
            let HirExpressionKind::For {
                mode: radix_hir::HirForMode::Range,
                coordinates,
                filum: None,
                binding,
                binding_name,
                iter,
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable,
                ..
            } = &current.kind
            else {
                break;
            };
            if !coordinates.is_empty()
                || !matches!(iter.kind, HirExpressionKind::Range { .. })
                || mutable_head.is_some_and(|value| value != *mutable)
                || (!bindings.is_empty() && expr_has_mut_call(iter))
                || bindings.iter().any(|(id, _)| expr_reads_def(iter, *id))
            {
                break;
            }
            mutable_head = Some(*mutable);
            ranges.push((**iter).clone());
            bindings.push((*binding, *binding_name));
            clause_ids.push(current.id);
            let nested = if body.end.is_none() && body.breakable.is_none() && body.expr.is_none() {
                match body.statements.as_slice() {
                    [statement] => match &statement.kind {
                        radix_hir::HirStatementKind::Expr(inner) if inner.span == expr.span => Some(inner),
                        _ => None,
                    },
                    _ => None,
                }
            } else {
                None
            };
            if let Some(inner) = nested.filter(|_| *guard_prelude_len == 0 && guard.is_none() && filter.is_none()) {
                if matches!(inner.kind, HirExpressionKind::For { .. }) {
                    prefix_body = Some(body);
                    current = inner;
                    continue;
                }
            }
            let lockstep = nested
                .and_then(|inner| match &inner.kind {
                    HirExpressionKind::ForLockstep {
                        sources,
                        coordinates,
                        bindings: aligned_bindings,
                        body: aligned_body,
                        guard_prelude_len: aligned_guard_len,
                        guard: aligned_guard,
                        filter: aligned_filter,
                        thread: None,
                        ..
                    } if *guard_prelude_len == 0
                        && guard.is_none()
                        && filter.is_none()
                        && coordinates.is_empty()
                        && sources.len() >= 2
                        && sources.len() == aligned_bindings.len()
                        && sources.iter().all(|source| {
                            matches!(source.kind, HirExpressionKind::Range { .. })
                                && !expr_has_mut_call(source)
                                && bindings.iter().all(|(id, _)| !expr_reads_def(source, *id))
                        }) =>
                    {
                        let number = MirType::semantic(self.types.primitive(Primitive::Int));
                        let mut captures: Vec<_> = sources.iter().map(|source| (source, number)).collect();
                        if *aligned_guard_len == 0 && aligned_guard.is_none() && aligned_filter.is_none() {
                            let previous = bindings
                                .iter()
                                .chain(aligned_bindings)
                                .map(|(id, _)| *id)
                                .collect();
                            captures.extend(self.collect_comma_range_captures(expr, aligned_body, previous));
                        }
                        Some(captures)
                    }
                    _ => None,
                })
                .or_else(|| {
                    let previous = bindings.iter().map(|(id, _)| *id).collect();
                    let captures = self.collect_comma_range_captures(expr, body, previous);
                    (!captures.is_empty()).then_some(captures)
                });
            if lockstep.is_none() {
                return None;
            }
            return Some(self.lower_itera_range_expr_guarded(
                &ranges,
                &bindings,
                *mutable,
                body,
                expr,
                (*guard_prelude_len, guard.as_ref(), filter.as_deref()),
                lockstep.as_deref(),
                Some(&clause_ids),
            ));
        }
        if ranges.len() >= 2 {
            let body = prefix_body?;
            let previous = bindings.iter().map(|(id, _)| *id).collect();
            let captures = self.collect_comma_range_captures(expr, body, previous);
            if captures.is_empty() {
                return None;
            }
            return Some(self.lower_itera_range_expr_guarded(
                &ranges,
                &bindings,
                mutable_head?,
                body,
                expr,
                (0, None, None),
                (!captures.is_empty()).then_some(captures.as_slice()),
                Some(&clause_ids),
            ));
        }
        None
    }

    /// Capture independent comma axes after a range with coordinate binders.
    pub(in crate::lower) fn lower_coordinate_range_product(
        &mut self,
        expr: &HirExpression,
    ) -> Option<Option<MirOperand>> {
        if self.is_device_lowering() {
            return None;
        }
        let HirExpressionKind::For {
            mode: radix_hir::HirForMode::Range,
            coordinates,
            filum: None,
            binding,
            binding_name,
            iter,
            body,
            mutable,
            ..
        } = &expr.kind
        else {
            return None;
        };
        let HirExpressionKind::Range { start, end, step, .. } = &iter.kind else {
            return None;
        };
        if radix_hir::unbounded_range_direction(end).is_some() {
            return None;
        }
        let previous = std::iter::once(*binding)
            .chain(coordinates.iter().map(|(id, _)| *id))
            .collect();
        let inner = self.collect_comma_range_captures(expr, body, previous);
        if inner.is_empty()
            || (coordinates.is_empty()
                && inner
                    .iter()
                    .all(|(source, _)| matches!(source.kind, HirExpressionKind::Range { .. })))
        {
            return None;
        }
        let ty = coordinate_type(body, *binding).map_or_else(
            || self.range_index_ty(&[Some(start), Some(end), step.as_deref()]),
            MirType::semantic,
        );
        let mut captures = vec![(iter.as_ref(), ty)];
        captures.extend(inner);
        let saved = self.captured_head_values.clone();
        let next = self.fresh_block(expr.span);
        let result = if self.capture_comma_head_values(&captures, next).is_some() {
            self.switch_to(next);
            self.lower_itera_expr(
                radix_hir::HirForMode::Range,
                coordinates,
                *binding,
                *binding_name,
                *mutable,
                iter,
                body,
                expr,
            )
        } else {
            None
        };
        self.captured_head_values = saved;
        Some(result)
    }

    /// Capture independent range clauses following an aligned range clause.
    pub(in crate::lower) fn lower_comma_lockstep_product(
        &mut self,
        expr: &HirExpression,
    ) -> Option<Option<MirOperand>> {
        let HirExpressionKind::ForLockstep { sources, coordinates, bindings, body, thread: None, .. } = &expr.kind
        else {
            return None;
        };
        if sources.len() < 2
            || sources.len() != bindings.len()
            || (self.is_device_lowering()
                && sources
                    .iter()
                    .any(|source| !matches!(source.kind, HirExpressionKind::Range { .. })))
        {
            return None;
        }
        let previous = bindings
            .iter()
            .chain(coordinates)
            .map(|(id, _)| *id)
            .collect();
        let captures = self.collect_comma_range_captures(expr, body, previous);
        if captures.is_empty() {
            return None;
        }
        let saved = self.captured_head_values.clone();
        let result =
            self.lower_itera_lockstep_expr_with_capture(sources, coordinates, bindings, body, expr, Some(&captures));
        self.captured_head_values = saved;
        Some(result)
    }

    pub(super) fn collect_comma_range_captures<'a>(
        &self,
        expr: &HirExpression,
        body: &'a HirBlock,
        mut previous: Vec<DefId>,
    ) -> Vec<(&'a HirExpression, MirType)> {
        let mut captures = Vec::new();
        let mut pending = Vec::new();
        let collection_type = |source: &HirExpression| {
            if self.is_device_lowering() {
                return None;
            }
            let ty = source.ty?;
            let semantic = match self.normalized_type(ty) {
                Type::Ref(_, inner) => *inner,
                _ => ty,
            };
            matches!(
                self.types.get(semantic),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } | Type::Tensor(..)
            )
            .then_some(MirType::semantic(ty))
        };
        let mut block = body;
        loop {
            let Some((statement, prelude)) = block.statements.split_last() else {
                break;
            };
            if block.end.is_some() || block.breakable.is_some() || block.expr.is_some() {
                break;
            }
            // Coordinate aliases and binder conversions remain in the per-iteration
            // prelude. Track their definitions without moving their effects.
            for statement in prelude {
                let radix_hir::HirStatementKind::Local(local) = &statement.kind else {
                    return captures;
                };
                let source = local.init.as_ref().map(|init| match &init.kind {
                    HirExpressionKind::Conversion { source, .. } => source.as_ref(),
                    _ => init,
                });
                if local.mutable
                    || local.is_await
                    || local.await_store.is_some()
                    || !matches!(source.map(|init| &init.kind),
                        Some(HirExpressionKind::Path(def)) if previous.contains(def))
                {
                    return captures;
                }
                previous.push(local.def_id);
            }
            let radix_hir::HirStatementKind::Expr(inner) = &statement.kind else {
                break;
            };
            if inner.span != expr.span {
                break;
            }
            if let HirExpressionKind::ForLockstep {
                sources,
                coordinates,
                bindings,
                body: inner_body,
                guard,
                filter,
                thread: None,
                ..
            } = &inner.kind
            {
                if sources.len() < 2 || sources.len() != bindings.len() {
                    break;
                }
                // Capture independent sources in authored order, stopping before a
                // dependent or unsupported source rather than moving past it.
                let number = MirType::semantic(self.types.primitive(Primitive::Int));
                let mut prefix = 0;
                for source in sources {
                    if expr_has_mut_call(source) || previous.iter().any(|id| expr_reads_def(source, *id)) {
                        break;
                    }
                    let ty = match &source.kind {
                        HirExpressionKind::Range { end, .. } if radix_hir::unbounded_range_direction(end).is_none() => {
                            number
                        }
                        HirExpressionKind::Range { .. } => break,
                        _ => {
                            let Some(ty) = collection_type(source) else { break };
                            ty
                        }
                    };
                    pending.push((source, ty));
                    if matches!(source.kind, HirExpressionKind::Range { .. }) {
                        captures.append(&mut pending);
                    }
                    prefix += 1;
                }
                if prefix != sources.len() {
                    break;
                }
                previous.extend(bindings.iter().chain(coordinates).map(|(id, _)| *id));
                if guard.is_some() || filter.is_some() {
                    break;
                }
                block = inner_body;
                continue;
            }
            if let HirExpressionKind::For {
                mode: radix_hir::HirForMode::From | radix_hir::HirForMode::Ref,
                coordinates,
                filum: None,
                binding,
                iter,
                body: inner_body,
                guard,
                filter,
                ..
            } = &inner.kind
            {
                if expr_has_mut_call(iter) || previous.iter().any(|id| expr_reads_def(iter, *id)) {
                    break;
                }
                let Some(ty) = collection_type(iter) else { break };
                pending.push((iter.as_ref(), ty));
                previous.push(*binding);
                previous.extend(coordinates.iter().map(|(id, _)| *id));
                if guard.is_some() || filter.is_some() {
                    break;
                }
                block = inner_body;
                continue;
            }
            let HirExpressionKind::For {
                mode: radix_hir::HirForMode::Range,
                coordinates,
                filum: None,
                binding,
                iter,
                body,
                guard,
                filter,
                ..
            } = &inner.kind
            else {
                break;
            };
            if !matches!(iter.kind, HirExpressionKind::Range { .. })
                || expr_has_mut_call(iter)
                || previous.iter().any(|id| expr_reads_def(iter, *id))
            {
                break;
            }
            let HirExpressionKind::Range { start, end, step, .. } = &iter.kind else {
                break;
            };
            if radix_hir::unbounded_range_direction(end).is_some() {
                break;
            }
            let ty = coordinate_type(body, *binding).map_or_else(
                || self.range_index_ty(&[Some(start), Some(end), step.as_deref()]),
                MirType::semantic,
            );
            captures.append(&mut pending);
            captures.push((iter.as_ref(), ty));
            previous.push(*binding);
            previous.extend(coordinates.iter().map(|(id, _)| *id));
            if guard.is_some() || filter.is_some() {
                break;
            }
            block = body;
        }
        captures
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
        self.lower_itera_range_expr_guarded(ranges, bindings, mutable, body, expr, (0, None, None), None, None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "guarded range product carries optional flattened clause ids"
    )]
    fn lower_itera_range_expr_guarded(
        &mut self,
        ranges: &[HirExpression],
        bindings: &[(DefId, Symbol)],
        mutable: bool,
        body: &HirBlock,
        expr: &HirExpression,
        body_guard: (usize, Option<&radix_hir::HirLoopGuard>, Option<&HirExpression>),
        lockstep: Option<&[(&HirExpression, MirType)]>,
        clause_ids: Option<&[HirId]>,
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
            let HirExpressionKind::Range { start, end, step, kind, implied_start, descending, .. } = &range.kind else {
                self.errors.push(MirError::not_yet(
                    range.span,
                    "itera range product member before range MIR lowering",
                ));
                return None;
            };
            members.push((start, end, step.as_deref(), *kind, *implied_start, *descending));
        }

        // Allocate extent-chain exits before filling the nested walk.
        let axis_count = members.len();
        let nest_entry = self.fresh_block(span);
        let lockstep_entry = lockstep.map(|_| self.fresh_block(span));
        let mut extent_entries = Vec::with_capacity(axis_count);
        for _ in 0..axis_count {
            extent_entries.push(self.fresh_block(span));
        }

        let mut axes = Vec::with_capacity(axis_count);
        for (position, ((start, end, step, kind, implied_start, descending), (binding, name))) in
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
                lockstep_entry.unwrap_or(nest_entry)
            };
            // The axis's increment-guard parts are hoisted once with its
            // extents (the stride settles here, before the nested walk),
            // wherever the guard applies; the guard on every back edge only
            // reads them.
            let facts = self
                .range_facts(start, end, *step, index_ty, *implied_start)
                .with_ascending_only();
            let carrier_edges = if *descending || facts.needs_no_guard(*kind) {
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
                descending: *descending,
                ascending: facts.ascending_walk(),
                index_ty,
            });
        }

        let saved_captures = self.captured_head_values.clone();
        if let (Some(sources), Some(entry)) = (lockstep, lockstep_entry) {
            self.switch_to(entry);
            if self
                .capture_comma_head_values(sources, nest_entry)
                .is_none()
            {
                self.captured_head_values = saved_captures;
                return None;
            }
        }
        let after_id = self.fresh_block(span);
        let result =
            self.lower_range_product_level(&axes, body, 0, nest_entry, after_id, expr.id, clause_ids, span, body_guard);
        self.captured_head_values = saved_captures;
        result?;
        self.switch_to(after_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Capture independent comma-head sources and range components in source order.
    pub(super) fn capture_comma_head_values(
        &mut self,
        sources: &[(&HirExpression, MirType)],
        exit: MirBlockId,
    ) -> Option<()> {
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        for &(source, number) in sources {
            let HirExpressionKind::Range { start, end, step, implied_start, .. } = &source.kind else {
                let value = if let Some(&(local, _)) = self.captured_head_values.get(&source.id) {
                    MirOperand::Place(MirPlace::local(local))
                } else {
                    self.lower_expr_value(source)?
                };
                if !self.current_is_open() {
                    return None;
                }
                let local = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: local,
                    name: None,
                    ty: number,
                    mutable: false,
                    span: source.span,
                });
                self.assign(MirPlace::local(local), value, number, source.span);
                self.captured_head_values.insert(source.id, (local, number));
                continue;
            };
            let mut captured = Vec::new();
            for bound in [Some(start.as_ref()), Some(end.as_ref()), step.as_deref()]
                .into_iter()
                .flatten()
            {
                // Keep a wide authored stride in its own carrier until its
                // positivity check; narrowing here can mask a RangeStep trap.
                let capture_ty = bound
                    .ty
                    .filter(|&ty| {
                        step.as_deref().is_some_and(|step| step.id == bound.id)
                            && self.wide_range_bound_narrows(ty, number)
                    })
                    .map_or(number, MirType::semantic);
                let local = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: local,
                    name: None,
                    ty: capture_ty,
                    mutable: false,
                    span: bound.span,
                });
                self.lower_range_bound(bound, MirPlace::local(local), capture_ty)?;
                if !self.current_is_open() {
                    return None;
                }
                captured.push(local);
                self.captured_head_values
                    .insert(bound.id, (local, capture_ty));
            }
            if let Some(step) = step.as_deref() {
                let stride = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: stride,
                    name: None,
                    ty: number,
                    mutable: true,
                    span: step.span,
                });
                let facts = self
                    .range_facts(start, end, Some(step), number, *implied_start)
                    .with_ascending_only();
                let next = self.fresh_block(source.span);
                self.lower_range_step(
                    captured[0],
                    captured[1],
                    stride,
                    Some(step),
                    facts,
                    next,
                    boolean,
                    number,
                    source.span,
                )?;
                self.switch_to(next);
            }
        }
        self.terminate_current(MirTerminatorKind::Goto(exit), sources[0].0.span);
        Some(())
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
        clause_ids: Option<&[HirId]>,
        span: Span,
        body_guard: (usize, Option<&radix_hir::HirLoopGuard>, Option<&HirExpression>),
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

        if range_axis.descending {
            self.lower_countdown_admission(
                cond_id,
                range_axis.start,
                range_axis.bound,
                range_axis.index,
                range_axis.kind,
                then_target,
                loop_after_id,
                bivalens,
                numerus,
                span,
            );
        } else {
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
        }

        // Only a single authored range belonging to this carried fold is a
        // training range. In particular, a `from` loop's hidden index is not one.
        if axes.len() == 1
            && !range_axis.descending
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
        let axis_target_id = Some(clause_ids.map_or(radix_hir::ControlTargetId::Sequential(hir_id, level), |ids| {
            radix_hir::ControlTargetId::Sequential(ids[level], 0)
        }));
        self.scopes.breakables.push(BreakableContext {
            lane_exit: None,
            perge_target: Some(increment_id),
            rumpe_target: loop_after_id,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: innermost.then_some(hir_id),
            target_id: axis_target_id,
        });
        let level_result = if innermost {
            self.lower_guarded_loop_body(body, body_guard.0, body_guard.1, body_guard.2)
                .map(|()| {
                    self.terminate_open_current(MirTerminatorKind::Goto(increment_id), span);
                })
        } else {
            let next_entry = self.fresh_block(span);
            self.terminate_current(MirTerminatorKind::Goto(next_entry), span);
            self.lower_range_product_level(
                axes,
                body,
                level + 1,
                next_entry,
                increment_id,
                hir_id,
                clause_ids,
                span,
                body_guard,
            )
        };
        self.scopes.breakables.pop();
        level_result?;

        if self.range_increment_has_predecessor(increment_id) {
            self.switch_to(increment_id);
            if range_axis.descending {
                self.lower_countdown_advance(
                    range_axis.start,
                    range_axis.index,
                    range_axis.step,
                    numerus,
                    then_target,
                    loop_after_id,
                    bivalens,
                    numerus,
                    span,
                );
            } else {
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
            }
        } else {
            self.seal_unreachable(increment_id, span);
        }

        self.switch_to(loop_after_id);
        self.terminate_open_current(MirTerminatorKind::Goto(continuation), span);
        Some(())
    }

    /// Admit a descending `[start, end)` / `[start, end]` range and seed `index`
    /// at the highest member (`end - 1` for exclusive, `end` for inclusive).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_countdown_admission(
        &mut self,
        cond_id: MirBlockId,
        start: MirLocalId,
        end: MirLocalId,
        index: MirLocalId,
        kind: HirRangeKind,
        body: MirBlockId,
        exit: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        self.switch_to(cond_id);
        let admitted = self.binary_temp(
            if matches!(kind, HirRangeKind::Exclusive) {
                MirBinOp::Gt
            } else {
                MirBinOp::GtEq
            },
            MirOperand::Place(MirPlace::local(end)),
            MirOperand::Place(MirPlace::local(start)),
            bivalens,
            span,
        );
        let seed = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: admitted, then_block: seed, else_block: exit },
            span,
        );
        self.switch_to(seed);
        let value = if matches!(kind, HirRangeKind::Exclusive) {
            self.binary_temp(
                MirBinOp::Sub,
                MirOperand::Place(MirPlace::local(end)),
                MirOperand::Constant(MirConstant::Int(1)),
                index_ty,
                span,
            )
        } else {
            MirOperand::Place(MirPlace::local(end))
        };
        self.assign(MirPlace::local(index), value, index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(body), span);
    }

    /// Advance a descending `[start, end)` / `[start, end]` range by positive `step`
    /// without overflow or underflow, exiting when `index - step < start`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_countdown_advance(
        &mut self,
        start: MirLocalId,
        index: MirLocalId,
        step: MirLocalId,
        step_ty: MirType,
        body: MirBlockId,
        exit: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        if step_ty == index_ty {
            if let Some((_, carrier_max)) = self.range_carrier_edges(index_ty) {
                let brink = self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Constant(carrier_max),
                    MirOperand::Place(MirPlace::local(step)),
                    index_ty,
                    span,
                );
                let overflows =
                    self.binary_temp(MirBinOp::Gt, MirOperand::Place(MirPlace::local(start)), brink, bivalens, span);
                let check_min = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: overflows, then_block: exit, else_block: check_min },
                    span,
                );
                self.switch_to(check_min);
            }
            let min_next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(start)),
                MirOperand::Place(MirPlace::local(step)),
                index_ty,
                span,
            );
            let past = self.binary_temp(
                MirBinOp::Lt,
                MirOperand::Place(MirPlace::local(index)),
                min_next,
                bivalens,
                span,
            );
            let advance = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: past, then_block: exit, else_block: advance },
                span,
            );
            self.switch_to(advance);
            let next = self.binary_temp(
                MirBinOp::Sub,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Place(MirPlace::local(step)),
                index_ty,
                span,
            );
            self.assign(MirPlace::local(index), next, index_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(body), span);
        } else {
            // Wide stride (`step_ty` strictly wider than `index_ty`).
            let step_is_unsigned = matches!(
                self.types.get(self.types.peel_access_marker(step_ty.semantic_id()).1),
                Type::SizedNumeric(Primitive::Int, width) if width.is_unsigned_int()
            );
            let index_signed_max = match self.range_carrier_edges(index_ty) {
                Some((_, max @ MirConstant::Int(_))) => Some(max),
                _ => None,
            };
            if step_is_unsigned && let Some(carrier_max) = index_signed_max {
                // Signed narrow index with unsigned wide stride: bias signed values
                // by `carrier_max + 1` (= 2^(w-1)) in `step_ty` so negative bounds
                // never trap on signed-to-unsigned conversion.
                let one_wide = self.convert_operand_to(
                    MirOperand::Constant(MirConstant::Int(1)),
                    MirType::semantic(self.types.primitive(Primitive::Int)),
                    step_ty.semantic_id(),
                    span,
                );
                let max_wide = self.convert_operand_to(
                    MirOperand::Constant(carrier_max.clone()),
                    index_ty,
                    step_ty.semantic_id(),
                    span,
                );
                let bias_wide = self.binary_temp(MirBinOp::Add, max_wide, one_wide, step_ty, span);
                let idx_biased = self.lower_bias_signed_to_wide_unsigned(
                    index,
                    index_ty,
                    step_ty,
                    carrier_max.clone(),
                    bias_wide.clone(),
                    bivalens,
                    span,
                );
                let start_biased = self.lower_bias_signed_to_wide_unsigned(
                    start,
                    index_ty,
                    step_ty,
                    carrier_max.clone(),
                    bias_wide.clone(),
                    bivalens,
                    span,
                );
                let remaining = self.binary_temp(MirBinOp::Sub, idx_biased.clone(), start_biased, step_ty, span);
                let past = self.binary_temp(
                    MirBinOp::Gt,
                    MirOperand::Place(MirPlace::local(step)),
                    remaining,
                    bivalens,
                    span,
                );
                let advance = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: past, then_block: exit, else_block: advance },
                    span,
                );
                self.switch_to(advance);
                let next_biased = self.binary_temp(
                    MirBinOp::Sub,
                    idx_biased,
                    MirOperand::Place(MirPlace::local(step)),
                    step_ty,
                    span,
                );
                let is_nonneg =
                    self.binary_temp(MirBinOp::GtEq, next_biased.clone(), bias_wide.clone(), bivalens, span);
                let pos_bb = self.fresh_block(span);
                let neg_bb = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: is_nonneg, then_block: pos_bb, else_block: neg_bb },
                    span,
                );
                self.switch_to(pos_bb);
                let shifted_pos = self.binary_temp(MirBinOp::Sub, next_biased.clone(), bias_wide, step_ty, span);
                let next_pos = self.convert_operand_to(shifted_pos, step_ty, index_ty.semantic_id(), span);
                self.assign(MirPlace::local(index), next_pos, index_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(body), span);
                self.switch_to(neg_bb);
                let narrow = self.convert_operand_to(next_biased, step_ty, index_ty.semantic_id(), span);
                let minus_one =
                    self.binary_temp(MirBinOp::Sub, narrow, MirOperand::Constant(MirConstant::Int(1)), index_ty, span);
                let next_neg =
                    self.binary_temp(MirBinOp::Sub, minus_one, MirOperand::Constant(carrier_max), index_ty, span);
                self.assign(MirPlace::local(index), next_neg, index_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(body), span);
                return;
            }
            let advance = self.fresh_block(span);
            let idx_wide = self.convert_operand_to(
                MirOperand::Place(MirPlace::local(index)),
                index_ty,
                step_ty.semantic_id(),
                span,
            );
            let start_wide = self.convert_operand_to(
                MirOperand::Place(MirPlace::local(start)),
                index_ty,
                step_ty.semantic_id(),
                span,
            );
            let remaining = self.binary_temp(MirBinOp::Sub, idx_wide.clone(), start_wide, step_ty, span);
            let past = self.binary_temp(
                MirBinOp::Gt,
                MirOperand::Place(MirPlace::local(step)),
                remaining,
                bivalens,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: past, then_block: exit, else_block: advance },
                span,
            );
            self.switch_to(advance);
            let next_wide =
                self.binary_temp(MirBinOp::Sub, idx_wide, MirOperand::Place(MirPlace::local(step)), step_ty, span);
            let next = self.convert_operand_to(next_wide, step_ty, index_ty.semantic_id(), span);
            self.assign(MirPlace::local(index), next, index_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(body), span);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_bias_signed_to_wide_unsigned(
        &mut self,
        value: MirLocalId,
        index_ty: MirType,
        step_ty: MirType,
        carrier_max: MirConstant,
        bias_wide: MirOperand,
        bivalens: MirType,
        span: Span,
    ) -> MirOperand {
        let out = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: out, name: None, ty: step_ty, mutable: true, span });
        let is_neg = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(value)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            span,
        );
        let neg_bb = self.fresh_block(span);
        let pos_bb = self.fresh_block(span);
        let join_bb = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_neg, then_block: neg_bb, else_block: pos_bb },
            span,
        );
        self.switch_to(neg_bb);
        let plus_max = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(value)),
            MirOperand::Constant(carrier_max),
            index_ty,
            span,
        );
        let shifted = self.binary_temp(
            MirBinOp::Add,
            plus_max,
            MirOperand::Constant(MirConstant::Int(1)),
            index_ty,
            span,
        );
        let converted = self.convert_operand_to(shifted, index_ty, step_ty.semantic_id(), span);
        self.assign(MirPlace::local(out), converted, step_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join_bb), span);
        self.switch_to(pos_bb);
        let wide =
            self.convert_operand_to(MirOperand::Place(MirPlace::local(value)), index_ty, step_ty.semantic_id(), span);
        let biased = self.binary_temp(MirBinOp::Add, wide, bias_wide, step_ty, span);
        self.assign(MirPlace::local(out), biased, step_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join_bb), span);
        self.switch_to(join_bb);
        MirOperand::Place(MirPlace::local(out))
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
        if let Some(&(local, ty)) = self.captured_head_values.get(&bound.id) {
            debug_assert_eq!(ty, index_ty);
            self.assign(destination, MirOperand::Place(MirPlace::local(local)), index_ty, bound.span);
            return Some(());
        }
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
            Type::Primitive(Primitive::Int | Primitive::Signed) => true,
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
    /// The default stride is positive; written strides are checked by
    /// [`Self::lower_range_stride`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_range_step(
        &mut self,
        _start: MirLocalId,
        _end: MirLocalId,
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
                // A wide authored step must be checked before checked narrowing:
                // otherwise a negative value outside the counter carrier traps as
                // a conversion error instead of RangeStep.
                if let Some(source) = step
                    .ty
                    .filter(|&ty| self.wide_range_bound_narrows(ty, index_ty))
                {
                    let source_ty = MirType::semantic(source);
                    let wide_step = self.next_local_id();
                    self.storage.locals.push(MirLocalDecl {
                        id: wide_step,
                        name: None,
                        ty: source_ty,
                        mutable: false,
                        span: step.span,
                    });
                    self.lower_range_bound(step, MirPlace::local(wide_step), source_ty)?;
                    if !self.current_is_open() {
                        return None;
                    }
                    let convert = self.fresh_block(span);
                    self.lower_range_stride(wide_step, facts, convert, bivalens, span);
                    self.switch_to(convert);
                    let value = self.convert_operand_to(
                        MirOperand::Place(MirPlace::local(wide_step)),
                        source_ty,
                        index_ty.semantic_id(),
                        step.span,
                    );
                    if !self.current_is_open() {
                        return None;
                    }
                    self.assign(MirPlace::local(step_local), value, index_ty, step.span);
                    self.terminate_current(MirTerminatorKind::Goto(exit), span);
                    return Some(());
                }
                self.lower_range_bound(step, MirPlace::local(step_local), index_ty)?;
                if !self.current_is_open() {
                    return None;
                }
                self.lower_range_stride(step_local, facts, exit, bivalens, span);
            }
            None => {
                self.assign(
                    MirPlace::local(step_local),
                    MirOperand::Constant(MirConstant::Int(1)),
                    index_ty,
                    span,
                );
                self.terminate_current(MirTerminatorKind::Goto(exit), span);
            }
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
                (Some(start), Some(end)) => (start <= end).then_some(true),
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
            Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _)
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

    /// Validate a positive explicit stride without orienting it from the bounds.
    /// Emit a runtime panic for zero/negative strides.
    /// Normal paths jump to the preallocated `exit` block, not a new loop body.
    ///
    /// `facts` drops the parts already proven at compile time: a positive literal
    /// step needs no positivity check (and so no panic path, which a device lane
    /// kernel cannot carry).
    pub(super) fn lower_range_stride(
        &mut self,
        step: MirLocalId,
        facts: RangeFacts,
        exit: MirBlockId,
        bivalens: MirType,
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

        self.terminate_current(MirTerminatorKind::Goto(exit), span);
    }

    /// Inclusive edges of a range counter's integer carrier, or `None` for no guard.
    ///
    /// Sized integer carriers use their own width, including unsigned `u64`: signed
    /// edges become `Int` constants and unsigned edges become `UInt`. Noninteger
    /// widths or failed constant conversions return `None`. Bare `numerus` always uses
    /// the canonical `i64` carrier edges; other carriers, including unbounded integers,
    /// have no edge constants here.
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
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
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

// Calls with mutable arguments can change values used by later entries, so
// capturing them outside the enclosing walk changes their observable effects.
fn expr_has_mut_call(expr: &HirExpression) -> bool {
    struct Finder(bool);
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            let args = match &expr.kind {
                HirExpressionKind::Call(_, _, args, _) | HirExpressionKind::MethodCall(_, _, _, args, _) => Some(args),
                _ => None,
            };
            if args.is_some_and(|args| {
                args.iter()
                    .any(|arg| arg.marker == Some(radix_hir::HirArgMarker::Mut))
            }) {
                self.0 = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder(false);
    finder.visit_expr(expr);
    finder.0
}
