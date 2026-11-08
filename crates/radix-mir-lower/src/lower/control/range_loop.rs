//! Range loops: range iteration and products, binders, strides and default steps,
//! carrier edges, and the guarded increment.

use super::{
    BreakableContext, DefId, FunctionBuilder, HirBlock, HirExpression, HirExpressionKind, HirRangeKind, HirVisitor,
    LocalBinding, MirBinOp, MirBlockId, MirConstant, MirError, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand,
    MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminatorKind, MirType, MirUnOp, MirValueKind,
    Primitive, RangeGuardParts, RangeIteraLowering, RangeProductAxis, Span, Symbol, Type, coordinate_type,
};

impl FunctionBuilder<'_> {
    /// Evaluate start/end/step once and build a sign-split numeric range walk.
    /// Use the body's binder type if found, otherwise infer the counter carrier from
    /// bounds. Mutable binders copy the counter; continue increments, break exits.
    /// Failed bound/step lowering stops before constructing the loop body.
    pub(super) fn lower_range_itera(&mut self, range: &RangeIteraLowering<'_>) -> Option<()> {
        let index_ty = coordinate_type(range.body, range.binding).map_or_else(
            || self.range_index_ty(&[Some(range.start), Some(range.end), range.step]),
            MirType::semantic,
        );
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));

        let index = self.next_local_id();
        self.locals.push(MirLocalDecl {
            id: index,
            name: (!range.mutable).then_some(range.name),
            ty: index_ty,
            mutable: true,
            span: range.span,
        });
        let binder = self.range_binder_local(index, range.mutable, range.name, index_ty, range.span);
        self.bindings
            .insert(range.binding, LocalBinding { local: binder, ty: index_ty });

        let end_local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: end_local, name: None, ty: index_ty, mutable: false, span: range.span });
        let step_local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: step_local, name: None, ty: index_ty, mutable: false, span: range.span });

        self.lower_expr_to_destination(range.start, MirPlace::local(index), index_ty)?;
        self.lower_expr_to_destination(range.end, MirPlace::local(end_local), index_ty)?;
        if !self.current_is_open() {
            return None;
        }

        let cond_id = self.fresh_block(range.span);
        // The increment guard's loop-invariant parts (the stride's sign and
        // the carrier brink) are computed once, before the walk, wherever the
        // guard applies: the stride settling falls into a guard setup block
        // rather than the walk's condition block, and the guard on every
        // back edge only reads the hoisted parts.
        let carrier_edges = self.range_carrier_edges(index_ty);
        let guard_setup_id = carrier_edges.as_ref().map(|_| self.fresh_block(range.span));
        let stride_settling_exit = guard_setup_id.unwrap_or(cond_id);
        match range.step {
            Some(step) => {
                self.lower_expr_to_destination(step, MirPlace::local(step_local), index_ty)?;
                if !self.current_is_open() {
                    return None;
                }
                self.lower_range_stride(
                    index,
                    end_local,
                    step_local,
                    StrideFacts::of(range.start, range.end, step),
                    stride_settling_exit,
                    bivalens,
                    index_ty,
                    range.span,
                );
            }
            None => {
                self.lower_default_range_step(
                    index,
                    end_local,
                    step_local,
                    stride_settling_exit,
                    bivalens,
                    index_ty,
                    range.span,
                );
            }
        }
        let guard = match (carrier_edges, guard_setup_id) {
            (Some((carrier_min, carrier_max)), Some(setup_id)) => {
                self.switch_to(setup_id);
                Some(self.lower_range_guard_parts(
                    step_local,
                    carrier_min,
                    carrier_max,
                    cond_id,
                    bivalens,
                    index_ty,
                    range.span,
                ))
            }
            _ => None,
        };

        let positive_check_id = self.fresh_block(range.span);
        let negative_or_zero_id = self.fresh_block(range.span);
        let negative_check_id = self.fresh_block(range.span);
        let body_id = self.fresh_block(range.body.span);
        let increment_id = self.fresh_block(range.span);
        let after_id = self.fresh_block(range.span);

        self.switch_to(cond_id);
        let step_is_positive = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(step_local)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            range.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: step_is_positive,
                then_block: positive_check_id,
                else_block: negative_or_zero_id,
            },
            range.span,
        );

        self.switch_to(positive_check_id);
        let positive_op = match range.kind {
            HirRangeKind::Exclusive => MirBinOp::Lt,
            HirRangeKind::Inclusive => MirBinOp::LtEq,
        };
        let positive_continues = self.binary_temp(
            positive_op,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(end_local)),
            bivalens,
            range.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: positive_continues, then_block: body_id, else_block: after_id },
            range.span,
        );

        self.switch_to(negative_or_zero_id);
        let step_is_negative = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(step_local)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            range.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: step_is_negative,
                then_block: negative_check_id,
                else_block: after_id,
            },
            range.span,
        );

        self.switch_to(negative_check_id);
        let negative_op = match range.kind {
            HirRangeKind::Exclusive => MirBinOp::Gt,
            HirRangeKind::Inclusive => MirBinOp::GtEq,
        };
        let negative_continues = self.binary_temp(
            negative_op,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Place(MirPlace::local(end_local)),
            bivalens,
            range.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: negative_continues, then_block: body_id, else_block: after_id },
            range.span,
        );

        self.breakables.push(BreakableContext {
            perge_target: Some(increment_id),
            rumpe_target: after_id,
            rumpe_used: false,
            resource_depth: self.resource_scopes.len(),
        });
        self.switch_to(body_id);
        self.copy_range_binder(binder, index, index_ty, range.span);
        self.visit_block(range.body);
        self.breakables.pop();
        self.terminate_open_current(MirTerminatorKind::Goto(increment_id), range.span);

        self.switch_to(increment_id);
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

        self.switch_to(after_id);
        Some(())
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
                .push(MirError::unsupported(expr.span, "itera expression with non-vacuum result"));
            return None;
        }
        if ranges.len() != bindings.len() || ranges.is_empty() {
            self.errors.push(MirError::unsupported(
                expr.span,
                "itera range product with unequal range and binder counts",
            ));
            return None;
        }
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let span = expr.span;

        let mut members = Vec::with_capacity(ranges.len());
        for range in ranges {
            let HirExpressionKind::Intervallum { start, end, step, kind } = &range.kind else {
                self.errors.push(MirError::unsupported(
                    range.span,
                    "itera range product member before range MIR lowering",
                ));
                return None;
            };
            members.push((start, end, step.as_deref(), *kind));
        }

        // Allocate extent-chain exits before filling the nested walk.
        let axis_count = members.len();
        let nest_entry = self.fresh_block(span);
        let mut extent_entries = Vec::with_capacity(axis_count);
        for _ in 0..axis_count {
            extent_entries.push(self.fresh_block(span));
        }

        let mut axes = Vec::with_capacity(axis_count);
        for (position, ((start, end, step, kind), (binding, name))) in members.iter().zip(bindings).enumerate() {
            let index_ty = coordinate_type(body, *binding)
                .map_or_else(|| self.range_index_ty(&[Some(*start), Some(*end), *step]), MirType::semantic);
            let index = self.next_local_id();
            self.locals.push(MirLocalDecl {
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
            self.locals
                .push(MirLocalDecl { id: start_local, name: None, ty: index_ty, mutable: false, span });
            let bound = self.next_local_id();
            self.locals
                .push(MirLocalDecl { id: bound, name: None, ty: index_ty, mutable: false, span });
            let step_local = self.next_local_id();
            self.locals
                .push(MirLocalDecl { id: step_local, name: None, ty: index_ty, mutable: false, span });

            if position > 0 {
                self.switch_to(extent_entries[position]);
            }
            self.lower_expr_to_destination(start, MirPlace::local(start_local), index_ty)?;
            self.lower_expr_to_destination(end, MirPlace::local(bound), index_ty)?;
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
            let carrier_edges = self.range_carrier_edges(index_ty);
            let guard_setup_id = carrier_edges.as_ref().map(|_| self.fresh_block(span));
            let stride_settling_exit = guard_setup_id.unwrap_or(exit);
            match step {
                Some(step) => {
                    self.lower_expr_to_destination(step, MirPlace::local(step_local), index_ty)?;
                    if !self.current_is_open() {
                        return None;
                    }
                    self.lower_range_stride(
                        start_local,
                        bound,
                        step_local,
                        StrideFacts::of(start, end, step),
                        stride_settling_exit,
                        bivalens,
                        index_ty,
                        span,
                    );
                }
                None => self.lower_default_range_step(
                    start_local,
                    bound,
                    step_local,
                    stride_settling_exit,
                    bivalens,
                    index_ty,
                    span,
                ),
            }
            let guard = match (carrier_edges, guard_setup_id) {
                (Some((carrier_min, carrier_max)), Some(setup_id)) => {
                    self.switch_to(setup_id);
                    Some(self.lower_range_guard_parts(
                        step_local,
                        carrier_min,
                        carrier_max,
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
                index_ty,
            });
        }

        let after_id = self.fresh_block(span);
        self.lower_range_product_level(&axes, body, 0, nest_entry, after_id, span)?;
        self.switch_to(after_id);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Build axis `level`, resetting its counter from its saved start on each entry.
    /// Requires `level < axes.len()`. Sign-split comparisons preserve range inclusion;
    /// exhaustion jumps to `continuation` (the outer increment or overall exit).
    pub(super) fn lower_range_product_level(
        &mut self,
        axes: &[RangeProductAxis],
        body: &HirBlock,
        level: usize,
        entry: MirBlockId,
        continuation: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let range_axis = &axes[level];
        let innermost = level + 1 == axes.len();
        let numerus = range_axis.index_ty;
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));

        let cond_id = self.fresh_block(span);
        let positive_check_id = self.fresh_block(span);
        let negative_or_zero_id = self.fresh_block(span);
        let negative_check_id = self.fresh_block(span);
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

        self.switch_to(cond_id);
        let step_is_positive = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(range_axis.step)),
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

        self.switch_to(positive_check_id);
        let positive_op = match range_axis.kind {
            HirRangeKind::Exclusive => MirBinOp::Lt,
            HirRangeKind::Inclusive => MirBinOp::LtEq,
        };
        let positive_continues = self.binary_temp(
            positive_op,
            MirOperand::Place(MirPlace::local(range_axis.index)),
            MirOperand::Place(MirPlace::local(range_axis.bound)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: positive_continues,
                then_block: then_target,
                else_block: loop_after_id,
            },
            span,
        );

        self.switch_to(negative_or_zero_id);
        let step_is_negative = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(range_axis.step)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: step_is_negative,
                then_block: negative_check_id,
                else_block: loop_after_id,
            },
            span,
        );

        self.switch_to(negative_check_id);
        let negative_op = match range_axis.kind {
            HirRangeKind::Exclusive => MirBinOp::Gt,
            HirRangeKind::Inclusive => MirBinOp::GtEq,
        };
        let negative_continues = self.binary_temp(
            negative_op,
            MirOperand::Place(MirPlace::local(range_axis.index)),
            MirOperand::Place(MirPlace::local(range_axis.bound)),
            bivalens,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: negative_continues,
                then_block: then_target,
                else_block: loop_after_id,
            },
            span,
        );

        self.switch_to(then_target);
        self.copy_range_binder(range_axis.binder, range_axis.index, numerus, span);
        if innermost {
            self.breakables.push(BreakableContext {
                perge_target: Some(increment_id),
                rumpe_target: loop_after_id,
                rumpe_used: false,
                resource_depth: self.resource_scopes.len(),
            });
            self.visit_block(body);
            self.breakables.pop();
            self.terminate_open_current(MirTerminatorKind::Goto(increment_id), span);
        } else {
            let next_entry = self.fresh_block(span);
            self.terminate_current(MirTerminatorKind::Goto(next_entry), span);
            self.lower_range_product_level(axes, body, level + 1, next_entry, increment_id, span)?;
        }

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

        self.switch_to(loop_after_id);
        self.terminate_open_current(MirTerminatorKind::Goto(continuation), span);
        Some(())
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
            .map_or_else(
                || MirType::semantic(self.types.primitive(Primitive::Numerus)),
                MirType::semantic,
            )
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
        self.locals
            .push(MirLocalDecl { id: binder, name: Some(name), ty, mutable: true, span });
        binder
    }

    /// Refresh a mutable binder from its hidden counter; identical locals need no copy.
    pub(super) fn copy_range_binder(&mut self, binder: MirLocalId, counter: MirLocalId, ty: MirType, span: Span) {
        if binder != counter {
            self.assign(MirPlace::local(binder), MirOperand::Place(MirPlace::local(counter)), ty, span);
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
        facts: StrideFacts,
        exit: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        if !facts.positive_step {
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
            let message = MirOperand::Constant(MirConstant::String(self.context.diagnostic_range_step_not_positive));
            let numquam = MirType::semantic(self.types.primitive(Primitive::Numquam));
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
            Type::SizedNumeric(Primitive::Numerus, width) => {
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
            Type::Primitive(Primitive::Numerus) if self.context.range_guard_i64_edges => {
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
        let ascending_id = self.fresh_block(span);
        let descending_id = self.fresh_block(span);
        let advance_id = self.fresh_block(span);

        // The stride's sign is loop-invariant and was computed once before
        // the walk; every back edge only reads it.
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: guard.sign.clone(),
                then_block: ascending_id,
                else_block: descending_id,
            },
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
    /// reads the returned parts without changing them.
    pub(super) fn lower_range_guard_parts(
        &mut self,
        step: MirLocalId,
        carrier_min: MirConstant,
        carrier_max: MirConstant,
        continuation: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) -> RangeGuardParts {
        let brink = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: brink, name: None, ty: index_ty, mutable: true, span });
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
        RangeGuardParts { sign, brink }
    }
}

/// Compile-time facts about an explicit range stride, read from the range's own
/// expressions: whether the step is a positive literal, and the direction when
/// both bounds are literals.
#[derive(Clone, Copy)]
pub(super) struct StrideFacts {
    positive_step: bool,
    ascends: Option<bool>,
}

impl StrideFacts {
    fn of(start: &HirExpression, end: &HirExpression, step: &HirExpression) -> Self {
        let positive_step = radix_semantic::passes::const_int_value(step).is_some_and(|step| step > 0);
        let ascends = match (
            radix_semantic::passes::const_int_value(start),
            radix_semantic::passes::const_int_value(end),
        ) {
            (Some(start), Some(end)) => Some(start <= end),
            _ => None,
        };
        Self { positive_step, ascends }
    }
}
